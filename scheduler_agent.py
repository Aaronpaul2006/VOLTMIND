"""
VOLTMIND - Scheduler Agent
Receives all VehicleAgent requests from VOLTMIND and produces
a time-slotted charging schedule that keeps total grid load
safely below the capacity ceiling.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
import json

from vehicle_agent import VehicleAgent, ChargingRequest, UserTier, ChargingStatus


# ─── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class TimeSlot:
    """One 15-minute window in the schedule."""
    slot_index:    int
    start_time:    datetime
    end_time:      datetime
    total_capacity_kw: float          # grid ceiling for this slot
    allocations:   dict = field(default_factory=dict)   # {agent_id: kw}

    @property
    def used_kw(self) -> float:
        return sum(self.allocations.values())

    @property
    def remaining_kw(self) -> float:
        return max(0.0, self.total_capacity_kw - self.used_kw)

    @property
    def load_percent(self) -> float:
        return round((self.used_kw / self.total_capacity_kw) * 100, 1)


@dataclass
class ScheduleEntry:
    """One vehicle's complete charging plan across all time slots."""
    agent_id:       str
    vehicle_id:     str
    user_tier:      str
    urgency_score:  float
    assigned_slots: list[dict] = field(default_factory=list)
    total_kwh:      float = 0.0
    estimated_final_soc: float = 0.0
    will_meet_departure: bool = False


# ─── The Scheduler Agent ───────────────────────────────────────────────────────

class SchedulerAgent:
    """
    Converts a list of ChargingRequests into a safe, optimised schedule.

    Algorithm (Earliest Deadline First + Load Ceiling):
      1. Sort vehicles by urgency score (highest first)
      2. For each vehicle, fill its required energy across available slots
      3. Never let any slot exceed GRID_SAFETY_PERCENT of total capacity
      4. Emergency vehicles get dedicated headroom reservation

    Usage:
        scheduler = SchedulerAgent(total_grid_capacity_kw=100.0)
        schedule  = scheduler.build_schedule(requests, horizon_hours=8)
        scheduler.print_schedule(schedule)
    """

    GRID_SAFETY_PERCENT = 0.80    # never exceed 80% of grid capacity
    SLOT_DURATION_MINS  = 15      # 15-minute scheduling windows
    KWH_PER_SOC_PER_KW  = 0.40   # rough: 40 kWh battery → 1% SoC per kWh

    def __init__(self, total_grid_capacity_kw: float = 100.0):
        self.total_grid_capacity_kw = total_grid_capacity_kw
        self.safe_capacity_kw = total_grid_capacity_kw * self.GRID_SAFETY_PERCENT
        self.schedule_log: list[str] = []

    # ── Main entry point ───────────────────────────────────────────────────────

    def build_schedule(
        self,
        requests: list[ChargingRequest],
        horizon_hours: int = 8,
    ) -> list[ScheduleEntry]:
        """
        Core scheduling method. Called by VOLTMIND whenever:
          - A new vehicle connects
          - A vehicle disconnects
          - Grid capacity changes
          - An emergency override is triggered

        Returns a list of ScheduleEntry objects (one per vehicle),
        sorted by priority.
        """
        if not requests:
            return []

        self._log(f"Building schedule for {len(requests)} vehicles "
                  f"| grid capacity: {self.total_grid_capacity_kw} kW "
                  f"| safe ceiling: {self.safe_capacity_kw} kW")

        # 1. Build empty time slots for the horizon window
        slots = self._create_time_slots(horizon_hours)

        # 2. Reserve headroom for emergency vehicles first
        emergency_requests = [r for r in requests if r.user_tier == UserTier.EMERGENCY]
        normal_requests    = [r for r in requests if r.user_tier != UserTier.EMERGENCY]

        # 3. Sort non-emergency vehicles by urgency (highest first)
        normal_requests.sort(key=lambda r: r.urgency_score, reverse=True)

        # 4. Allocate: emergency first, then normal by urgency
        all_ordered = emergency_requests + normal_requests
        entries: dict[str, ScheduleEntry] = {}

        for req in all_ordered:
            entry = self._allocate_vehicle(req, slots)
            entries[req.agent_id] = entry

        result = list(entries.values())
        self._log(f"Schedule complete. {len(result)} vehicles scheduled.")
        return result

    # ── Allocation logic ───────────────────────────────────────────────────────

    def _allocate_vehicle(
        self,
        req: ChargingRequest,
        slots: list[TimeSlot],
    ) -> ScheduleEntry:
        """
        Fills one vehicle's energy need across available time slots.
        Uses a greedy approach: fill each slot to the max allowed rate,
        moving to the next slot when full or when the vehicle is satisfied.
        """
        entry = ScheduleEntry(
            agent_id      = req.agent_id,
            vehicle_id    = req.vehicle_id,
            user_tier     = req.user_tier.name,
            urgency_score = req.urgency_score,
        )

        # How much energy (kWh) does this vehicle need?
        energy_needed_kwh = self._soc_to_kwh(req.current_soc, req.target_soc)
        energy_remaining  = energy_needed_kwh

        # Emergency vehicles get a capacity boost (can use up to 95% of grid)
        if req.user_tier == UserTier.EMERGENCY:
            slot_ceiling_pct = 0.95
        else:
            slot_ceiling_pct = self.GRID_SAFETY_PERCENT

        for slot in slots:
            if energy_remaining <= 0:
                break

            # How much room is left in this slot?
            slot_safe_kw  = self.total_grid_capacity_kw * slot_ceiling_pct
            available_kw  = max(0.0, slot_safe_kw - slot.used_kw)

            # Can't exceed the vehicle's own hardware limit
            allocated_kw  = min(available_kw, req.max_charge_kw)

            if allocated_kw < 0.5:
                # Less than 0.5 kW available — not worth allocating, skip slot
                continue

            # How much energy does this slot deliver?
            slot_hours    = self.SLOT_DURATION_MINS / 60.0
            energy_this_slot = allocated_kw * slot_hours

            # Don't over-charge
            if energy_this_slot > energy_remaining:
                allocated_kw     = energy_remaining / slot_hours
                energy_this_slot = energy_remaining

            # Book it
            slot.allocations[req.agent_id] = allocated_kw
            energy_remaining -= energy_this_slot

            entry.assigned_slots.append({
                "slot_index":  slot.slot_index,
                "start_time":  slot.start_time.strftime("%H:%M"),
                "end_time":    slot.end_time.strftime("%H:%M"),
                "charge_kw":   round(allocated_kw, 2),
                "energy_kwh":  round(energy_this_slot, 3),
            })

        # Calculate final stats for this vehicle
        entry.total_kwh            = round(energy_needed_kwh - energy_remaining, 3)
        entry.estimated_final_soc  = self._kwh_to_soc(
            req.current_soc, entry.total_kwh
        )
        entry.will_meet_departure  = (
            entry.estimated_final_soc >= req.target_soc * 0.95   # within 5% is fine
        )

        status = "OK" if entry.will_meet_departure else "INSUFFICIENT CAPACITY"
        self._log(
            f"  {req.vehicle_id:15s} | urgency={req.urgency_score:5.1f} "
            f"| slots={len(entry.assigned_slots):2d} "
            f"| final SoC={entry.estimated_final_soc:.1f}% | {status}"
        )
        return entry

    # ── Peak hour handling ─────────────────────────────────────────────────────

    def apply_peak_hour_reduction(
        self,
        slots: list[TimeSlot],
        peak_start_hour: int = 17,   # 5 PM
        peak_end_hour:   int = 21,   # 9 PM
        reduction_pct:   float = 0.30,
    ) -> None:
        """
        Reduce grid capacity during peak hours.
        Called by VOLTMIND when it detects high grid stress.
        Modifies slots in-place — triggers a reschedule.
        """
        for slot in slots:
            hour = slot.start_time.hour
            if peak_start_hour <= hour < peak_end_hour:
                original = slot.total_capacity_kw
                slot.total_capacity_kw *= (1.0 - reduction_pct)
                self._log(
                    f"  Peak hour slot {slot.start_time.strftime('%H:%M')}: "
                    f"{original:.0f} kW → {slot.total_capacity_kw:.0f} kW"
                )

    # ── Reschedule on change ───────────────────────────────────────────────────

    def reschedule(
        self,
        active_requests: list[ChargingRequest],
        event: str = "unknown",
    ) -> list[ScheduleEntry]:
        """
        Full reschedule triggered by any state change.
        VOLTMIND calls this when:
          - A vehicle connects or disconnects
          - An emergency override is requested
          - Grid capacity drops unexpectedly
        """
        self._log(f"\nRescheduling triggered: [{event}]")
        return self.build_schedule(active_requests)

    # ── Output: JSON for Claude API ────────────────────────────────────────────

    def to_voltmind_payload(self, schedule: list[ScheduleEntry]) -> dict:
        """
        Packages the full schedule into a dict ready to be sent
        to the Claude API as part of VOLTMIND's context.
        """
        return {
            "schedule_generated_at": datetime.now().isoformat(),
            "grid_capacity_kw":      self.total_grid_capacity_kw,
            "safe_ceiling_kw":       self.safe_capacity_kw,
            "total_vehicles":        len(schedule),
            "vehicles": [
                {
                    "agent_id":     e.agent_id,
                    "vehicle_id":   e.vehicle_id,
                    "user_tier":    e.user_tier,
                    "urgency":      e.urgency_score,
                    "total_kwh":    e.total_kwh,
                    "final_soc":    e.estimated_final_soc,
                    "on_time":      e.will_meet_departure,
                    "slots":        e.assigned_slots,
                }
                for e in schedule
            ],
        }

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _create_time_slots(self, horizon_hours: int) -> list[TimeSlot]:
        now   = datetime.now().replace(second=0, microsecond=0)
        slots = []
        total_slots = (horizon_hours * 60) // self.SLOT_DURATION_MINS
        for i in range(total_slots):
            start = now + timedelta(minutes=i * self.SLOT_DURATION_MINS)
            end   = start + timedelta(minutes=self.SLOT_DURATION_MINS)
            slots.append(TimeSlot(
                slot_index         = i,
                start_time         = start,
                end_time           = end,
                total_capacity_kw  = self.safe_capacity_kw,
            ))
        return slots

    def _soc_to_kwh(self, current_soc: float, target_soc: float) -> float:
        """Convert SoC % gap to approximate kWh needed."""
        soc_gap = max(0.0, target_soc - current_soc)
        return round(soc_gap * self.KWH_PER_SOC_PER_KW, 2)

    def _kwh_to_soc(self, current_soc: float, kwh_delivered: float) -> float:
        """Convert kWh delivered back to estimated final SoC %."""
        soc_gained = kwh_delivered / self.KWH_PER_SOC_PER_KW
        return min(100.0, round(current_soc + soc_gained, 1))

    def _log(self, msg: str) -> None:
        self.schedule_log.append(msg)
        print(f"[SchedulerAgent] {msg}")

    def print_schedule(self, schedule: list[ScheduleEntry]) -> None:
        """Pretty-print the schedule to console."""
        print("\n" + "=" * 65)
        print("  VOLTMIND — Charging Schedule")
        print("=" * 65)
        for rank, entry in enumerate(schedule, 1):
            icon = "(!)" if entry.user_tier == "EMERGENCY" else "   "
            ok   = "✓" if entry.will_meet_departure else "✗"
            print(f"\n  #{rank} {icon} {entry.vehicle_id:15s} "
                  f"[{entry.user_tier}]  urgency={entry.urgency_score:.1f}")
            print(f"       Energy: {entry.total_kwh} kWh  |  "
                  f"Final SoC: {entry.estimated_final_soc:.1f}%  |  "
                  f"On time: {ok}")
            if entry.assigned_slots:
                first = entry.assigned_slots[0]
                last  = entry.assigned_slots[-1]
                print(f"       Slots : {first['start_time']} → "
                      f"{last['end_time']}  "
                      f"({len(entry.assigned_slots)} × 15 min)")
                for s in entry.assigned_slots[:3]:
                    print(f"         {s['start_time']}–{s['end_time']}  "
                          f"{s['charge_kw']:5.1f} kW  "
                          f"({s['energy_kwh']:.3f} kWh)")
                if len(entry.assigned_slots) > 3:
                    print(f"         ... +{len(entry.assigned_slots)-3} more slots")
        print("\n" + "=" * 65)


# ─── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    from vehicle_agent import VehicleAgent, UserTier

    print("=" * 65)
    print("  VOLTMIND — Scheduler Agent Demo")
    print("=" * 65)

    # Create 5 vehicles with different needs
    vehicles = [
        VehicleAgent("EV-001",       8.0,  80.0, 11.0,
                     datetime.now() + timedelta(hours=6),  UserTier.STANDARD),
        VehicleAgent("EV-002",       55.0, 90.0, 7.4,
                     datetime.now() + timedelta(hours=10), UserTier.PRIORITY),
        VehicleAgent("AMBULANCE-01", 40.0, 100.0, 22.0,
                     datetime.now() + timedelta(hours=2),  UserTier.EMERGENCY),
        VehicleAgent("EV-003",       72.0, 85.0, 11.0,
                     datetime.now() + timedelta(hours=12), UserTier.STANDARD),
        VehicleAgent("EV-004",       20.0, 95.0, 7.4,
                     datetime.now() + timedelta(hours=8),  UserTier.STANDARD),
    ]

    # Build charging requests
    requests = [v.build_charging_request() for v in vehicles]

    # Run the scheduler (100 kW total grid capacity)
    scheduler = SchedulerAgent(total_grid_capacity_kw=100.0)
    schedule  = scheduler.build_schedule(requests, horizon_hours=8)

    # Print the schedule
    scheduler.print_schedule(schedule)

    # Show the JSON payload VOLTMIND sends to Claude API
    payload = scheduler.to_voltmind_payload(schedule)
    print("\n--- JSON payload for Claude API (first vehicle) ---\n")
    print(json.dumps(payload["vehicles"][0], indent=2))

    # Simulate a reschedule when EV-002 disconnects
    print("\n\n--- EV-002 disconnects → VOLTMIND triggers reschedule ---\n")
    requests_updated = [r for r in requests if r.vehicle_id != "EV-002"]
    schedule2 = scheduler.reschedule(requests_updated, event="EV-002 disconnected")
    scheduler.print_schedule(schedule2)
