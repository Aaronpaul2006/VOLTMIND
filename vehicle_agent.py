"""
VOLTMIND - Vehicle Agent
Each EV that connects gets one VehicleAgent instance.
It monitors the vehicle's state and calculates an urgency score
that VOLTMIND uses to prioritize charging.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid


# ─── Enums ────────────────────────────────────────────────────────────────────

class UserTier(Enum):
    EMERGENCY = 3    # ambulance, police, medical
    PRIORITY  = 2    # fleet, premium subscription
    STANDARD  = 1    # regular user


class ChargingStatus(Enum):
    WAITING    = "waiting"      # registered, not yet charging
    CHARGING   = "charging"     # actively receiving power
    THROTTLED  = "throttled"    # charging at reduced rate
    PAUSED     = "paused"       # temporarily paused by VOLTMIND
    COMPLETE   = "complete"     # reached target SoC
    DISCONNECTED = "disconnected"


# ─── Data class for the charging request packet ───────────────────────────────

@dataclass
class ChargingRequest:
    """
    Sent from VehicleAgent → VOLTMIND when a vehicle first connects.
    VOLTMIND reads this to understand what the vehicle needs.
    """
    agent_id:       str
    vehicle_id:     str
    user_tier:      UserTier
    current_soc:    float       # battery % right now  (0–100)
    target_soc:     float       # battery % user wants (0–100)
    max_charge_kw:  float       # hardware limit of this charger (kW)
    departure_time: datetime    # when user needs the car ready
    urgency_score:  float       # calculated by VehicleAgent
    connected_at:   datetime


# ─── The Vehicle Agent ────────────────────────────────────────────────────────

class VehicleAgent:
    """
    Digital twin for one EV charging session.

    Responsibilities:
      1. Store and update vehicle state (battery %, charge rate, status)
      2. Calculate an urgency score for VOLTMIND's priority ranking
      3. Receive throttle commands from VOLTMIND and apply them
      4. Report session summary when complete

    Usage:
        agent = VehicleAgent(
            vehicle_id     = "EV-001",
            current_soc    = 15.0,
            target_soc     = 90.0,
            max_charge_kw  = 11.0,
            departure_time = datetime(2025, 1, 1, 7, 30),
            user_tier      = UserTier.STANDARD
        )
        request = agent.build_charging_request()   # send this to VOLTMIND
        agent.apply_throttle(7.0)                  # VOLTMIND calls this back
    """

    def __init__(
        self,
        vehicle_id:     str,
        current_soc:    float,
        target_soc:     float,
        max_charge_kw:  float,
        departure_time: datetime,
        user_tier:      UserTier = UserTier.STANDARD,
    ):
        # ── Identity ──────────────────────────────────────────────────────────
        self.agent_id   = str(uuid.uuid4())[:8]   # short unique ID
        self.vehicle_id = vehicle_id

        # ── Battery state ─────────────────────────────────────────────────────
        self.current_soc   = current_soc
        self.target_soc    = target_soc
        self.soc_needed    = max(0.0, target_soc - current_soc)

        # ── Charger hardware ──────────────────────────────────────────────────
        self.max_charge_kw     = max_charge_kw
        self.current_charge_kw = 0.0   # updated by apply_throttle()

        # ── Schedule ──────────────────────────────────────────────────────────
        self.departure_time = departure_time
        self.connected_at   = datetime.now()

        # ── User profile ──────────────────────────────────────────────────────
        self.user_tier = user_tier

        # ── Live status ───────────────────────────────────────────────────────
        self.status = ChargingStatus.WAITING
        self.status_log: list[dict] = []

        # ── Compute urgency immediately on creation ───────────────────────────
        self.urgency_score = self._calculate_urgency()

    # ── Core: urgency calculation ─────────────────────────────────────────────

    def _calculate_urgency(self) -> float:
        """
        Urgency score = weighted combination of:
          - battery deficit  (low battery = more urgent)
          - time pressure    (departure soon = more urgent)
          - user tier        (emergency users always score highest)

        Returns a float 0–100. Higher = charge me sooner.

        Formula breakdown:
          battery_factor : how much charge is still needed (0–1)
          time_factor    : how little time remains (0–1)
          tier_multiplier: emergency=3x, priority=2x, standard=1x
        """

        # 1. Battery deficit factor (0.0 → 1.0)
        battery_factor = self.soc_needed / 100.0

        # 2. Time pressure factor (0.0 → 1.0)
        now = datetime.now()
        total_minutes = max(1, (self.departure_time - self.connected_at).total_seconds() / 60)
        remaining_minutes = max(0, (self.departure_time - now).total_seconds() / 60)
        time_factor = 1.0 - (remaining_minutes / total_minutes)
        time_factor = max(0.0, min(1.0, time_factor))  # clamp to 0–1

        # 3. Tier multiplier
        tier_multiplier = self.user_tier.value  # EMERGENCY=3, PRIORITY=2, STANDARD=1

        # 4. Weighted urgency (battery matters more than time pressure)
        raw_score = (
            (battery_factor * 0.60) +   # 60% weight → how empty the battery is
            (time_factor    * 0.40)      # 40% weight → how soon departure is
        ) * tier_multiplier

        # Normalise to 0–100 (tier_multiplier max is 3)
        score = min(100.0, raw_score * 100 / 3)

        return round(score, 2)

    # ── Build the packet sent to VOLTMIND ─────────────────────────────────────

    def build_charging_request(self) -> ChargingRequest:
        """
        Creates a ChargingRequest snapshot.
        Call this when the vehicle first connects, and whenever
        state changes significantly (e.g. user updates departure time).
        """
        self.urgency_score = self._calculate_urgency()   # refresh before sending

        return ChargingRequest(
            agent_id       = self.agent_id,
            vehicle_id     = self.vehicle_id,
            user_tier      = self.user_tier,
            current_soc    = self.current_soc,
            target_soc     = self.target_soc,
            max_charge_kw  = self.max_charge_kw,
            departure_time = self.departure_time,
            urgency_score  = self.urgency_score,
            connected_at   = self.connected_at,
        )

    def to_dict(self) -> dict:
        """JSON-serialisable version — used when sending to Claude API."""
        return {
            "agent_id":        self.agent_id,
            "vehicle_id":      self.vehicle_id,
            "user_tier":       self.user_tier.name,
            "current_soc":     self.current_soc,
            "target_soc":      self.target_soc,
            "soc_needed":      self.soc_needed,
            "max_charge_kw":   self.max_charge_kw,
            "current_charge_kw": self.current_charge_kw,
            "departure_time":  self.departure_time.isoformat(),
            "urgency_score":   self.urgency_score,
            "status":          self.status.value,
        }

    # ── Receive commands from VOLTMIND ────────────────────────────────────────

    def apply_throttle(self, kw: float) -> None:
        """
        VOLTMIND calls this to set the actual charge rate.
        The Vehicle Agent validates the value, updates status,
        and (in a real system) sends the command to the charger hardware.

        Args:
            kw: target charge rate in kilowatts. 0 = pause charging.
        """
        kw = max(0.0, min(kw, self.max_charge_kw))   # clamp to hardware limits

        self.current_charge_kw = kw

        if kw == 0:
            self.status = ChargingStatus.PAUSED
        elif kw < self.max_charge_kw * 0.5:
            self.status = ChargingStatus.THROTTLED
        else:
            self.status = ChargingStatus.CHARGING

        self._log(f"Throttle set to {kw} kW → status: {self.status.value}")

        # In a real system you would call the OCPP library here:
        # ocpp_client.set_charging_profile(connector_id=1, charge_rate_kw=kw)

    def update_soc(self, new_soc: float) -> None:
        """
        Called every few minutes as the car's battery level updates.
        Recalculates urgency and checks if target is reached.
        """
        self.current_soc = new_soc
        self.soc_needed  = max(0.0, self.target_soc - new_soc)
        self.urgency_score = self._calculate_urgency()

        if new_soc >= self.target_soc:
            self.status = ChargingStatus.COMPLETE
            self.current_charge_kw = 0.0
            self._log(f"Target SoC {self.target_soc}% reached. Session complete.")

    def disconnect(self) -> dict:
        """
        Called when the user unplugs. Returns a session summary
        that VOLTMIND logs to the database.
        """
        self.status = ChargingStatus.DISCONNECTED
        self.current_charge_kw = 0.0
        summary = {
            "agent_id":       self.agent_id,
            "vehicle_id":     self.vehicle_id,
            "final_soc":      self.current_soc,
            "target_reached": self.current_soc >= self.target_soc,
            "disconnected_at": datetime.now().isoformat(),
        }
        self._log("Vehicle disconnected.")
        return summary

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _log(self, message: str) -> None:
        entry = {"time": datetime.now().isoformat(), "msg": message}
        self.status_log.append(entry)
        print(f"[VehicleAgent {self.agent_id}] {message}")

    def __repr__(self) -> str:
        return (
            f"VehicleAgent(id={self.agent_id}, vehicle={self.vehicle_id}, "
            f"soc={self.current_soc}%→{self.target_soc}%, "
            f"urgency={self.urgency_score}, status={self.status.value})"
        )


# ─── Quick demo: run this file directly to see it work ────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  VOLTMIND — Vehicle Agent Demo")
    print("=" * 55)

    # Simulate 3 vehicles connecting at the same time
    agents = [
        VehicleAgent(
            vehicle_id     = "EV-001",
            current_soc    = 8.0,
            target_soc     = 80.0,
            max_charge_kw  = 11.0,
            departure_time = datetime(2025, 7, 1, 7, 0),   # 7 AM → very urgent
            user_tier      = UserTier.STANDARD,
        ),
        VehicleAgent(
            vehicle_id     = "EV-002",
            current_soc    = 55.0,
            target_soc     = 90.0,
            max_charge_kw  = 7.4,
            departure_time = datetime(2025, 7, 1, 12, 0),  # noon → moderate
            user_tier      = UserTier.PRIORITY,
        ),
        VehicleAgent(
            vehicle_id     = "AMBULANCE-01",
            current_soc    = 40.0,
            target_soc     = 100.0,
            max_charge_kw  = 22.0,
            departure_time = datetime(2025, 7, 1, 8, 0),   # 8 AM, emergency
            user_tier      = UserTier.EMERGENCY,
        ),
    ]

    print("\n--- Charging requests sent to VOLTMIND ---\n")
    requests = []
    for agent in agents:
        req = agent.build_charging_request()
        requests.append(req)
        print(f"  {agent.vehicle_id:15s}  tier={req.user_tier.name:10s}  "
              f"SoC={req.current_soc:5.1f}%  urgency={req.urgency_score:6.2f}")

    # Sort by urgency so VOLTMIND can prioritise
    requests.sort(key=lambda r: r.urgency_score, reverse=True)

    print("\n--- Priority ranking (highest urgency first) ---\n")
    for rank, req in enumerate(requests, 1):
        print(f"  #{rank}  {req.vehicle_id:15s}  urgency={req.urgency_score:6.2f}")

    print("\n--- VOLTMIND applies throttle commands ---\n")
    # Simulate VOLTMIND telling each agent how much power to draw
    agents[0].apply_throttle(11.0)   # EV-001: full power (most urgent)
    agents[1].apply_throttle(4.0)    # EV-002: throttled (moderate urgency)
    agents[2].apply_throttle(22.0)   # AMBULANCE: full power (emergency)

    print("\n--- SoC update 30 mins later ---\n")
    agents[0].update_soc(25.0)
    agents[2].update_soc(75.0)

    print("\n--- Final agent states ---\n")
    for agent in agents:
        print(f"  {agent}")

    print("\n--- JSON snapshot (sent to Claude API) ---\n")
    import json
    print(json.dumps(agents[0].to_dict(), indent=2))
