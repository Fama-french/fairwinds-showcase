"""Live check of the engine's top scenarios: ONE SerpApi Google Flights search per demo query.

"Predict first, check last": the engine ranks every door-to-door scenario from public data; only the top 5
are checked against live prices, in a single multi-airport search (all their origin airports x all their
destination airports, one date). Results are matched back to each scenario by routing.

Guardrails (CEO decision D-021, 2026-12-11): only airport codes and a date are sent; every response is
cached on disk (same airports + date = free); hard daily and total caps stop live calls, after which the
demo shows predictions only.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import httpx

API = "https://serpapi.com/search.json"
_lock = threading.Lock()


@dataclass
class Leg:
    flight: str
    airline: str
    origin: str
    dest: str
    dep: str          # "YYYY-MM-DD HH:MM" local
    arr: str
    minutes: int


@dataclass
class Itinerary:
    price: float | None
    minutes: int                      # gate-to-gate incl. layover
    legs: list[Leg] = field(default_factory=list)

    @property
    def origin(self) -> str:
        return self.legs[0].origin

    @property
    def dest(self) -> str:
        return self.legs[-1].dest

    @property
    def via(self) -> str | None:
        return self.legs[0].dest if len(self.legs) == 2 else None

    @property
    def layover(self) -> int:
        return self.minutes - sum(leg.minutes for leg in self.legs)

    def as_dict(self) -> dict:
        return {"price": self.price, "minutes": self.minutes, "origin": self.origin, "dest": self.dest,
                "via": self.via, "legs": [leg.__dict__ for leg in self.legs]}


MAX_LAYOVER = 360        # minutes; same cap as the engine's connections (settings.layover_max)


def parse(resp: dict) -> list[Itinerary]:
    """Itineraries with at most one stop and a layover of at most 6 h (longer ones aren't real options)."""
    out = []
    for it in resp.get("best_flights", []) + resp.get("other_flights", []):
        legs = it.get("flights") or []
        if not legs or len(legs) > 2:
            continue
        out.append(Itinerary(
            price=it.get("price"), minutes=int(it.get("total_duration") or 0),
            legs=[Leg(flight=(g.get("flight_number") or "").replace(" ", ""), airline=g.get("airline", ""),
                      origin=g["departure_airport"]["id"], dest=g["arrival_airport"]["id"],
                      dep=g["departure_airport"].get("time", ""), arr=g["arrival_airport"].get("time", ""),
                      minutes=int(g.get("duration") or 0)) for g in legs]))
    return [r for r in out if r.layover <= MAX_LAYOVER]


class Budget:
    """Persistent counter of live searches: a daily cap and a total cap (the free plan is shared)."""

    def __init__(self, path: Path, daily: int, total: int):
        self.path, self.daily, self.total = path, daily, total

    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"total": 0, "days": {}}

    def status(self) -> dict:
        s = self._load()
        today = s["days"].get(date.today().isoformat(), 0)
        return {"used_today": today, "daily_cap": self.daily, "used_total": s["total"], "total_cap": self.total,
                "left": max(0, min(self.daily - today, self.total - s["total"]))}

    def take(self) -> bool:
        with _lock:
            s = self._load()
            day = date.today().isoformat()
            if s["days"].get(day, 0) >= self.daily or s["total"] >= self.total:
                return False
            s["days"][day] = s["days"].get(day, 0) + 1
            s["total"] += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(s), encoding="utf-8")
            return True


def search(origins: list[str], dests: list[str], day: date, cache: Path, api_key: str, budget: Budget) -> dict:
    """One Google Flights search via SerpApi (one way, economy, up to 1 stop). Returns
    {"status": "live" | "cached" | "budget" | "error", "itineraries": [...], "searched_at": ...}."""
    path = cache / f"{'-'.join(sorted(origins))}_{'-'.join(sorted(dests))}_{day.isoformat()}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"status": "cached", "itineraries": parse(data), "searched_at": data.get("_searched_at")}
    if not api_key:
        return {"status": "error", "itineraries": [], "message": "live check not configured"}
    if not budget.take():
        return {"status": "budget", "itineraries": [],
                "message": "The demo's live-check budget is used up; showing predictions only."}
    params = {"engine": "google_flights", "departure_id": ",".join(origins), "arrival_id": ",".join(dests),
              "type": 2, "outbound_date": day.isoformat(), "stops": 2, "gl": "us", "hl": "en", "currency": "USD",
              "deep_search": "true", "api_key": api_key}
    try:
        r = httpx.get(API, timeout=150, params=params)
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError) as e:
        return {"status": "error", "itineraries": [], "message": f"live check failed ({type(e).__name__})"}
    if data.get("error") and not data.get("best_flights") and not data.get("other_flights"):
        # e.g. "Google Flights hasn't returned any results": a real answer, cache it too
        data = {"best_flights": [], "other_flights": [], "_note": str(data.get("error"))[:200]}
    data.pop("search_metadata", None)          # holds the request URL with the key
    data.pop("search_parameters", None)
    data["_searched_at"] = datetime.now().isoformat(timespec="minutes")
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return {"status": "live", "itineraries": parse(data), "searched_at": data["_searched_at"]}


def match(scenario: dict, real: list[Itinerary]) -> dict:
    """Real itineraries for one scenario: same routing (origin, via, dest), else same airport pair."""
    o, v, d = scenario["origin"], scenario["via"], scenario["dest"]
    exact = [r for r in real if (r.origin, r.via, r.dest) == (o, v, d)]
    pair = [r for r in real if (r.origin, r.dest) == (o, d)]
    pool, how = (exact, "same routing") if exact else (pair, "same airports, other routing")
    priced = [r for r in pool if r.price]
    if not priced:
        return {"found": False, "how": "not in the live results for this date"}
    cheapest = min(priced, key=lambda r: (r.price, r.minutes))
    fastest = min(priced, key=lambda r: (r.minutes, r.price))
    out = {"found": True, "how": how, "options_found": len(priced), "cheapest": cheapest.as_dict(),
           "fastest": fastest.as_dict()}
    out["exact"] = bool(exact)
    pred = scenario.get("fare") or {}
    if exact and pred.get("likely"):     # compare only like with like: the predicted routing itself
        p = cheapest.price
        out["vs_prediction"] = {"diff_pct": round(100 * (p - pred["likely"]) / pred["likely"]),
                                "in_range": bool(pred.get("low") and pred["low"] <= p <= pred["high"])}
    return out


def best_overall(real: list[Itinerary], ground: dict[str, int], dest_ground: dict[str, int]) -> dict | None:
    """Cheapest and fastest door-to-door real trips across all searched airports (to show what we missed)."""
    priced = [r for r in real if r.price and r.origin in ground]
    if not priced:
        return None

    def door(r: Itinerary) -> int:
        return ground[r.origin] + r.minutes + dest_ground.get(r.dest, 0)

    c = min(priced, key=lambda r: (r.price, door(r)))
    f = min(priced, key=lambda r: (door(r), r.price))
    return {"cheapest": {**c.as_dict(), "door_minutes": door(c)}, "fastest": {**f.as_dict(), "door_minutes": door(f)},
            "itineraries": len(priced)}
