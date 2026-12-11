"""Fairwinds Routefinder demo: a password-protected web front end for the engine.

    GET  /                  the search page (after login)
    POST /api/rank          engine: every (routing x date) door-to-door scenario in a date window, ranked; top 5
    POST /api/check         live check of those 5 (one SerpApi search per date), matched back to each
    GET  /code              read-only browser of the project's source code
    GET  /health            liveness probe (no login)

Run locally:  uv run --group demo uvicorn demo.app:app --reload   (from the repo root)
Settings (environment): DEMO_PASSWORD, DEMO_SECRET, DEMO_STATE_DIR, DEMO_SOURCE_DIR,
DEMO_DAILY_CAP, DEMO_TOTAL_CAP, SERPAPI_API_KEY (or the repo's .env).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import sys
import threading
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import duckdb  # noqa: E402
from fastapi import FastAPI, Form, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from demo import date_factors, live  # noqa: E402
from routefinder.models import Option, Query  # noqa: E402
from routefinder.search import engine  # noqa: E402
from routefinder.settings import settings  # noqa: E402

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
PASSWORD = os.environ.get("DEMO_PASSWORD", "")
SECRET = (os.environ.get("DEMO_SECRET") or hashlib.sha256(f"fw-{PASSWORD}".encode()).hexdigest()).encode()
STATE = Path(os.environ.get("DEMO_STATE_DIR", str(ROOT / "data" / "build" / "demo")))
SOURCE = Path(os.environ.get("DEMO_SOURCE_DIR", str(ROOT)))
BUDGET = live.Budget(STATE / "budget.json", int(os.environ.get("DEMO_DAILY_CAP", "30")),
                     int(os.environ.get("DEMO_TOTAL_CAP", "90")))
TOP = 5
COOKIE = "fw_demo"
SESSION_DAYS = 14

app = FastAPI(title="Fairwinds Routefinder demo", docs_url=None, redoc_url=None, openapi_url=None)
_con = duckdb.connect(str(settings.db_path), read_only=True)
_con_lock = threading.Lock()


# ---------- login ----------

def _token(expires: int) -> str:
    sig = hmac.new(SECRET, str(expires).encode(), hashlib.sha256).hexdigest()
    return f"{expires}.{sig}"


def _logged_in(request: Request) -> bool:
    tok = request.cookies.get(COOKIE, "")
    try:
        exp, _ = tok.split(".", 1)
        return int(exp) > time.time() and hmac.compare_digest(tok, _token(int(exp)))
    except ValueError:
        return False


@app.middleware("http")
async def gate(request: Request, call_next):
    open_paths = ("/login", "/health", "/static/")
    if not request.url.path.startswith(open_paths) and not _logged_in(request):
        if request.url.path.startswith("/api/") or request.url.path.startswith("/code/"):
            return JSONResponse({"error": "login required"}, status_code=401)
        return RedirectResponse("/login", status_code=303)
    return await call_next(request)


_failed: dict[str, list[float]] = {}


@app.get("/login")
def login_page():
    return FileResponse(STATIC / "login.html")


@app.post("/login")
def login(request: Request, password: str = Form(...)):
    ip = request.client.host if request.client else "?"
    recent = [t for t in _failed.get(ip, []) if t > time.time() - 600]
    if len(recent) >= 10:
        return RedirectResponse("/login?e=wait", status_code=303)
    if not PASSWORD or not hmac.compare_digest(password.strip(), PASSWORD):
        _failed[ip] = recent + [time.time()]
        return RedirectResponse("/login?e=1", status_code=303)
    resp = RedirectResponse("/", status_code=303)
    exp = int(time.time()) + SESSION_DAYS * 86400
    resp.set_cookie(COOKIE, _token(exp), max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax",
                    secure=request.url.scheme == "https")
    return resp


@app.get("/logout")
def logout():
    resp = RedirectResponse("/login", status_code=303)
    resp.delete_cookie(COOKIE)
    return resp


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/static/{name}")
def static(name: str):
    path = (STATIC / name).resolve()
    if path.parent != STATIC.resolve() or not path.is_file() or name.endswith(".html"):
        raise HTTPException(404)
    return FileResponse(path)


# ---------- search ----------

class SearchIn(BaseModel):
    origin: str = Field(min_length=2, max_length=120)
    destination: str = Field(min_length=2, max_length=80)
    day_from: date
    day_to: date
    max_drive_hours: float = Field(2.5, ge=0.5, le=4.0)
    sort: str = Field("value", pattern="^(value|cost|time)$")


def _airport_coords(codes: set[str]) -> dict[str, tuple[float, float, str]]:
    if not codes:
        return {}
    rows = _con.cursor().execute(
        f"SELECT iata, lat, lon, coalesce(city, name) FROM airport WHERE iata IN ({','.join('?' * len(codes))})",
        list(codes)).fetchall()
    return {r[0]: (r[1], r[2], r[3]) for r in rows}


def _km(a: tuple, b: tuple) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def _flight_minutes(leg, coords) -> tuple[int, bool]:
    """(minutes, measured?): typical real gate-to-gate time, else typical scheduled time, else from distance."""
    if leg.actual_minutes:
        return int(leg.actual_minutes), True
    if leg.times:
        return int(leg.times[0].elapsed_minutes), True
    a, b = coords.get(leg.origin), coords.get(leg.dest)
    if a and b:
        return int(35 + _km(a, b) / 760 * 60), False      # taxi/climb allowance + cruise ~760 km/h
    return 0, False


def _scenario(o: Option, coords) -> dict:
    legs = []
    flight_total, measured = 0, True
    for leg in o.flights:
        m, ok = _flight_minutes(leg, coords)
        flight_total += m
        measured &= ok
        t = leg.times[0] if leg.times else None
        legs.append({"origin": leg.origin, "dest": leg.dest, "airlines": leg.carrier_names or leg.carriers,
                     "minutes": m, "typical_dep": t.dep_local if t else None,
                     "typical_arr": t.arr_local if t else None, "flight": f"{t.carrier}{t.flight_number}" if t else None,
                     "days": t.days if t else None, "on_time": leg.on_time, "cancelled": leg.cancelled})
    ground = o.origin_ground.minutes
    dest_ground = o.dest_ground.minutes if o.dest_ground else 0
    door = o.total_minutes or (ground + flight_total + (o.layover_minutes or 0) + dest_ground)
    risk = next((r.split("~")[1] for r in o.reasons if r.startswith("missed connection risk")), None)
    f = o.fare
    return {
        "rank": o.rank, "origin": o.flights[0].origin, "via": o.via, "dest": o.flights[-1].dest,
        "origin_city": coords.get(o.flights[0].origin, (0, 0, ""))[2],
        "dest_city": coords.get(o.flights[-1].dest, (0, 0, ""))[2],
        "nonstop": o.is_nonstop, "legs": legs, "layover_minutes": o.layover_minutes,
        "ground": {"to": o.origin_ground.to_name, "mode": o.origin_ground.mode, "minutes": ground,
                   "basis": o.origin_ground.basis, "fare": o.origin_ground.fare_usd},
        "ground_alternatives": [{"mode": g.mode, "minutes": g.minutes, "fare": g.fare_usd,
                                 "modes": g.transit_modes} for g in o.ground_alternatives][:2],
        "dest_ground_minutes": dest_ground, "door_minutes": door, "door_estimated": not (o.total_minutes or measured),
        "weekly_flights": o.weekly_flights, "season": o.season.reason if o.season else None,
        "season_label": o.season.label if o.season else None, "confidence": o.confidence,
        "missed_connection_risk": risk,
        "fare": None if not (f and f.likely) else {"likely": f.likely, "low": f.low, "high": f.high,
                                                     "basis": f.period},
    }


DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MAX_WINDOW = 21
VALUE_OF_TIME = 30.0          # $ per door-to-door hour, for "best value"
PER_ROUTING = 2               # at most this many dates of the same routing in the top 5
MISS_COST = 150.0             # $ cost of planning a trip on a day the flight turns out not to fly
FACTORS = json.loads((HERE / "date_factors.json").read_text(encoding="utf-8"))


def _operating_days(o: Option) -> set[int] | None:
    """Weekdays (0 = Mon) every leg usually flies, from typical schedules; None = not known."""
    days = None
    for leg in o.flights:
        leg_days: set[int] = set()
        for t in leg.times:
            leg_days |= _parse_days(t.days)
        if not leg_days:
            continue
        days = leg_days if days is None else days & leg_days
    return days


def _parse_days(text: str) -> set[int]:
    text = (text or "").strip()
    if not text or text.lower().startswith("daily"):
        return set(range(7))
    out: set[int] = set()
    for part in text.replace(" ", "").split(","):
        if "–" in part or "-" in part:
            a, b = part.replace("–", "-").split("-", 1)
            if a[:3] in DOW and b[:3] in DOW:
                i, j = DOW.index(a[:3]), DOW.index(b[:3])
                k = i
                while True:
                    out.add(k)
                    if k == j:
                        break
                    k = (k + 1) % 7
        elif part[:3] in DOW:
            out.add(DOW.index(part[:3]))
    return out


def _p_flies(o: Option, known_days: set[int] | None) -> float:
    """Chance the routing flies on a given (allowed) day: known flying days ~0.9; unknown days = weekly flights / 7;
    lower when the season itself is uncertain or the route is new, announced, seasonal or ending."""
    p = 0.9 if known_days is not None else min(0.95, max(0.1, o.weekly_flights / 7))
    if o.season and o.season.label in ("uncertain", "new", "announced", "ending", "seasonal"):
        p *= 0.7
    return round(p, 2)


def _date_factor(dep: date) -> tuple[float, list[str]]:
    """Predicted price multiplier for a departure date, and why (date_factors.py, backtested)."""
    dba = max(0, (dep - date.today()).days)
    bucket = next(k for k in FACTORS["days_ahead"] if int(k.split("-")[0]) <= dba <= int(k.split("-")[1])) \
        if dba <= 400 else "120-400"
    f_w = FACTORS["weekday"][DOW[dep.weekday()]]
    f_d = FACTORS["days_ahead"][bucket]
    hol = date_factors.holiday_offset(dep)
    f_h = FACTORS["holiday"][str(hol)] if hol is not None else 1.0
    why = []
    if abs(f_w - 1) >= 0.05:
        why.append(f"{DOW[dep.weekday()]} {'+' if f_w > 1 else '−'}{abs(round(100 * (f_w - 1)))}%")
    if abs(f_d - 1) >= 0.05:
        why.append(f"{dba} days ahead {'+' if f_d > 1 else '−'}{abs(round(100 * (f_d - 1)))}%")
    if hol is not None and abs(f_h - 1) >= 0.05:
        why.append(f"holiday {'+' if f_h > 1 else '−'}{abs(round(100 * (f_h - 1)))}%")
    return f_w * f_d * f_h, why


def _window(q: SearchIn) -> list[date]:
    lo, hi = date.today() + timedelta(days=1), date.today() + timedelta(days=330)
    if q.day_to < q.day_from:
        raise HTTPException(400, "The latest date is before the earliest date.")
    if q.day_from < lo or q.day_to > hi:
        raise HTTPException(400, "Pick dates between tomorrow and about 11 months from now.")
    if (q.day_to - q.day_from).days >= MAX_WINDOW:
        raise HTTPException(400, f"Keep the window to {MAX_WINDOW} days or fewer.")
    return [q.day_from + timedelta(days=i) for i in range((q.day_to - q.day_from).days + 1)]


def _run(q: SearchIn) -> dict:
    """Engine search for the window's month(s), then every (routing, date) scenario priced and ranked."""
    days = _window(q)
    months = sorted({d.month for d in days})
    query = Query(origin=q.origin, destination=q.destination, max_drive_hours=q.max_drive_hours,
                  months=months, sort="time", limit=1000)
    with _con_lock:
        try:
            res = engine.search(_con.cursor(), query)
        except engine.SearchError as e:
            raise HTTPException(422, {"message": e.message, "choices": e.choices}) from None
    options = [o for o in res.options if o.fare and o.fare.likely]
    codes = {leg.origin for o in options for leg in o.flights} | {leg.dest for o in options for leg in o.flights}
    coords = _airport_coords(codes)
    factors = {d: _date_factor(d) for d in days}
    scenarios = []
    for o in options:
        base = _scenario(o, coords)
        flies = _operating_days(o)
        p_fly = _p_flies(o, flies)
        for d in days:
            if flies is not None and d.weekday() not in flies:
                continue
            f, why = factors[d]
            fare = base["fare"]
            s = {**base, "date": d.isoformat(), "date_label": f"{DOW[d.weekday()]} {d.day} {d.strftime('%b')}",
                 "days_known": flies is not None, "p_flies": p_fly, "price_why": why,
                 "fare": {"likely": round(fare["likely"] * f), "low": round(fare["low"] * f),
                          "high": round(fare["high"] * f), "basis": fare["basis"], "typical": fare["likely"],
                          "factor": round(f, 3)}}
            risk = (1 - p_fly) * MISS_COST
            s["value"] = round(s["fare"]["likely"] + VALUE_OF_TIME * s["door_minutes"] / 60 + risk)
            s["expected_cost"] = round(s["fare"]["likely"] + risk)
            scenarios.append(s)
    key = {"value": lambda s: (s["value"], s["door_minutes"]),
           "cost": lambda s: (s["expected_cost"], s["door_minutes"]),
           "time": lambda s: (s["p_flies"] < 0.6, 0 if s["nonstop"] else 1, s["door_minutes"],
                              s["fare"]["likely"])}[q.sort]
    scenarios.sort(key=key)
    top, per, pair_day = [], {}, set()
    for s in scenarios:
        r = (s["origin"], s["via"], s["dest"])
        pd = (s["origin"], s["dest"], s["date"])     # fares are per airport pair: one routing per pair and day
        if per.get(r, 0) >= PER_ROUTING or pd in pair_day:
            continue
        pair_day.add(pd)
        per[r] = per.get(r, 0) + 1
        top.append(s)
        if len(top) == TOP:
            break
    for i, s in enumerate(top, 1):
        s["rank"] = i
    calendar = []
    for d in days:
        here = [s for s in scenarios if s["date"] == d.isoformat()]
        calendar.append({"date": d.isoformat(), "label": f"{DOW[d.weekday()]} {d.day}",
                         "cheapest": min((s["fare"]["likely"] for s in here), default=None),
                         "scenarios": len(here), "in_top": sum(1 for s in top if s["date"] == d.isoformat())})
    return {"res": res, "top": top, "scenarios": len(scenarios), "routings": len(options), "days": days,
            "calendar": calendar}


@app.post("/api/rank")
def rank(q: SearchIn):
    t0 = time.perf_counter()
    r = _run(q)
    res = r["res"]
    return {
        "origin": res.origin_place.name, "destination": res.destination_label,
        "destination_airports": res.destination_airports,
        "origin_airports": sorted({o.flights[0].origin for o in res.options}),
        "routings": r["routings"], "dates": len(r["days"]), "scenarios_ranked": r["scenarios"], "top": r["top"],
        "calendar": r["calendar"], "value_of_time": VALUE_OF_TIME, "miss_cost": MISS_COST,
        "backtest": FACTORS["backtest"], "notes": res.warnings,
        "seconds": round(time.perf_counter() - t0, 2), "budget": BUDGET.status(),
    }


@app.post("/api/check")
def check(q: SearchIn):
    r = _run(q)
    top = r["top"]
    if not top:
        return {"status": "none", "scenarios": []}
    t0 = time.perf_counter()
    by_date: dict[str, list[dict]] = {}
    for s in top:
        by_date.setdefault(s["date"], []).append(s)
    searches, real_by_date, statuses, messages = [], {}, [], []
    for d, group in sorted(by_date.items()):
        origins = list(dict.fromkeys(s["origin"] for s in group))
        dests = list(dict.fromkeys(s["dest"] for s in group))
        out = live.search(origins, dests, date.fromisoformat(d), STATE / "serpapi_cache",
                          settings.serpapi_api_key, BUDGET)
        statuses.append(out["status"])
        if out.get("message"):
            messages.append(out["message"])
        real_by_date[d] = out["itineraries"]
        searches.append({"date": d, "from": origins, "to": dests, "status": out["status"],
                         "itineraries": len(out["itineraries"])})
    matched = []
    for s in top:
        if s["date"] in real_by_date and real_by_date[s["date"]]:
            matched.append(live.match(s, real_by_date[s["date"]]))
        else:
            st = next(x["status"] for x in searches if x["date"] == s["date"])
            matched.append({"found": False, "how": "live check budget used up" if st == "budget" else
                            "not in the live results for this date"})
    # cheapest and fastest real trips across every searched date
    ground = {s["origin"]: s["ground"]["minutes"] for s in top}
    dest_ground = {s["dest"]: s["dest_ground_minutes"] for s in top}
    best = None
    for d, real in real_by_date.items():
        b = live.best_overall(real, ground, dest_ground)
        if not b:
            continue
        for k in ("cheapest", "fastest"):
            b[k]["date"] = d
        if best is None:
            best = b
        else:
            if (b["cheapest"]["price"], b["cheapest"]["door_minutes"]) < (best["cheapest"]["price"],
                                                                            best["cheapest"]["door_minutes"]):
                best["cheapest"] = b["cheapest"]
            if (b["fastest"]["door_minutes"], b["fastest"]["price"]) < (best["fastest"]["door_minutes"],
                                                                         best["fastest"]["price"]):
                best["fastest"] = b["fastest"]
            best["itineraries"] += b["itineraries"]
    if best:
        keys = {(s["origin"], s["via"], s["dest"], s["date"]) for s in top}
        for k in ("cheapest", "fastest"):
            b = best[k]
            b["in_our_top5"] = (b["origin"], b["via"], b["dest"], b["date"]) in keys
            b["airports_in_our_top5"] = any((s["origin"], s["dest"], s["date"]) == (b["origin"], b["dest"], b["date"])
                                            for s in top)
    status = "budget" if statuses and all(x == "budget" for x in statuses) else \
        "error" if statuses and all(x == "error" for x in statuses) else \
        "cached" if statuses and all(x == "cached" for x in statuses) else "live"
    return {"status": status, "message": "; ".join(dict.fromkeys(messages)) or None, "searches": searches,
            "seconds": round(time.perf_counter() - t0, 1),
            "real_itineraries": sum(len(v) for v in real_by_date.values()),
            "scenarios": matched, "best": best, "budget": BUDGET.status()}


# ---------- code browser ----------

CODE_ROOTS = ["README.md", "pyproject.toml", "AGENTS.md", "CONTEXT.md", "src", "tests", "tools", "scripts", "demo",
              "specs", "price-engine", "_shared", "ceo", "docs", "_tools", "HISTORY.md"]
CODE_EXT = {".py", ".md", ".toml", ".ps1", ".sql", ".html", ".css", ".js", ".txt", ".csv", ".yml", ".yaml", ".json"}
SKIP_PARTS = {"__pycache__", ".venv", "data", "node_modules", ".pytest_cache", ".ruff_cache"}


def _code_files() -> list[str]:
    out = []
    for r in CODE_ROOTS:
        p = SOURCE / r
        if p.is_file():
            out.append(r)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                rel = f.relative_to(SOURCE)
                if f.is_file() and f.suffix in CODE_EXT and not SKIP_PARTS & set(rel.parts) \
                        and "partner" not in f.name.lower() and f.stat().st_size < 400_000:
                    out.append(rel.as_posix())
    return out


_files_cache: list[str] | None = None


@app.get("/code")
def code_page():
    return FileResponse(STATIC / "code.html")


@app.get("/code/files")
def code_files():
    global _files_cache
    if _files_cache is None:
        _files_cache = _code_files()
    stats = {"files": len(_files_cache), "python_files": 0, "python_lines": 0, "test_files": 0}
    for f in _files_cache:
        if f.endswith(".py"):
            stats["python_files"] += 1
            stats["python_lines"] += sum(1 for _ in (SOURCE / f).open(encoding="utf-8", errors="replace"))
            stats["test_files"] += f.startswith(("tests/", "price-engine/tests/"))
    return {"files": _files_cache, "stats": stats}


@app.get("/code/raw")
def code_raw(path: str):
    global _files_cache
    if _files_cache is None:
        _files_cache = _code_files()
    if path not in _files_cache:
        raise HTTPException(404)
    return PlainTextResponse((SOURCE / path).read_text(encoding="utf-8", errors="replace"))
