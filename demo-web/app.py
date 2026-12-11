"""Fairwinds Routefinder demo: a password-protected web front end for the engine.

    GET  /                  the search page (after login)
    POST /api/plan          free text -> structured trip plan (LLM fills a schema; code checks every place/date)
    POST /api/rank          engine: every (starting place x routing x day) door-to-door scenario, ranked; top 5
    POST /api/check         live check of those 5 (one SerpApi search per date), matched back to each
    GET  /code              read-only browser of the project's source code
    GET  /health            liveness probe (no login)

Run locally:  uv run --group demo uvicorn demo.app:app --reload   (from the repo root)
Settings (environment): DEMO_PASSWORD, DEMO_SECRET, DEMO_STATE_DIR, DEMO_SOURCE_DIR,
DEMO_DAILY_CAP, DEMO_TOTAL_CAP, DEMO_LLM_DAILY_CAP, SERPAPI_API_KEY, OPENROUTER_API_KEY (or the repo's .env).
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
from demo import plan as trip_plan  # noqa: E402
from demo.lock import MANIFEST, is_open  # noqa: E402
from demo.lock import group as lock_group  # noqa: E402
from routefinder.geo.places import lookup_place  # noqa: E402
from routefinder.geo.regions import resolve_destination  # noqa: E402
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


# ---------- trip plan: free text -> structured plan, every place and date checked by code ----------

LLM_BUDGET = live.Budget(STATE / "llm_budget.json", int(os.environ.get("DEMO_LLM_DAILY_CAP", "300")),
                         int(os.environ.get("DEMO_LLM_TOTAL_CAP", "3000")))
MAX_DAYS = 21          # departure options (place x day) in one search
LLM_MODEL = os.environ.get("DEMO_LLM_MODEL", "google/gemini-3.5-flash")
MAX_ORIGINS = 4
MAX_DESTS = 3


class TextIn(BaseModel):
    text: str = Field(min_length=3, max_length=3000)


class Departure(BaseModel):
    origin: str = Field(min_length=2, max_length=160)
    dates: list[date] = Field(min_length=1, max_length=31)
    why: str = Field("", max_length=200)


class Plan(BaseModel):
    departures: list[Departure] = Field(min_length=1, max_length=MAX_ORIGINS)
    destinations: list[str] = Field(min_length=1, max_length=MAX_DESTS)
    max_ground_hours: float = Field(2.5, ge=0.5, le=4.0)
    priority: str = Field("value", pattern="^(value|cost|time)$")


def _check_plan(raw: dict) -> dict:
    """Validate the model's plan with plain code: real dates in range, places found, sizes capped.
    Anything that fails becomes a question for the traveler (with choices when the place is ambiguous)."""
    questions: list[dict] = [{"q": q, "choices": []} for q in raw.get("questions") or []]
    lo, hi = date.today() + timedelta(days=1), date.today() + timedelta(days=330)
    merged: dict[str, dict] = {}
    for d in raw.get("departures") or []:
        origin = (d.get("origin") or "").strip()
        if not origin:
            continue
        days = set()
        for x in d.get("dates") or []:
            try:
                day = date.fromisoformat(x)
            except (TypeError, ValueError):
                continue
            if lo <= day <= hi:
                days.add(day)
        m = merged.setdefault(origin.lower(), {"origin": origin, "dates": set(), "why": []})
        m["dates"] |= days
        if d.get("why"):
            m["why"].append(d["why"])
    deps = [m for m in merged.values() if m["dates"]]
    if merged and not deps and not raw.get("questions"):
        questions.append({"q": "Which days could you leave? (between tomorrow and about 11 months from now)",
                          "choices": []})
    if len(deps) > MAX_ORIGINS:
        questions.append({"q": f"That's {len(deps)} starting places; which {MAX_ORIGINS} matter most?",
                          "choices": []})
    total = sum(len(m["dates"]) for m in deps)
    if total > MAX_DAYS:
        questions.append({"q": f"That's {total} possible departure days; could you narrow it to {MAX_DAYS} "
                               f"or fewer (e.g. specific weekends)?", "choices": []})
    places = []
    cur = _con.cursor()
    for m in deps[:MAX_ORIGINS]:
        with _con_lock:
            found = lookup_place(cur, m["origin"])
        if found.place:
            places.append({"text": m["origin"], "name": found.place.name, "lat": found.place.lat,
                           "lon": found.place.lon, "dates": sorted(x.isoformat() for x in m["dates"]),
                           "why": "; ".join(dict.fromkeys(m["why"]))})
        elif found.choices:
            questions.append({"q": f"Which \"{m['origin']}\" do you leave from?", "choices": found.choices[:6]})
        else:
            questions.append({"q": f"We couldn't find \"{m['origin']}\". Could you give a street address with "
                                   f"town and state, or a ZIP code?", "choices": []})
    dests = []
    for text in [t.strip() for t in raw.get("destinations") or [] if t.strip()][:MAX_DESTS]:
        with _con_lock:
            r = resolve_destination(cur, text)
        if r.ambiguous:
            questions.append({"q": f"Which \"{text}\" are you going to?", "choices": r.choices[:6]})
        elif not r.found:
            questions.append({"q": f"We couldn't find an airport for \"{text}\". Where exactly are you going?",
                              "choices": []})
        else:
            coords = _airport_coords(set(r.airports))
            pts = [coords[a] for a in r.airports if a in coords]
            dests.append({"text": text, "label": r.label, "airports": r.airports,
                          "lat": sum(p[0] for p in pts) / len(pts) if pts else None,
                          "lon": sum(p[1] for p in pts) / len(pts) if pts else None})
    asked = bool(raw.get("questions"))       # the reader already asked: don't repeat it in other words
    if not deps and not asked:
        questions.append({"q": "Where will you leave from, and on which days?", "choices": []})
    if not raw.get("destinations") and not asked:
        questions.append({"q": "Where are you going?", "choices": []})
    hours = raw.get("max_ground_hours")
    hours = min(4.0, max(0.5, float(hours))) if isinstance(hours, (int, float)) else 2.5
    plan = {"departures": [{"origin": p["text"], "dates": p["dates"], "why": p["why"]} for p in places],
            "destinations": [d["text"] for d in dests], "max_ground_hours": hours,
            "priority": raw.get("priority") if raw.get("priority") in ("value", "cost", "time") else "value"}
    ready = not questions and bool(places) and bool(dests)
    return {"plan": plan, "places": places, "dests": dests, "questions": questions, "ready": ready,
            "summary": raw.get("summary", ""), "assumptions": raw.get("assumptions") or [],
            "days": sum(len(p["dates"]) for p in places)}


@app.post("/api/plan")
def make_plan(t: TextIn):
    if not LLM_BUDGET.take():
        raise HTTPException(429, "The demo's trip-reader budget is used up for today.")
    try:
        raw = trip_plan.parse(t.text, settings.openrouter_api_key, LLM_MODEL)
    except trip_plan.PlanError as e:
        raise HTTPException(503, str(e)) from None
    return _check_plan(raw)


# ---------- scenarios: every (starting place x routing x day), ranked ----------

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
VALUE_OF_TIME = 30.0          # $ per door-to-door hour, for "best value"
PER_ROUTING = 2               # at most this many dates of the same routing in the top 5
MISS_COST = 150.0             # $ cost of planning a trip on a day the flight turns out not to fly
FACTORS = json.loads((HERE / "date_factors.json").read_text(encoding="utf-8"))
HIDDEN = ("fare", "value", "expected_cost")   # predicted prices rank trips but are never shown (see below)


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
        why.append(f"{DOW[dep.weekday()]}s usually {'pricier' if f_w > 1 else 'cheaper'}")
    if abs(f_d - 1) >= 0.05:
        why.append(f"{dba} days ahead: usually {'pricier' if f_d > 1 else 'cheaper'}")
    if hol is not None and abs(f_h - 1) >= 0.05:
        why.append(f"holiday period: usually {'pricier' if f_h > 1 else 'cheaper'}")
    return f_w * f_d * f_h, why


_runs: dict[str, dict] = {}


def _run(p: Plan) -> dict:
    """One engine search per (starting place, destination) for the months involved, then every
    (place, routing, day) scenario priced (internally) and ranked. Cached per plan."""
    key = p.model_dump_json()
    if key in _runs:
        return _runs[key]
    t0 = time.perf_counter()
    lo, hi = date.today() + timedelta(days=1), date.today() + timedelta(days=330)
    deps = []
    for d in p.departures:
        days = sorted({x for x in d.dates if lo <= x <= hi})
        if days:
            deps.append((d, days))
    if not deps:
        raise HTTPException(400, "No departure day between tomorrow and about 11 months from now.")
    if sum(len(days) for _, days in deps) > MAX_DAYS:
        raise HTTPException(400, f"Keep it to {MAX_DAYS} departure days or fewer in total.")
    scenarios, origins, dests, access, routings = [], [], {}, {}, {}
    factors: dict[date, tuple[float, list[str]]] = {}
    codes: set[str] = set()
    for oi, (dep, days) in enumerate(deps):
        place = None
        for text in p.destinations:
            query = Query(origin=dep.origin, destination=text, max_drive_hours=p.max_ground_hours,
                          months=sorted({d.month for d in days}), sort="time", limit=1000)
            with _con_lock:
                try:
                    res = engine.search(_con.cursor(), query)
                except engine.SearchError as e:
                    raise HTTPException(422, {"message": e.message, "choices": e.choices}) from None
            place = res.origin_place
            di = dests.setdefault(text, {"idx": len(dests), "text": text, "label": res.destination_label,
                                         "airports": res.destination_airports})["idx"]
            options = [o for o in res.options if o.fare and o.fare.likely]
            for o in options:
                codes |= {leg.origin for leg in o.flights} | {leg.dest for leg in o.flights}
            coords = _airport_coords(codes)
            for o in options:
                base = _scenario(o, coords)
                a = (oi, base["origin"])
                if a not in access or base["ground"]["minutes"] < access[a]["minutes"]:
                    access[a] = {"o": oi, "code": base["origin"], "minutes": base["ground"]["minutes"],
                                 "mode": base["ground"]["mode"]}
                rk = (base["origin"], base["via"], base["dest"])
                routings.setdefault(rk, {"from": rk[0], "via": rk[1], "to": rk[2], "scenarios": 0})
                flies = _operating_days(o)
                p_fly = _p_flies(o, flies)
                for d in days:
                    if flies is not None and d.weekday() not in flies:
                        continue
                    if d not in factors:
                        factors[d] = _date_factor(d)
                    f, why = factors[d]
                    fare = base["fare"]
                    s = {**base, "o_idx": oi, "d_idx": di, "from": place.name, "date": d.isoformat(),
                         "date_label": f"{DOW[d.weekday()]} {d.day} {d.strftime('%b')}", "why_day": dep.why,
                         "days_known": flies is not None, "p_flies": p_fly, "price_why": why,
                         "fare": {"likely": round(fare["likely"] * f), "low": round(fare["low"] * f),
                                  "high": round(fare["high"] * f), "basis": fare["basis"], "factor": round(f, 3)}}
                    risk = (1 - p_fly) * MISS_COST
                    s["value"] = round(s["fare"]["likely"] + VALUE_OF_TIME * s["door_minutes"] / 60 + risk)
                    s["expected_cost"] = round(s["fare"]["likely"] + risk)
                    routings[rk]["scenarios"] += 1
                    scenarios.append(s)
        origins.append({"idx": oi, "text": dep.origin, "name": place.name if place else dep.origin,
                        "lat": place.lat if place else None, "lon": place.lon if place else None,
                        "dates": [d.isoformat() for d in days], "why": dep.why})
    sort_key = {"value": lambda s: (s["value"], s["door_minutes"]),
                "cost": lambda s: (s["expected_cost"], s["door_minutes"]),
                "time": lambda s: (s["p_flies"] < 0.6, 0 if s["nonstop"] else 1, s["door_minutes"],
                                   s["fare"]["likely"])}[p.priority]
    scenarios.sort(key=sort_key)
    # spread the top 5 over the traveler's options: with several (place, day) options, at most
    # ceil(5 / options) per option (min 2), so 5 near-copies of one day don't crowd out the rest
    slots = max(PER_ROUTING, math.ceil(TOP / max(1, len({(s["o_idx"], s["date"]) for s in scenarios}))))
    top, per, pair_day, per_opt = [], {}, set(), {}
    for s in scenarios:
        r = (s["origin"], s["via"], s["dest"])
        pd = (s["origin"], s["dest"], s["date"])     # fares are per airport pair: one routing per pair and day
        od = (s["o_idx"], s["date"])
        if per.get(r, 0) >= PER_ROUTING or pd in pair_day or per_opt.get(od, 0) >= slots:
            continue
        pair_day.add(pd)
        per[r] = per.get(r, 0) + 1
        per_opt[od] = per_opt.get(od, 0) + 1
        top.append(s)
        if len(top) == TOP:
            break
    for i, s in enumerate(top, 1):
        s["rank"] = i
    coords = _airport_coords(codes)
    for dd in dests.values():      # map pin: middle of the destination's airports that have routes
        pts = [coords[a] for a in dd["airports"] if a in coords] or \
              [v for k, v in _airport_coords(set(dd["airports"])).items()]
        dd["lat"] = sum(x[0] for x in pts) / len(pts) if pts else None
        dd["lon"] = sum(x[1] for x in pts) / len(pts) if pts else None
    out = {"top": top, "scenarios": len(scenarios), "routings": list(routings.values()), "origins": origins,
           "destinations": list(dests.values()), "access": list(access.values()),
           "airports": {k: {"lat": v[0], "lon": v[1], "city": v[2]} for k, v in coords.items()},
           "days": sorted({s["date"] for s in scenarios}),
           "engine_searches": len(deps) * len(p.destinations), "seconds": round(time.perf_counter() - t0, 2)}
    if len(_runs) > 64:
        _runs.clear()
    _runs[key] = out
    return out


def _public(s: dict) -> dict:
    return {k: v for k, v in s.items() if k not in HIDDEN}


@app.post("/api/rank")
def rank(p: Plan):
    r = _run(p)
    return {
        "origins": r["origins"], "destinations": r["destinations"], "airports": r["airports"],
        "access": r["access"], "routings": r["routings"], "days": r["days"],
        "scenarios_ranked": r["scenarios"], "engine_searches": r["engine_searches"],
        "top": [_public(s) for s in r["top"]],
        "value_of_time": VALUE_OF_TIME, "miss_cost": MISS_COST, "backtest": FACTORS["backtest"],
        "seconds": r["seconds"], "budget": BUDGET.status(),
    }


@app.post("/api/check")
def check(p: Plan):
    r = _run(p)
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
            m = live.match(s, real_by_date[s["date"]])
            m.pop("vs_prediction", None)
            matched.append(m)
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


def _code_files() -> tuple[list[str], dict[str, dict]]:
    """(readable files, {locked folder: totals}). Locked = not allowed by demo/lock.py: counted, never served.
    The deployed source export holds no locked contents at all (package.py removes them; _locked.json counts them)."""
    out, locked = [], {}
    manifest = SOURCE / MANIFEST
    if manifest.is_file():
        locked.update(json.loads(manifest.read_text(encoding="utf-8")))
    for r in CODE_ROOTS + ["LOCKED.md"]:
        p = SOURCE / r
        cands = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else []
        for f in cands:
            rel = f.relative_to(SOURCE).as_posix()
            if f.suffix not in CODE_EXT or SKIP_PARTS & set(rel.split("/")) or "partner" in f.name.lower() \
                    or f.stat().st_size >= 400_000:
                continue
            if is_open(rel):
                out.append(rel)
                continue
            n = sum(1 for _ in f.open(encoding="utf-8", errors="replace"))    # full checkout (local runs)
            g = locked.setdefault(lock_group(rel), {"files": 0, "lines": 0, "python_files": 0, "python_lines": 0,
                                               "test_files": 0})
            g["files"] += 1
            g["lines"] += n
            if rel.endswith(".py"):
                g["python_files"] += 1
                g["python_lines"] += n
                g["test_files"] += "/tests/" in f"/{rel}"
    return out, locked


_files_cache: tuple[list[str], dict[str, dict]] | None = None


def _files() -> tuple[list[str], dict[str, dict]]:
    global _files_cache
    if _files_cache is None:
        _files_cache = _code_files()
    return _files_cache


@app.get("/code")
def code_page():
    return FileResponse(STATIC / "code.html")


@app.get("/code/files")
def code_files():
    files, locked = _files()
    stats = {"files": len(files), "python_files": 0, "python_lines": 0, "test_files": 0,
             "locked_files": sum(g["files"] for g in locked.values()),
             "locked_lines": sum(g["lines"] for g in locked.values())}
    for f in files:
        if f.endswith(".py"):
            stats["python_files"] += 1
            stats["python_lines"] += sum(1 for _ in (SOURCE / f).open(encoding="utf-8", errors="replace"))
            stats["test_files"] += f.startswith(("tests/", "price-engine/tests/"))
    for g in locked.values():
        stats["files"] += g["files"]
        stats["python_files"] += g["python_files"]
        stats["python_lines"] += g["python_lines"]
        stats["test_files"] += g["test_files"]
    return {"files": files, "locked": locked, "stats": stats}


@app.get("/code/raw")
def code_raw(path: str):
    files, _ = _files()
    if not is_open(path) or path not in files:
        raise HTTPException(404)
    return PlainTextResponse((SOURCE / path).read_text(encoding="utf-8", errors="replace"))
