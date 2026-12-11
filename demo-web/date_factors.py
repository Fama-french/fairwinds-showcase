"""Learn how a route's price moves with the departure date, and test it out of sample.

    uv run python -I demo/date_factors.py PATH/TO/prices.duckdb      -> writes demo/date_factors.json

Model (plain, multiplicative): price(route, date) = typical fare x f_weekday x f_days_ahead x f_holiday.
Fitted as a log-linear least-squares fit on 'lowest price of the day' observations (public Google Flights /
Expedia datasets and our saved results; 5.28 M rows), *within* each (route, search day) group, so a route's
general price level and market drift cancel out and only the date effects remain.

Backtest (as if in the past): fit on searches made before 2026-06-01, test on searches made from 2026-07-01.
For each route and search day, take a 14-day window of departure dates: does the date we predict cheapest
cost within 10% of the real cheapest date? Compared with picking a date at random.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np

OUT = Path(__file__).resolve().parent / "date_factors.json"
DBA = [(0, 6), (7, 13), (14, 20), (21, 34), (35, 59), (60, 119), (120, 400)]
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
HOL_RANGE = 4          # days either side of a major holiday


def _nth(y, m, wd, n):
    d = date(y, m, 1)
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last(y, m, wd):
    d = (date(y, m + 1, 1) if m < 12 else date(y + 1, 1, 1)) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def holidays(y: int) -> list[date]:
    """US holidays that move travel demand: Memorial Day, July 4, Labor Day, Thanksgiving, Christmas, New Year."""
    return [_last(y, 5, 0), date(y, 7, 4), _nth(y, 9, 0, 1), _nth(y, 11, 3, 4), date(y, 12, 25), date(y, 1, 1),
            date(y + 1, 1, 1)]


def holiday_offset(d: date) -> int | None:
    """Signed days to the nearest major holiday, if within HOL_RANGE (negative = before it)."""
    best = None
    for h in holidays(d.year) + holidays(d.year - 1):
        k = (d - h).days
        if abs(k) <= HOL_RANGE and (best is None or abs(k) < abs(best)):
            best = k
    return best


def dba_bucket(days: int) -> int:
    for i, (a, b) in enumerate(DBA):
        if a <= days <= b:
            return i
    return len(DBA) - 1


N_HOL = 2 * HOL_RANGE + 1


def design(dows, dbas, hols) -> np.ndarray:
    """One-hot design: weekday (Mon = base), days-ahead bucket (35-59 = base), holiday offset (none = base)."""
    n = len(dows)
    X = np.zeros((n, 6 + (len(DBA) - 1) + N_HOL), dtype=np.float32)
    for i in range(n):
        if dows[i]:
            X[i, dows[i] - 1] = 1
        b = dbas[i]
        if b != 4:
            X[i, 6 + (b if b < 4 else b - 1)] = 1
        if hols[i] is not None:
            X[i, 6 + len(DBA) - 1 + hols[i] + HOL_RANGE] = 1
    return X


def load(con, where: str, sample: float) -> tuple:
    rows = con.execute(f"""
        WITH g AS (
            SELECT origin, dest, obs_date, dep_date, days_before, price,
                   median(price) OVER (PARTITION BY source, origin, dest, obs_date) AS med,
                   count(*) OVER (PARTITION BY source, origin, dest, obs_date) AS n
            FROM price_obs WHERE kind = 'lowest' AND price > 20 AND days_before BETWEEN 0 AND 330 AND {where})
        SELECT origin, dest, obs_date, dep_date, days_before, price, ln(price / med) AS y
        FROM g WHERE n >= 10 AND random() < {sample}""").fetchall()
    return rows


def features(rows):
    dows = [r[3].weekday() for r in rows]
    dbas = [dba_bucket(r[4]) for r in rows]
    hols = [holiday_offset(r[3]) for r in rows]
    return design(dows, dbas, hols)


def fit(con) -> dict:
    rows = load(con, "obs_date < DATE '2026-06-01'", 0.35)
    X = features(rows)
    y = np.array([r[6] for r in rows], dtype=np.float32)
    X1 = np.hstack([X, np.ones((len(X), 1), dtype=np.float32)])
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    w = np.exp(coef[:-1])
    f = {"weekday": {DOW[0]: 1.0, **{DOW[i + 1]: float(w[i]) for i in range(6)}},
         "days_ahead": {}, "holiday": {}, "rows_used": len(rows)}
    k = 6
    for i, (a, b) in enumerate(DBA):
        f["days_ahead"][f"{a}-{b}"] = 1.0 if i == 4 else float(w[k + (i if i < 4 else i - 1)])
    k += len(DBA) - 1
    for j in range(N_HOL):
        f["holiday"][str(j - HOL_RANGE)] = float(w[k + j])
    # normalise so that an ordinary date (avg weekday, 35-59 days ahead, no holiday) = 1
    m = sum(f["weekday"].values()) / 7
    f["weekday"] = {d: round(v / m, 4) for d, v in f["weekday"].items()}
    f["days_ahead"] = {d: round(v, 4) for d, v in f["days_ahead"].items()}
    f["holiday"] = {d: round(v, 4) for d, v in f["holiday"].items()}
    return f


def factor(f: dict, dep: date, today: date) -> float:
    dba = max(0, (dep - today).days)
    a, b = DBA[dba_bucket(dba)]
    h = holiday_offset(dep)
    return f["weekday"][DOW[dep.weekday()]] * f["days_ahead"][f"{a}-{b}"] * (f["holiday"][str(h)] if h is not None else 1)


def backtest(con, f: dict) -> dict:
    rows = con.execute("""
        SELECT origin, dest, obs_date, dep_date, price FROM price_obs
        WHERE kind = 'lowest' AND obs_date >= DATE '2026-07-01' AND price > 20
          AND days_before BETWEEN 14 AND 120""").fetchall()
    groups: dict = {}
    for o, d, obs, dep, p in rows:
        groups.setdefault((o, d, obs), {})[dep] = p
    rng = np.random.default_rng(0)
    hit_model, hit_random, n = 0, 0.0, 0
    keys = list(groups)
    rng.shuffle(keys)
    for key in keys[:20000]:
        g = groups[key]
        deps = sorted(g)
        if len(deps) < 14:
            continue
        start = deps[rng.integers(0, len(deps) - 13)]
        win = [x for x in deps if 0 <= (x - start).days < 14]
        if len(win) < 10:
            continue
        real = {x: g[x] for x in win}
        best = min(real.values())
        pick = min(win, key=lambda x: factor(f, x, key[2]))
        hit_model += real[pick] <= best * 1.10
        hit_random += sum(real[x] <= best * 1.10 for x in win) / len(win)
        n += 1
    return {"windows": n, "model_pick_within_10pct_of_cheapest_date": round(hit_model / n, 3),
            "random_pick_within_10pct": round(hit_random / n, 3),
            "test": "searches made 2026-07-01 onward, departures 14-120 days ahead, 14-day windows",
            "fit": "searches made before 2026-06-01"}


def main() -> None:
    con = duckdb.connect(sys.argv[1], read_only=True)
    f = fit(con)
    f["backtest"] = backtest(con, f)
    OUT.write_text(json.dumps(f, indent=1), encoding="utf-8")
    print(json.dumps(f, indent=1))


if __name__ == "__main__":
    main()
