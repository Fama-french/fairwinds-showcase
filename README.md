# Fairwinds Routefinder: make your flexibility an advantage

**Door-to-door US travel search that predicts first and checks last.** You give it your door (a street address), a destination and **the days that could work**. It finds every airport you can reach, every route and every date in your window, predicts and ranks those door-to-door scenarios from public data, and pays for a live price check on the top 5 only.

*CPSC 1710 (Intro to AI Applications), final project, Fall 2026 · Leopold Forest · solo project, built with Claude Code as technical co-founder*

| | |
|---|---|
| **Live demo** | [fairwinds-demo-f654ef.northcentralus.cloudapp.azure.com](https://fairwinds-demo-f654ef.northcentralus.cloudapp.azure.com): password-protected (course reviewers: the password is in the debrief) |
| **Full source code** | browsable on the demo site (**Source code** tab, same password), and as a zip in the course submission. The engine is not public; see [Code and reproducibility](#5-code-and-reproducibility) |
| **Slides** | [fama-french.github.io/fairwinds-presentation](https://fama-french.github.io/fairwinds-presentation/) |
| **Talk (video)** | [loom.com/share/f0e4916010174f6f8ec72d7cdd3f4b51](https://www.loom.com/share/f0e4916010174f6f8ec72d7cdd3f4b51) |

![The live demo, from a street address at Yale to Chicago, any day from 11 to 20 Jan 2027: 31 routings × 10 days = 265 scenarios ranked in 1.6 s, a predicted-price calendar, and the top 5 checked live (2 searches, one per date). The three scenarios whose routing was found live are all inside the predicted range, and the fastest real trip is one of our 5. The #1 (HVN, 12 minutes from the door) is flagged: that route flies 2.6 times a week, so it is only ~37% likely to fly on a Tuesday, and indeed it didn't.](figures/screens/demo-new-haven-chicago.png)

---

## 1. Introduction

### The problem

Flight search asks for one date, one departure airport and one arrival airport. That's not how people travel. A real request sounds like: *"next month, four days around a weekend, from my apartment in New Haven to my friends in Chicago; a bus or train to the airport is fine if it's under four hours."*

From New Haven, **19 airports within four hours have a flight to Chicago**. Today you check them one by one, date by date, and add the drive or train ride yourself.

### Why it is hard: the cost of checking everything

Four weekends and three ways to wrap four days around each gives 12 date windows. Times 73 ways to fly from those 19 airports, that's **876 scenarios**. A live price comes from a data provider, one search per airport pair, per date, per direction: **864 searches** for one person's question. At about $0.01 a search ([SerpApi](https://serpapi.com/pricing), $150 for 15,000), that's $8.64 per user search, or over $3 million a year at 1,000 searches a day.

### The idea: predict first, check last

Predict which trips are best from free public data, then pay to check **only the top 5**. Checking the top 5 of a round trip costs 10 searches instead of 864, **86× cheaper**. The demo built for this report needs even fewer: one multi-airport search per date checks every top-5 scenario on that date.

![Live searches needed for one flexible trip.](figures/searches.png)

### Why this project

I visited Alibaba (Hangzhou) and Trip.com, the team behind TripGenie and TrainPal, to see how the leaders plan trips across trains and flights. I came back with one question: **with today's AI, how far can one person get building this?** This project is the prediction engine at the core: the part that has to be right before any live price is bought.

---

## 2. How it works (methods)

```
 your door ──▶ 1. what's possible ──▶ 2. every scenario ──▶ 3. predict & rank ──▶ 4. live-check the top 5
 + days that   airports in reach,      routing × each day    price per date (typical   one search per date,
   could work  routes by month,        it usually flies;     fare × date effects);     matched back to each
               ground legs             door-to-door time     value = price + time      scenario
                                       incl. connection risk + risk it doesn't fly
```

### 2.1 Data: free and public only

| What | Source |
|---|---|
| Which routes fly, by month (4 years) | BTS T-100 segment data (every US flight by carrier, monthly) |
| Typical flight times, delays, cancellations | BTS On-Time Performance |
| Live schedules this week (for time confidence) | a free live airline schedule feed, collected daily |
| Route launches and cuts | a weekly watcher: airline and airport news → AI extraction → code validation → human approval; Wikipedia airport pages; DOT Essential Air Service contracts |
| Typical fares | US DOT Consumer Airfare Report (quarterly) |
| Door to airport by car | OpenStreetMap roads (GraphHopper): **528,327 ZIP-to-airport drive times**, all 50 states + DC |
| Door to airport by train or bus | 779 public GTFS timetables (Amtrak, commuter rail, city transit): 165 of 688 US airports reachable by public transport |
| Places and addresses | US Census Gazetteer (85,143 places and ZIP areas); Census geocoder for street addresses |

Everything lands in one 228 MB DuckDB database, rebuilt from scratch by one command (`routefinder data refresh`).

### 2.2 Ranking: plain code, on purpose

The ranking is a fixed, repeatable rule, not a model and not an LLM:

> non-stop before one-stop → flies in your month → non-stops by shortest ground time, then most flights per week → one-stops by shortest *expected* trip time, including the chance of missing the connection (from the first flight's delay history).

Why not let an LLM plan? On the TravelPlanner benchmark (Xie et al., 2024), GPT-4 produced a fully valid travel plan **0.6%** of the time. Travel has hard constraints (the flight must exist, the layover must be legal), and a planner that violates them 99% of the time can't be the core. So the AI in this project lives where it's good: extracting route announcements from news text, and learning price movements.

### 2.3 The price layer

- **In the engine:** a *likely* one-way fare and a range from the DOT Consumer Airfare Report, calibrated so the range holds about 8 in 10 real prices. That is a typical price for a route and a quarter. It can't tell one day from another.
- **Date effects (the demo):** to rank *dates*, a plain log-linear model learned from 1.5 million public "lowest price of the day" observations, fitted *within* each route and search day so a route's own price level cancels out. It learns three multipliers: day of the week (Tuesday −14%, Wednesday −12%, Friday +11%, Sunday +16%), days before departure (last week +64%, 2 months ahead −6%) and distance to a major holiday (about +20%). Predicted price = typical fare × these factors. [`demo-web/date_factors.py`](demo-web/date_factors.py) fits and backtests it; the factors are in [`date_factors.json`](demo-web/date_factors.json).
- **In research (branch `exp/price-engine`):** a ReLU neural network (4 layers of 512) that reads the last price seen, days before departure, holidays, competition, the government's average fare and prices on nearby dates. Like a language model's distribution over the next word, it outputs **a probability for every price move**. We quote the price whose ±10% window holds the most probability, and that probability is the confidence. A price is promised only when the network is confident enough that **every** unseen test month holds ≥ 90%. Later versions use attention over a grid of 11 nearby flight dates, and average 3–4 networks.
- Training data: 3.96 million public fares (2022–2026), later 5.28 million. Always trained on the past and tested on months it never saw.

### 2.4 Flexible dates and the live check (this demo)

1. **Scenarios.** Every routing the engine finds, on every day of the user's window (up to 21 days) that it usually flies. Flying days come from typical schedules; when they're unknown, the chance it flies that day is the weekly frequency ÷ 7, and lower for uncertain or seasonal routes.
2. **Ranking (plain code).** *Best value* = predicted price + $30 per hour door to door + $150 × the chance the flight doesn't fly that day. *Cheapest* and *fastest* are also offered. The top 5 keep at most 2 dates per routing and one routing per airport pair and day, so they stay diverse.
3. **Live check.** For each date in the top 5, **one** Google Flights search (via SerpApi) covers all origin airports × destination airports used on that date: one way, economy, up to one stop. Only airport codes and dates are sent, never the user's address.
4. Each real itinerary is matched back to its scenario by routing (origin, connection, destination) and date. A price is compared with the prediction **only when the routing is the same**. Otherwise the card says so.
5. The page also reports the cheapest and fastest real trips across everything found, and whether they are among our 5: the honest test of the ranking.

Guardrails: password gate; responses cached (the same airports and date cost nothing); hard caps of 30 live searches a day and 90 in total, after which the demo shows predictions only.

---

## 3. Results

All numbers are **out of sample**: models are trained only on data before a cutoff and scored on later months or on things they never saw (real November 2026 schedules, real Google Flights results on new dates).

![Scoreboard of out-of-sample checks against targets.](figures/scoreboard.png)

**What works:**

- **Which flights exist.** Predicted four months ahead, 96.6% of November 2026's real routes (about 4,300 routes, 101 airports) were in our list, and 95.7% of the routes we predicted really flew.
- **Whether the best trip is in our top 5.** Against real Google Flights results on 36 test trips, on dates never used for tuning, the fastest real door-to-door trip was in our top 5 **97.2%** of the time. 100% of the real non-stops were listed.
- **Price ranges.** The cheapest real price fell inside our predicted range 81.5% of the time (target 80%).
- **Speed and cost.** Median search 0.7 s, slowest 1.4 s, across 40 test trips. Cost per prediction: **$0**.

**What doesn't (yet):**

- **One exact day's price.** A *typical* fare lands within 20% of one day's real price only 48.5% of the time.
- **Exact departure times** three months ahead: 69.2% within 30 minutes (target 80%), because airlines retime flights. The fix was to say how sure we are: times shown as "sure" hit 88.2%.

### The plot twist: the model wasn't the bottleneck

I expected the neural network to win. With week-old prices it scored 53.4% within ±10%. Simply **reusing the last price seen scored 53.3%**. Gradient boosting got 53.7%. Every model tied the naive baseline. What moved the needle was **how fresh the last price was**:

![Accuracy within ±10% by the age of the last price seen.](figures/price-freshness.png)

So the network's job changed from *guessing the price* to **knowing when it can promise a price**. With one-day-old prices and the promise rule tuned so every unseen month holds ≥ 90%:

| Share of searches we can promise within ±10% | Trips < 1 month | 1–3 months | 3–6 months (±15%) | Worst test month |
|---|---|---|---|---|
| Convolution network | 48.3% | 49.2% | – | 90.5% |
| Attention over the price grid, 2 networks | 53.7% | 53.8% | 96.4% | 90.6% |
| **Wider date grid, 4 networks averaged** | **56.7%** | **57.5%** | **96.9%** | **90.9%** |

*Test: July–September 2026, 5.28 M public Google Flights prices. Ceiling with perfect selection: 81–84% at under 3 months.*

### Ranking dates: does the date model pick cheap days?

Fitted on searches made before June 2026 and tested on searches made from July 2026 (4,569 two-week windows, departures 14–120 days ahead): the date we predict cheapest costs within 10% of the real cheapest date **66.3%** of the time, against **42.2%** for a date picked at random.

### The live demo, flexible dates (11 Dec 2026, window 11–20 Jan 2027, best value)

| Trip | Scenarios ranked | Live searches | Ranking check | Prices |
|---|---|---|---|---|
| 165 Whitney Ave, New Haven → Chicago | 31 routings × 10 days = 265, in 1.6 s | 2 (60 itineraries) | fastest real trip (LGA→MDW, Tue 19 Jan) is one of our 5; the cheapest real trip ($98, a 9 h one-stop) uses the same airports as one of them | 3 of 3 same-routing matches inside the predicted range; #1 and #2 (HVN, ~37% likely to fly on a Tuesday) didn't fly those days |
| Princeton, NJ → South Florida | 54 × 10 = 429, in 1.6 s | 5 (26 itineraries) | all 5 flew on their predicted days; the real cheapest **and** fastest trip (TTN→FLL, Sun 17 Jan, $44) is one of our 5 | inside the range for 1 of 5: Allegiant's fares ran from $44 to $175 on the same route |

![Princeton → South Florida, any day 11–20 Jan: the predicted-price calendar on top, then the top 5. Every scenario flew on its predicted day, and the real cheapest and fastest trip ($44, Sunday 17 Jan) is #4. The prices show the limit: an ultra-low-cost carrier's fare moved from $44 to $175 between days, far outside any typical-fare range.](figures/screens/demo-princeton-miami.png)

These runs are illustrations, not a benchmark. The scored benchmarks are the 36-trip check and the date backtest above.

---

## 4. Discussion

**What I'd defend.**

- The ranking finds the right trips: 97% of the time the fastest real trip is in the top 5, measured on dates the system never saw. That's exactly the property "predict first, check last" needs: the live check only has to confirm the price of a short list that already contains the answer.
- The demo shows it end to end on the real problem, a flexible door and flexible dates: hundreds of scenarios predicted in under 2 seconds, 2–5 paid searches, and in both runs the real fastest trip (and, from Princeton, the real cheapest) was among the five.

**What I'd caveat.**

- **Predicted prices are typical prices adjusted by date, not today's price.** Date effects pick better days than chance (66% vs 42%), but a single fare can still be far off: from Princeton, the same Allegiant route cost $44 one day and $175 another. That's exactly the freshness finding: without a recent price, nobody (no model I tried) predicts one day's fare well. Hence the live check.
- **Rare routes are a trap for cheap-date ranking.** A route that flies twice a week looks cheap on every day of the window. The demo now prices in the chance that it doesn't fly that day, but flying days for small airlines are often unknown in public data.
- **Small real-results samples.** The Google Flights checks cover 36–39 trips (the free plan allows 250 searches a month). The route and schedule checks are large (thousands of routes); the price-promise tests cover one 2026 dataset of 50 routes and three test months.
- **Route data runs through July 2026.** Seasons and schedules after that are predictions, and the watcher catches announced changes.
- **Scope:** one way, economy, up to one stop, US only, windows of up to 21 days. A multi-airport search returns a capped list, so a route can be missing from it even when it flies (the demo says so).

**Broader implications.** The expensive part of travel search is the live price, not the search logic. A system that knows *where* to look, and *how sure* it is, can offer flexible search at about 1% of the brute-force cost. The live checks it buys become, over time, the fresh-price dataset that makes the predictions better: the flywheel and the moat.

**Next.** Store every live check and feed it back into the price model (fresh prices are the ceiling); round trips and trip lengths (the full 876-scenario case); swap the date multipliers for the neural price model where a recent price exists; a "how sure" label on every shown price; Stage 3, booking links.

---

## 5. Code and reproducibility

**Why the engine isn't in this public repo.** Fairwinds is meant to become a company, so the engine's source and its built data stay private. Course reviewers can read **all of it** two ways, without a GitHub account:

1. **Source code tab on the live demo** (same password): every file, read-only, with syntax highlighting. It covers the engine, tests, collectors, the price-model experiments, this demo, the feature specs, the decision log, and `HISTORY.md` (all 93 commits on every branch).
2. **`fairwinds-routefinder-source.zip`** in the course submission: the same files.

![The read-only code browser on the demo site.](figures/screens/code-browser.png)

**What is in this public repo:**

| Path | What |
|---|---|
| `README.md` | this report (also rendered as a web page: `index.html`, served by GitHub Pages) |
| `demo-web/` | the demo's web layer: `app.py` (FastAPI: login, flexible-date scenarios and ranking, live-check endpoints, code browser), `date_factors.py` / `.json` (date effects: fit and backtest), `live.py` (the per-date live check and matching), `static/` (pages) |
| `figures/` | the charts (`make_figures.py` regenerates them from the measured numbers) and screenshots |

**Running the engine and the demo** (from the full source; Python 3.12+ and [uv](https://docs.astral.sh/uv/)):

```bash
uv sync                                    # install the engine
uv run routefinder data refresh            # download the public data into data/raw/ and build data/build/atlas.duckdb
uv run routefinder find --from "New Haven, CT" --to "Chicago" --months jan
uv run pytest                              # 120 unit tests

# the demo site
echo "DEMO_PASSWORD=choose-one" >> .env     # and SERPAPI_API_KEY=... for live checks (optional; without it, predictions only)
uv run --group demo uvicorn demo.app:app --port 8000
```

`uv run python -I demo/package.py OUT_DIR` builds the deployable folder and the source export. The live site runs on an Azure VM (Ubuntu 24.04, Caddy for HTTPS, a systemd service): about 1–2 s to rank a 10-day window, 10–90 s for the live checks.

**Regenerate the charts:** `pip install matplotlib && python figures/make_figures.py`.

---

## 6. How it was built

- **Roles.** I acted as CEO: vision, specs, **21 logged decisions** (what data we may use, targets, what to cut), data sign-ups, and checking results against reality. Claude Code acted as technical co-founder: it wrote and tested the code and ran the experiments.
- **Process.** Spec first (3 numbered feature specs); every metric measured out of sample; experiments on their own branches and worktrees, pruned when they didn't pay off. Results go on a dashboard as real numbers only, never estimates.
- **Size.** 93 commits since 10 Nov 2026 · 129 Python files · about 17,000 lines of Python · 120 tests.
- **Course connections.** The ReLU network and softmax-style output distribution (lectures on neural networks); LLM API use for extracting route announcements (OpenRouter lab); and evaluation discipline: train/test splits by time, baselines before models.

## Data and ethics

Predictions use free public data only. Live prices in the demo come from Google Flights via SerpApi. They are shown only to password-holding course reviewers, with a hard search cap, and only airport codes and dates are sent. Some licensed data used in research is private and is neither in this repo nor on the demo server.

*Built December 2026. Charts and screenshots: real runs; nothing simulated.*
