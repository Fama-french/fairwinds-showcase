# Fairwinds Routefinder: make your flexibility an advantage

**Door-to-door US travel search that predicts first and checks last.** You describe the trip **in your own words**: your door (or a different door on different days), where you're going, the days that could work. An AI reads it back and asks only what's missing. Then plain code finds every airport you can reach, every route and every day, predicts and ranks those door-to-door scenarios from public data, and pays for a live price check on the top 5 only.

*CPSC 1710 (Intro to AI Applications), final project, Fall 2026 · Leopold Forest · solo project, built with Claude Code as technical co-founder*

| | |
|---|---|
| **Live demo** | [fairwinds-demo-f654ef.northcentralus.cloudapp.azure.com](https://fairwinds-demo-f654ef.northcentralus.cloudapp.azure.com): password-protected (course reviewers: the password is in the debrief) |
| **Source code** | on the demo site (**Source code** tab, same password) and as a zip in the course submission: the demo, tests, specs and the engine's ranking are readable; the rest of the engine is locked. See [Code and reproducibility](#5-code-and-reproducibility) |
| **Slides** | [fama-french.github.io/fairwinds-presentation](https://fama-french.github.io/fairwinds-presentation/) |
| **Talk (video)** | [loom.com/share/f0e4916010174f6f8ec72d7cdd3f4b51](https://www.loom.com/share/f0e4916010174f6f8ec72d7cdd3f4b51) |
| **Build stats (AI tokens and cost)** | [fama-french.github.io/build-dashboard](https://fama-french.github.io/build-dashboard/): tokens, cost and activity of the AI sessions that built the project |
| **Timesheet** | [Google Sheet](https://docs.google.com/spreadsheets/d/1KXVSdsiOodOczlOQIYg2m3isP2Id8oVZCyMCOWeZED8/edit?gid=0#gid=0): every working session, with time and whether AI was used |

![The live demo, 11 Dec 2026. The trip, typed in plain words: "I'm at 165 Whitney Ave in New Haven. I need to be in Miami one of the two weekends after January 10. On Thursday January 21 I'm at my sister's in Princeton, NJ, so I could also leave from there that day. Cheapest is best." Two doors, five possible days, 16 airports in reach, 58 routes: 138 door-to-door scenarios ranked in 2.8 s. The map keeps the top 5 (yellow), then checks only those: 3 live searches instead of 138, and all 5 were found with real prices.](figures/screens/demo-map-top5.png)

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
 your words ──▶ 1. the plan ──────▶ 2. what's possible ──▶ 3. every scenario ──▶ 4. rank ──────▶ 5. live-check the top 5
 (doors, days,  AI fills a form;    airports in reach,     door × routing ×      predicted       one search per date,
  places)       code checks it;     routes by month,       each day it flies;    price + time    matched back; only
                you confirm         ground legs            door-to-door time     + risk          live prices shown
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

Why not let an LLM plan? On the TravelPlanner benchmark (Xie et al., 2024), GPT-4 produced a fully valid travel plan **0.6%** of the time. Travel has hard constraints (the flight must exist, the layover must be legal), and a planner that violates them 99% of the time can't be the core. So the AI in this project lives where it's good: **reading a traveler's free text into a fixed form** (the demo), extracting route announcements from news text, and learning price movements. It never ranks or prices a trip.

### 2.3 The price layer

- **In the engine:** a *likely* one-way fare and a range from the DOT Consumer Airfare Report, calibrated so the range holds about 8 in 10 real prices. That is a typical price for a route and a quarter. It can't tell one day from another.
- **Date effects (the demo):** to rank *dates*, a plain log-linear model learned from 1.5 million public "lowest price of the day" observations, fitted *within* each route and search day so a route's own price level cancels out. It learns three multipliers: day of the week (Tuesday −14%, Wednesday −12%, Friday +11%, Sunday +16%), days before departure (last week +64%, 2 months ahead −6%) and distance to a major holiday (about +20%). Predicted price = typical fare × these factors, used to **order** scenarios. [`demo-web/date_factors.py`](demo-web/date_factors.py) fits and backtests it; the factors are in [`date_factors.json`](demo-web/date_factors.json).
- **In research (branch `exp/price-engine`):** a ReLU neural network (4 layers of 512) that reads the last price seen, days before departure, holidays, competition, the government's average fare and prices on nearby dates. Like a language model's distribution over the next word, it outputs **a probability for every price move**. We quote the price whose ±10% window holds the most probability, and that probability is the confidence. A price is promised only when the network is confident enough that **every** unseen test month holds ≥ 90%. Later versions use attention over a grid of 11 nearby flight dates, and average 3–4 networks.
- Training data: 3.96 million public fares (2022–2026), later 5.28 million. Always trained on the past and tested on months it never saw.

### 2.4 The demo: your words → a plan → every scenario → 5 live checks

1. **Your words.** The traveler writes the trip however it comes out: different doors on different days, a few weekends, several cities. An LLM (Gemini 3.5 Flash via OpenRouter, from providers that don't keep data) fills **a fixed form**: for each door, the days it could leave from there; the destinations; a ground-time limit; cheapest, fastest or best value. It lists its assumptions ("weekend = Friday or Saturday departure") and asks only what's missing ("Where is home?"). [`demo-web/plan.py`](demo-web/plan.py)
2. **Code checks it, you confirm.** Every address is geocoded (Census) and every destination resolved to its airports by code; an unknown or ambiguous place becomes a question with choices. The traveler sees the plan and can drop any day with a click. From here on, everything is deterministic: the same plan always gives the same top 5.
3. **Scenarios.** For each door: every airport in reach × every routing × every listed day that routing usually flies (up to 21 door-days). Flying days come from typical schedules; when they're unknown, the chance it flies that day is the weekly frequency ÷ 7, lower for uncertain or seasonal routes.
4. **Ranking (plain code).** *Best value* = predicted price + $30 per hour door to door + $150 × the chance the flight doesn't fly that day; *cheapest* and *fastest* too. The top 5 keep at most 2 days per routing, one routing per airport pair and day, and are spread across the traveler's door-day options.
5. **Prices: only the ones we can stand behind.** The goal is a price within ±10%. From public data alone the demo can't promise that (see Results), so **predicted prices only decide the order and are never shown**. Every price on the page comes from the live check.
6. **Live check.** For each date in the top 5, **one** Google Flights search (via SerpApi) covers all origin × destination airports used that day: one way, economy, up to one stop. Only airport codes and dates are sent. Each real itinerary is matched back by routing and date; the page also shows the cheapest and fastest real trips found, and whether they are among our 5: the honest test of the ranking.
7. **The map.** A US map animates each stage: the doors, the airports in reach, every route, the top 5, and the live check running along them.

Guardrails: password gate; responses cached (the same airports and date cost nothing); hard caps on live searches (30 a day, 90 in total) and on trip readings.

![Step 1–2: the trip in plain words, and the AI's read-back: two doors, each with its own days, the destination's airports, and its assumptions, ready to confirm.](figures/screens/demo-trip-reader.png)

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

### The live demo (11 Dec 2026)

| Trip (as typed) | Scenarios ranked | Live searches | Ranking check |
|---|---|---|---|
| Two doors, two weekends: 165 Whitney Ave (New Haven) on Fri/Sat 15–16 or 22–23 Jan, or Princeton on Thu 21 Jan → Miami, cheapest | 2 doors, 5 days, 16 airports, 58 routes → 138, in 2.8 s | 3 (25 itineraries) | all 5 found live ($67–$138); the real fastest trip (TTN→FLL, Thu 21 Jan, $70) is our #2; the real cheapest ($57, via Charleston) uses the same airports |
| Boulder, CO → San Francisco, any weekday 8–12 Feb, fastest, ≤ 1 h 30 to the airport | 1 airport, 6 routes, 5 days → 23 | 3 (42 itineraries) | all 5 found live; the real cheapest ($79, DEN→SFO) **and** fastest (DEN→SJC) trips are both among our 5 |

![Step 3: the doors (yellow) and every airport within 2 h 30 by car, train or transit (blue). New Haven and Princeton reach 16 airports between them.](figures/screens/demo-map-airports.png)

![The top 5 for the two-doors trip, each with its live price (no predicted prices are shown). #1 and #2 leave from Princeton on Thursday; #3–#5 from the Yale address on a Saturday. The Tweed (HVN) flights are flagged: that route doesn't fly every day, so it's ~66% likely to fly on the chosen day.](figures/screens/demo-results.png)

Earlier the same day, with a fixed date window and predicted prices shown, a Princeton → South Florida run showed why prices stay hidden: the real cheapest and fastest trip ($44) was among our 5, but only 1 of 5 live prices fell inside the predicted range, because one Allegiant route cost $44 one day and $175 another.

These runs are illustrations, not a benchmark. The scored benchmarks are the 36-trip check and the date backtest above.

---

## 4. Discussion

**What I'd defend.**

- The ranking finds the right trips: 97% of the time the fastest real trip is in the top 5, measured on dates the system never saw. That's exactly the property "predict first, check last" needs: the live check only has to confirm the price of a short list that already contains the answer.
- The demo shows it end to end on the real problem, as a person would say it: several doors, several days, typed in plain words. Over a hundred scenarios ranked in about 3 seconds, 3 paid searches, every one of the 5 found live, and in both runs the real fastest trip was among the five (and from Boulder, the real cheapest too).
- The AI sits where it is reliable: turning messy words into a form that code checks and the traveler confirms. Ranking and prices stay deterministic.

**What I'd caveat.**

- **Predicted prices are typical prices adjusted by date, not today's price,** so the demo doesn't show them. Date effects pick better days than chance (66% vs 42%), but a single fare can still be far off: from Princeton, the same Allegiant route cost $44 one day and $175 another. That's exactly the freshness finding: without a recent price, nobody (no model I tried) predicts one day's fare within ±10%. Hence the live check, and only live prices on screen.
- **The trip reader can misread.** It lists its assumptions and the traveler confirms the plan, but an unusual phrasing ("the long weekend") can still resolve to the wrong days. Code rejects impossible dates and unknown places; it can't catch a plausible misreading.
- **Rare routes are a trap for cheap-date ranking.** A route that flies twice a week looks cheap on every day of the window. The demo now prices in the chance that it doesn't fly that day, but flying days for small airlines are often unknown in public data.
- **Small real-results samples.** The Google Flights checks cover 36–39 trips (the free plan allows 250 searches a month). The route and schedule checks are large (thousands of routes); the price-promise tests cover one 2026 dataset of 50 routes and three test months.
- **Route data runs through July 2026.** Seasons and schedules after that are predictions, and the watcher catches announced changes.
- **Scope:** one way, economy, up to one stop, US only, up to 4 doors and 21 door-days per search. A multi-airport search returns a capped list, so a route can be missing from it even when it flies (the demo says so).

**Broader implications.** The expensive part of travel search is the live price, not the search logic. A system that knows *where* to look, and *how sure* it is, can offer flexible search at about 1% of the brute-force cost. The live checks it buys become, over time, the fresh-price dataset that makes the predictions better: the flywheel and the moat.

**Next.** Store every live check and feed it back into the price model (fresh prices are the ceiling); round trips and trip lengths (the full 876-scenario case); swap the date multipliers for the neural price model where a recent price exists; a "how sure" label on every shown price; Stage 3, booking links.

---

## 5. Code and reproducibility

**Why the engine isn't in this public repo.** Fairwinds is meant to become a company, so the engine's source and its built data stay private. Course reviewers see the whole project two ways, without a GitHub account: the **Source code tab on the live demo** (same password, read-only) and **`fairwinds-routefinder-source.zip`** in the course submission (the same files).

- **Readable:** this demo (`demo/`), the 21 test files, the feature specs, the engine's data models and its ranking (`src/routefinder/search/`: candidate routes, connections, timed itineraries, the ranking rule).
- **Locked, shown only as folder totals** (202 files, about 19,000 lines): the price model, the data collectors and sources, the fares and schedule logic, and the business documents and decisions. That is the company's know-how; `LOCKED.md` lists each locked folder with its size.
- **History:** `HISTORY.md` lists all 100 commits on every branch with date, size and the areas touched.

![The code browser on the demo site: readable files, and locked folders shown as totals.](figures/screens/code-browser.png)

**What is in this public repo:**

| Path | What |
|---|---|
| `README.md` | this report (also rendered as a web page: `index.html`, served by GitHub Pages) |
| `demo-web/` | the demo's web layer: `app.py` (FastAPI: login, plan checking, scenarios and ranking, live-check endpoints, code browser), `plan.py` (the trip reader: free text → fixed form), `date_factors.py` / `.json` (date effects: fit and backtest), `live.py` (the per-date live check and matching), `static/` (pages; the map uses d3 and the public-domain us-atlas states) |
| `figures/` | the charts (`make_figures.py` regenerates them from the measured numbers) and screenshots |

**Running the engine and the demo** (from the full source; Python 3.12+ and [uv](https://docs.astral.sh/uv/)):

```bash
uv sync                                    # install the engine
uv run routefinder data refresh            # download the public data into data/raw/ and build data/build/atlas.duckdb
uv run routefinder find --from "New Haven, CT" --to "Chicago" --months jan
uv run pytest                              # 120 unit tests

# the demo site
echo "DEMO_PASSWORD=choose-one" >> .env     # plus OPENROUTER_API_KEY=... (trip reader) and SERPAPI_API_KEY=... (live checks)
uv run --group demo uvicorn demo.app:app --port 8000
```

`uv run python -I demo/package.py OUT_DIR` builds the deployable folder and the source export. The live site runs on an Azure VM (Ubuntu 24.04, Caddy for HTTPS, a systemd service): a few seconds to read a trip, about 1–3 s to rank, 10–90 s for the live checks.

**Regenerate the charts:** `pip install matplotlib && python figures/make_figures.py`.

---

## 6. How it was built

- **Roles.** I acted as CEO: vision, specs, **21 logged decisions** (what data we may use, targets, what to cut), data sign-ups, and checking results against reality. Claude Code acted as technical co-founder: it wrote and tested the code and ran the experiments.
- **Process.** Spec first (3 numbered feature specs); every metric measured out of sample; experiments on their own branches and worktrees, pruned when they didn't pay off. Results go on a dashboard as real numbers only, never estimates.
- **Size.** 93 commits since 10 Nov 2026 · 129 Python files · about 17,000 lines of Python · 120 tests.
- **Course connections.** The ReLU network and softmax-style output distribution (lectures on neural networks); LLM API use with structured outputs, for reading a traveler's words into a plan and extracting route announcements (OpenRouter lab); and evaluation discipline: train/test splits by time, baselines before models.

## Data and ethics

Predictions use free public data only. Live prices in the demo come from Google Flights via SerpApi. They are shown only to password-holding course reviewers, with a hard search cap, and only airport codes and dates are sent. The trip text (which may contain an address) goes to the LLM only to be read into the plan, through providers that don't keep data; the demo doesn't store it. Some licensed data used in research is private and is neither in this repo nor on the demo server.

*Built December 2026. Charts and screenshots: real runs; nothing simulated.*
