# Demo Script — AgroTech, for supervisor review

**Total: 15 minutes.** Rehearse it twice before the meeting; the timing matters more than the words.

---

## Before the meeting (10 minutes prior)

| # | Do this | Why |
|---|---|---|
| 1 | Start the server: `python -m streamlit run app.py` | First page load takes ~10 s |
| 2 | Open http://localhost:8501 and let it render fully | Warms the cache |
| 3 | Click each tab once in **both** engines | Greenhouse tab takes ~13 s cold; you don't want that on screen |
| 4 | Press **F11** (fullscreen), zoom to ~110% | Readability on a projector |
| 5 | Open a terminal in the project folder | For the test-suite demo |
| 6 | Close Slack, email, notifications | Streamlit re-runs on interaction |
| 7 | Have `docs/AgroTech_Synopsis.docx` open in a second window | Fallback if the server dies |

---

## The demo, in order

### 0:00 – 1:00 · Frame it in one sentence

> "Two engines on one platform. The first takes ten field measurements and predicts risk, crop
> and yield. The second takes real electricity prices and decides when a greenhouse should heat
> and light — to maximise margin, not yield."

Say this **before** touching the screen. It stops the supervisor forming the wrong mental model.

---

### 1:00 – 5:00 · Engine 1: the field diagnosis

**Sidebar is on Field Agronomy by default.**

1. **Point at the four metric cards.** Read them aloud: risk level, stress index, recommended
   crop, expected yield. *"Ten inputs, three outputs, updating as I move anything."*

2. **Drag soil moisture from ~52 down to ~15.** The risk flips and the recommendation changes.
   This is the visual proof it's live, not a screenshot.

3. **Scroll to the action plan.** *"It doesn't just classify — it tells you what to fix, ranked
   by severity."*

4. **Open ⌄ "Why this diagnosis?"** *"These are standardised deviations from the training
   population. That's the model's evidence, not a hand-wave."*

5. **Go to Model Insights tab.** Show the **confusion matrix** and **ROC curve**.
   Then say the sentence that matters:

   > "Accuracy is 0.730. That sounds low until you see the label ceiling is 0.879 — the labels
   > deliberately contain 12% deviation, so 0.879 is the maximum achievable. We're at 0.730
   > against that ceiling, with ROC-AUC 0.888."

   **Do not skip this.** If you don't say it, he will ask, and it'll look like you were hiding it.

---

### 5:00 – 11:00 · Engine 2: the money shot

**Sidebar → Greenhouse Control.** (Wait for the spinner; it's the 13-second load.)

1. **Set Planning day to `2025-03-19`.** It's the default — confirm the date field shows it.

2. **Point at the two margin cards.** Baseline is **negative** (−0.048), optimised is
   **positive** (+0.105). *"Same greenhouse, same day, same crop. The only difference is that the
   optimiser knows what electricity costs at each hour."*

3. **Scroll to the dispatch chart.** *"Grey is the conventional schedule — it runs the lights when
   the clock says so. Amber is optimised. It moved the load into the cheap hours."*

4. **Point at the market chart above it.** *"This is the real price series. That spike is why."*

5. **Show the 6-hour decision table.** *"This is the deliverable an operator actually uses — what
   to set, in which block."*

6. **Change the day to `2024-12-12`.** Margin is negative **and stays negative** even optimised.
   > "At €873/MWh winter tomato production genuinely isn't economic. The correct answer is don't
   > grow this month, and it finds that. A model that always said 'grow more' would be useless."

   This is the most persuasive 30 seconds in the whole demo — it shows the system can say no.

7. **Arbitrage Explorer tab → Run sweep** (keep the sample small, ~10 days, so it finishes fast).
   *"Gains cluster where price volatility is high. Flat days give +18%, the volatile ones give
   +190% to +320%. The value is in the spread."*

---

### 11:00 – 14:00 · The engineering — where you win

1. **Data & Provenance tab.** Point at the Origin column.
   > "Four feeds are measured, live, licence-tracked. The interior climate is modelled — and it's
   > labelled that way here rather than presented as instrumentation. That distinction was a
   > design requirement, not an afterthought."

2. **Model Validation tab.** Show the calibration table.
   > "All six crops land inside their published commercial yield ranges. That's the model's only
   > free parameter, fitted to meet the benchmark."

3. **Switch to the terminal and run `python -m pytest -q`.** Let it run.
   > "121 tests. 88 for the field engine, 33 for the greenhouse engine."

4. **While it runs, say:**
   > "Three of those tests exist because I found three real bugs in my own greenhouse model during
   > review — the boiler was acting as a heat sink, there was no condensation limit so VPD pinned
   > at zero, and the VPD penalty was cutting assimilation to exactly zero outside the band. That
   > last one blocked half the summer light. Each now has a named regression test."

   **This is the strongest thing you can say.** Finding and fixing your own model's physics bugs,
   with tests, reads as senior engineering.

---

### 14:00 – 15:00 · Close on the comparison

Open `docs/comparison_charts.html` (or show Figure 10.1 from the report).

> "The published crop-recommendation benchmark gets 99.5%; we get 73%. I ran the experiment: same
> model, same features, only the labels changed — and accuracy moved 12 points. So the 99% is
> measuring the dataset, not the model. Against established systems, GreenLight and DSSAT are
> better physical models than mine and they're validated against real field data. Mine isn't. What
> mine does that none of them do is couple a crop model to real market prices."

End there. Don't add a summary — land the honest positioning and stop.

---

## The four questions he will ask, and your answers

**"Why is your accuracy only 73%?"**
> "The label ceiling is 87.9% — my labels intentionally include 12% deviation from the agronomic
> optimum, so 100% is unreachable by construction. I'm at 0.730 against that ceiling with ROC-AUC
> 0.888. And I proved the point: retraining on noise-free labels gives 86.2% with the same model."

**"Is the greenhouse model validated?"**
> "No. That's the single biggest gap and I'd list it as the top item of future work. GreenLight is
> validated against measured heat requirements; mine isn't validated against anything. One season
> of grower data would fix it."

**"Is the data real?"**
> "The four greenhouse feeds are real — live downloads from Open-Meteo, Energy-Charts and Yahoo
> Finance, with licences tracked. The six field datasets are synthetic, generated from documented
> agronomic ranges. Both are labelled in the provenance table."

**"Why not just use the rule engine, or GreenLight?"**
> "The rule engine gives a deterministic label and no uncertainty. GreenLight optimises climate,
> not money. The gap I filled is the economic layer — real prices driving the control decision."

---

## If something breaks

| Failure | Do this |
|---|---|
| Server won't start | Show `docs/AgroTech_Synopsis.docx` — it has all eight figures and every table |
| Page hangs | Terminal: `python -c "from model import load_bundle, predict; b=load_bundle(); print(predict(b, {'nitrogen':38,'phosphorus':18,'potassium':30,'soil_ph':5.2,'soil_moisture':19,'air_temperature':37,'humidity':33,'rainfall':42,'ndvi':0.31,'water_table_depth':11.0}))"` |
| Sweep takes too long | Reducing "Days to sample" to 10 makes it finish in seconds |
| Wi-Fi down | Everything except the first download is offline; cached CSVs are already on disk |

---

## One thing not to do

Don't demo the **Simulation Studio** response-surface sweep unless you have spare time. It's the
prettiest visual in Engine 1, but it takes a second to compute and it adds nothing the supervisor
hasn't already understood by that point. Spend that time on the December curtailment instead.
