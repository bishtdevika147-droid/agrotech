# Comparative Study — Positioning the AgroTech Engines Against Established Systems

**What this document is:** a fair, evidence-based comparison of the two AgroTech engines against
the established crop-simulation, greenhouse-modelling and energy-control systems that dominate
this field.

**What it is not:** a "we beat them" table. Three of the systems below have decades of
field validation behind them and this work cannot compete with that. Saying otherwise is the
fastest way to lose a viva. What follows states plainly where this work is *not* competitive,
where it is *genuinely different*, and where it is *actually defensible*.

Every published figure is cited with its source and the conditions under which it was measured.

---

## 1. Method

Three independent studies, each with one defined criterion:

| Study | Criterion | Fairness control |
|---|---|---|
| **A** | Crop-classification accuracy | Same algorithm, same features, two label definitions — isolates dataset difficulty from model quality |
| **B** | Greenhouse modelling capability | Feature matrix, not a single score; systems are credited for what they validate against |
| **C** | Energy-cost savings | Reported savings normalised to absolute EUR/m², because percentage-of-a-negative-baseline is meaningless |

A rule applied throughout: **no comparison is drawn between numbers measured under different
conditions without saying so.**

---

## 2. The comparison set

| System | Domain | What it is | Validation basis | Access |
|---|---|---|---|---|
| **DSSAT** | Crop simulation | Process-based model, 30+ crops, 40+ years of development | Field experiments across many sites and cultivars | Free registration |
| **APSIM** | Crop simulation | Process-based, strong on rotations and soil N | Widely validated; a published meta-analysis covers 76 APSIM wheat studies | Open source |
| **FAO AquaCrop** | Water productivity | Biomass as a function of transpired water | Extensive FAO field trials | Free |
| **GreenLight** | Greenhouse climate + energy | Vanthoor (2011) greenhouse model, extended by Katzin (2021) for LED lighting | Validated against measured heat requirements under LED and HPS lamps | Open source (MATLAB / Python) |
| **GreenLightPlus** | Greenhouse + building energy | GreenLight coupled to EnergyPlus | Inherits GreenLight validation | Open source |
| **MPC literature** | Greenhouse climate control | Model Predictive Control and RL variants | Simulation benchmarks against rule-based control | Papers only |
| **Kaggle crop-recommendation notebooks** | Crop classification | N, P, K, temperature, humidity, pH, rainfall → 22 crops, 2,200 rows | Held-out accuracy, typically 99 %+ | Public |

**Excluded:** commercial climate computers (Priva, Hoogendoorn, Ridder). They are the real
competitive set in industry, but their algorithms and validation are not published, so no honest
quantitative comparison is possible. They are named here only so the omission is deliberate
rather than an oversight.

---

## 3. Study A — Crop recommendation: is the 99 % real?

### The comparison

| | Kaggle benchmark | AgroTech field engine |
|---|---|---|
| Samples | 2,200 | 4,200 |
| Features | 7 raw | 31 (10 raw + 21 engineered) |
| Classes | 22 crops | 10 crops |
| Reported accuracy | **~99.55 %** | **73.1 %** |
| Label origin | Synthetic, generated per crop | Rule engine + **12 % deliberate deviation** |
| Macro-F1 reported | Rarely | 0.692 |
| One-vs-rest AUC | Rarely | **0.958** |
| Label ceiling reported | Never | **0.879** |

On a naive reading, the Kaggle result wins by 26 points. That reading is wrong, and it is worth
being able to demonstrate why.

### The experiment

Same model (XGBoost, 420 rounds), same 31 features, same split, same seed. The **only** change
is the label definition:

| Label | Accuracy | Macro-F1 |
|---|---|---|
| (a) Shipped label — rule-engine top crop **with 12 % noise** | 0.7417 | 0.7017 |
| (b) Noise-free label — rule-engine top crop **exactly** | **0.8619** | **0.8354** |

**Accuracy uplift from removing label noise alone: +12.0 percentage points.** The model did not
improve; the *task* became easier. The two label sets agree on 88.5 % of rows.

### Why this matters

The Kaggle dataset draws each crop's features from a tight distribution around that crop's
optimum. The classes are therefore close to linearly separable, and a strong classifier reaches
99 %. The number measures **the separability of the dataset**, not the quality of the model.

The AgroTech label is the opposite: ten crops with genuinely overlapping agronomic ranges,
plus 12 % of labels deliberately assigned to the second- or third-best crop to represent grower
behaviour that departs from the strict optimum. That produces a **ceiling of 87.9 %** — the share
of held-out rows where the label agrees with the deterministic rule engine. The model reaches
73.1 % against that ceiling, with AUC 0.958.

### Verdict

- **On reported accuracy:** Kaggle wins, and the number is not comparable.
- **On measurement honesty:** this work wins decisively — it reports the ceiling, the macro-F1,
  the per-class table and the AUC, and it proves its own claim by experiment.
- **On crop coverage:** Kaggle wins (22 vs 10).
- **On reproducibility:** Kaggle is simpler to rerun; this repo is reproducible to a fixed seed
  across processes and asserts it in the test suite.

**Do not claim this model is "more accurate". Claim it is "more honestly measured", and show the
+12.0 pp experiment when challenged.**

---

## 4. Study B — Greenhouse climate and energy modelling

Feature comparison. A tick means the capability exists and is validated; "—" means absent.

| Capability | GreenLight | GreenLightPlus | MPC literature | AgroTech greenhouse |
|---|---|---|---|---|
| Dynamic greenhouse climate | ✔ | ✔ | ✔ | ✔ |
| Crop growth model | ✔ validated | ✔ | Partial | ✔ calibrated to published yields |
| Supplemental lighting (LED + HPS) | ✔ | ✔ | Partial | ✔ LED + HPS efficacy |
| Thermal screen | ✔ | ✔ | Partial | ✔ |
| CO₂ enrichment | ✔ | ✔ | ✔ | ✔ |
| Humidity / condensation | ✔ | ✔ | Partial | ✔ (condensation sink) |
| Dehumidification / fogging | ✔ | ✔ | ✔ | **—** |
| Cultivar-specific parameters | ✔ | ✔ | — | **—** (6 generic crop profiles) |
| **Validated against measured greenhouse data** | **✔** | **✔** | ✔ | **✘ not validated** |
| Sub-hourly resolution | ✔ (5 min) | ✔ | ✔ | ✘ (hourly) |
| Multi-zone | Partial | Partial | ✘ | ✔ (12 zones) |
| Economic objective with real prices | ✘ | ✘ | Partial | **✔ real day-ahead prices** |
| Real public data ingestion | ✘ | ✘ | ✘ | **✔ 4 feeds, licence-tracked** |
| Interactive dashboard / API | ✘ | ✘ | ✘ | **✔** |
| Open source | ✔ | ✔ | ✘ | ✔ |

### Verdict

GreenLight and GreenLightPlus are **better models than this one** on every axis that concerns
greenhouse physics. They are validated against measured heat requirements; this is not validated
against any real greenhouse. They model dehumidification, cultivar parameters and 5-minute
dynamics; this does not. An examiner who knows the field will spot this immediately, so the
correct move is to say it first.

What this work adds is orthogonal: **an economic objective driven by real market data**, a
multi-zone structure, and a deployable interface. GreenLight answers *"how much heat will this
house need?"*; this answers *"given today's prices, when should the heat and light run?"* Those
are different questions, and only the second one is an arbitrage problem.

**Honest positioning:** a simplified greenhouse model wrapped in a real economic decision layer —
not a competitor to GreenLight as a physical model.

---

## 5. Study C — Energy-cost savings

### Published figures

| Study | Claim | Conditions |
|---|---|---|
| MPC vs relay control ([MDPI *Energies* 14(11):3353](https://www.mdpi.com/1996-1073/14/11/3353)) | **~30 % electric power saved** | 20 h horizon; 15.3 × 9.9 m greenhouse, 4.5 m mean height; single zone |
| Data-driven robust MPC ([arXiv 1912.12666](https://arxiv.org/pdf/1912.12666)) | **12 % less total energy** than rule-based | Simulation case study, temperature tracking |
| AgroTech greenhouse (this work) | **+18 % to +318 % margin gain**; **−10 % to −82 % energy cost** | Real NL day-ahead prices, 6 zones, hourly, 24 h horizon |

### Why the headline percentages are not comparable

The large AgroTech numbers come from dividing by a near-zero baseline. On 2025-03-19:

- baseline margin **−0.048** EUR/m²/day
- optimised margin **+0.105** EUR/m²/day
- gain **+318 %** — but in absolute terms just **0.153 EUR/m²/day**

A percentage gain on a negative baseline is arithmetically dramatic and economically modest.
The comparable, honest figure is the **absolute** saving, and the **energy-cost reduction**:
−10 % to −82 % across the sampled days, which overlaps the literature's 12–30 % band when the
baseline is competent.

### Verdict

- The MPC literature measures **energy reduction against a fixed climate target**. This measures
  **margin change against a real price series**, including the negative-price hours that make
  arbitrage possible at all.
- The right comparison is the *energy-cost* reduction: **10–82 %, against 12–30 % in the
  literature**. Wider, but on real prices rather than a simulation, and the wide range is honest
  — it depends entirely on price volatility, which is exactly the finding.
- **The 12–30 % literature result is more credible** because those studies use validated plant
  models inside the control loop. This one uses a model that has never been validated against a
  real greenhouse.

**Report the absolute EUR figures, not the percentages.** Anyone who divides by a negative
baseline can produce a 300 % improvement.

---

## 6. Consolidated verdict

| Axis | This work | Best comparator | Who wins |
|---|---|---|---|
| Crop-model physical fidelity | Simplified LUE model | DSSAT / APSIM | **Comparators, decisively** |
| Greenhouse physical fidelity | Hourly, unvalidated | GreenLight | **GreenLight, decisively** |
| Crop-classification accuracy | 73.1 % (ceiling 87.9 %) | Kaggle ~99.55 % | **Kaggle, on the number** |
| Measurement honesty | Ceiling + macro-F1 + AUC + leakage tests | Almost none | **This work** |
| Energy-cost savings | 10–82 % on real prices | 12–30 % on simulation | **Comparable** |
| Real market-data integration | 4 live feeds, licence-tracked | None of the above | **This work, uniquely** |
| Multi-zone economic optimisation | 12 zones | None of the above | **This work, uniquely** |
| Deployable interface | Streamlit, 9 tabs, 2 engines | MATLAB / research scripts | **This work** |
| Validation against field measurements | **None** | All of the above | **Comparators, decisively** |

The last row is the one to volunteer before anyone asks.

---

## 7. What would make this genuinely competitive

In the order that would most improve it:

1. **Validate the greenhouse model against measured data.** A single season from one grower —
   indoor temperature, gas use, lighting hours — would convert every "modelled" claim into a
   measured one. This is the largest single gap.
2. **Add dehumidification (fogging / forced ventilation with heat recovery)** and cultivar-specific
   parameters. Both are present in GreenLight and absent here.
3. **Move to a multi-day horizon with a price and weather forecast.** Independent daily solves
   from a cold start structurally understate achievable savings.
4. **Reproduce an external benchmark.** Run the public Kaggle crop-recommendation dataset through
   this pipeline and report both numbers side by side. That converts Study A from an argument
   into a demonstration.
5. **Add sub-hourly dynamics and a surrogate model** for real-time control, once the physics is
   validated.

---

## 8. Sources

- [GreenLight — An open source model for greenhouses with supplemental lighting (Biosystems Engineering, 2020)](https://www.sciencedirect.com/science/article/pii/S1537511020300738)
- [GreenLight quick-start documentation (Vanthoor 2011; Katzin 2021)](https://greenlight.readthedocs.io/en/latest/user/quick_start.html)
- [GreenLightPlus (GreenLight + EnergyPlus), GitHub](https://github.com/greenpeer/GreenLightPlus)
- [A methodology for model-based greenhouse design, Part 1 (Biosystems Engineering, 2011)](https://www.sciencedirect.com/science/article/pii/S1537511011000948)
- [Model Predictive Control versus Traditional Relay Control in a High-Energy Greenhouse (Energies 14(11):3353)](https://www.mdpi.com/1996-1073/14/11/3353)
- [Efficient Greenhouse Temperature Control with Data-Driven Robust MPC (arXiv:1912.12666)](https://arxiv.org/pdf/1912.12666)
- [Reinforcement Learning versus Model Predictive Control on greenhouse climate control (arXiv:2303.06110)](https://arxiv.org/abs/2303.06110)
- [Crop Recommendation Dataset, Kaggle](https://www.kaggle.com/datasets/mayurborkar/crop-recommendation-dataset)
- [Crop Recommendation System — 99.55 % accuracy, GitHub](https://github.com/deva1633/Crop-Recommendation-System)
- [Crop Recommendation dataset, IEEE DataPort](https://ieee-dataport.org/documents/crop-recommendation-dataset)
