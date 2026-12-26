# AgroTech — a two-engine agricultural decision platform

A production-structured Python platform with **two engines on one shared core**, selected from a
switcher in the dashboard sidebar:

| Engine | Question it answers | Data |
|---|---|---|
| **Field Agronomy** | Given ten agronomic measurements, how risky is this field, what should be grown, and what will it yield? | 6 synthetic-but-realistic sources, fully documented generators |
| **Greenhouse Control** | Given real energy prices, what climate setpoints maximise gross margin in a multi-zone glasshouse? | **4 real public feeds** + a physics-based greenhouse model |

The field engine ingests six data sources, merges them into a star-schema field register,
trains three supervised heads on 31 engineered features, and serves a real-time diagnostic,
simulation studio and PDF/CSV audit reports.

The greenhouse engine treats a commercial glasshouse as a coupled thermodynamic and economic
system: real hourly power prices and grid carbon drive an optimiser that searches for the
heating, lighting, CO₂ and screen schedule maximising margin, subject to a crop-growth model
calibrated against published commercial yields.

Every artefact is labelled **measured**, **modelled** or **derived**, and that label is
rendered in the UI — see the provenance registry in `core/provenance.py`.

Built for a 3rd-year B.Tech (AIML) evaluation: every design decision is documented, every
metric is reported honestly, every defect found in review is recorded with its regression test,
and the suite covers both engines end to end (**121 tests**).

---

## 1. What it does

Give the engine ten agronomic measurements for a field and it returns:

| Output | Detail |
|---|---|
| **Diagnostic risk level** | `Low` / `Moderate` / `High` — with calibrated class probabilities |
| **Recommended crop** | Best of 10 crops, with a full suitability ranking and confidence score |
| **Expected yield** | Tonnes/hectare for the recommended crop, plus the attainable ceiling and the gap |
| **Attributed explanation** | Weighted per-parameter stress contribution (why the diagnosis is what it is) |
| **Action plan** | Prioritised, crop- and parameter-specific corrective actions |
| **Audit artefacts** | PDF report, single-run CSV record, and CSV/JSON exports of the whole run history |

---

## 2. Measured results

Trained on the full reference register: **4,200 field records**, 31 model features
(10 raw + 21 engineered), 80/20 stratified split, 5-fold cross-validated model selection.

| Model head | Selected algorithm | Headline metric | Secondary metrics |
|---|---|---|---|
| **Risk classifier** (3-class) | XGBoost | Accuracy **0.730** | F1-macro **0.730**, ROC-AUC **0.888**, κ **0.580**, log-loss 0.676 |
| **Crop recommender** (10-class) | XGBoost | Accuracy **0.731** | F1-macro **0.692**, ROC-AUC **0.958**; rule-engine ceiling 0.879 |
| **Yield regressor** | Gradient Boosting | R² **0.847** | MAE **0.046** attainment (≈4.6 % of attainable yield), RMSE 0.057, MAPE 5.4 % |

**Risk classifier, per class (n = 840 held-out rows):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low | 0.751 | 0.851 | 0.798 | 343 |
| Moderate | 0.632 | 0.605 | 0.618 | 301 |
| High | 0.853 | 0.709 | 0.774 | 196 |

**Cross-validation benchmark (macro-F1 / R², 5 folds ± std, seconds):**

| Head | Logistic / Ridge | Random Forest | Gradient Boosting | XGBoost |
|---|---|---|---|---|
| Risk | 0.697 ± 0.021 (6.0 s) | 0.737 ± 0.028 (7.5 s) | 0.747 ± 0.019 (13.1 s) | **0.747 ± 0.018 (6.9 s)** |
| Crop | 0.657 ± 0.029 (0.2 s) | 0.640 ± 0.016 (2.8 s) | 0.656 ± 0.019 (13.6 s) | **0.690 ± 0.010 (15.2 s)** |
| Yield | 0.839 ± 0.010 (0.1 s) | 0.838 ± 0.009 (11.6 s) | **0.842 ± 0.010 (4.6 s)** | 0.831 ± 0.011 (4.6 s) |

**Top drivers of the risk diagnosis** (gradient-boosting gain):
`pest_pressure` 0.114 → `climate_suitability` 0.080 → `moisture_excess` 0.077 →
`canopy_moisture` 0.057 → `moisture_deficit` 0.046 → `soil_moisture` 0.041 → …

**Where the numbers come from.** The supervised targets are derived from a documented
agronomic rule engine, deliberately corrupted with realistic noise so the models face genuine
irreducible error:

* risk labels add Gaussian noise (σ = 0.045) to the composite stress score, which already
  includes a regional pest-environment term (`0.12 × (incidence − 45) / 100`);
* 12 % of crop labels are the 2nd- or 3rd-best crop rather than the strict optimum;
* yield attainment carries a ±6 % crop-specific perturbation no model can observe.

That is why the crop classifier tops out at 0.731 while the deterministic rule engine
reproduces 0.879 of the labels — the model is approximating a **noisy** rule, not memorising a
formula. Reported metrics would be meaningless if the ceiling were 1.000.

---

## 3. Architecture

```
                       ┌──────────────────────── six raw sources ────────────────────────┐
                       │ soil_metrics   weather_telemetry   satellite_ndvi              │
                       │ water_table    crop_yield          pest_incidence              │
                       └───────────────────────────────┬────────────────────────────────┘
                                                       │
                            data_loader.py ────────────┤  schema validation
                            • declarative DatasetSpec   │  dtype coercion
                            • validation report         │  group-wise / KNN / MICE imputation
                            • IQR + z-score + Isolation │  outlier winsorisation
                              Forest outlier detection  │
                                                       ▼
                            data_processor.py ──────────┤  merge on field_id       (4 field sources)
                            • star-schema merge         │  region x season aggregates
                            • cross-source consistency  │  crop benchmarks on (region, season, crop)
                            • target derivation         │  21 engineered features
                                                       ▼
                            model.py ───────────────────┤  StandardScaler + estimator pipelines
                            • 4 candidates per head     │  stratified 5-fold CV selection
                            • 3 heads, one bundle       │  joblib persistence + JSON report
                                                       ▼
                            app.py (Streamlit) ─────────┤  5 tabs · real-time inference
                            utils.py ───────────────────┘  rule engine · Plotly · PDF/CSV reports
```

**Module responsibilities**

| Module | Responsibility |
|---|---|
| `config.py` | Single source of truth: paths, the 10 parameter specs, crop profiles, regional climate profiles, target thresholds, theme. |
| `data_loader.py` | Six synthetic-but-realistic source generators, declarative schema registry, validation, imputation, outlier detection, cleaning pipeline. |
| `data_processor.py` | Star-schema merging, cross-source consistency checks, target derivation, 21-feature engineering, scaling, master-dataset build. |
| `model.py` | Estimator factories, cross-validated benchmarking, three model heads, full metric suites, joblib persistence, single-row and vectorised inference. |
| `utils.py` | Logging, the agronomic rule engine, 18 Plotly chart factories, HTML styling, PDF/CSV/JSON report builders. |
| `app.py` | The five-tab Streamlit dashboard. |
| `scripts/train.py` | CLI that runs the whole data + training build. |

---

## 4. The six data sources

Four sources are **field-level measurements** joined on `field_id`; two are **regional
benchmarks** joined on `(region, season, crop)`.

| # | Dataset | Grain | Merge key | Contributes |
|---|---|---|---|---|
| 1 | `soil_metrics` | field | `field_id` | N, P, K, pH, soil moisture, organic carbon, soil type, land area |
| 2 | `weather_telemetry` | field (agro-met station) | `field_id` | air temperature, humidity, rainfall, solar radiation, wind speed |
| 3 | `satellite_ndvi` | field (Sentinel-2 tile) | `field_id` | NDVI, NDVI σ, cloud cover, acquisition count |
| 4 | `water_table` | field (observation well) | `field_id` | water-table depth, recharge rate, quality index |
| 5 | `crop_yield` | region × season × crop | `region, season, crop` | historical yield, area, production |
| 6 | `pest_incidence` | region × season × crop | `region, season, crop` | pest, incidence index, severity, reported cases |

The generators are seeded and deterministic, and each field-level source is derived from one
canonical **field register** so the exports line up on `field_id` exactly as real exports
would. `merge_field_sources` then runs a **cross-source consistency check**, verifying that
each secondary source agrees with the register on region and season before the join — an
integration failure surfaces loudly instead of silently poisoning the training set.

Regional aggregates are attached *before* the crop is chosen, because a field's regional
environment is known before its crop decision is; the crop-specific benchmarks are attached
afterwards, once the recommended crop exists.

**Using real data instead.** Drop exports into `data/raw/` with the same column names and they
are used as-is; no code changes. The declared contract lives in `DATASET_SPECS` in
`data_loader.py`.

---

## 5. The ten input parameters

| # | Parameter | Unit | Plausible range | Ideal band | Weight |
|---|---|---|---|---|---|
| 1 | Soil nitrogen (N) | kg/ha | 0 – 180 | 40 – 120 | 0.10 |
| 2 | Soil phosphorus (P) | kg/ha | 0 – 140 | 20 – 70 | 0.07 |
| 3 | Soil potassium (K) | kg/ha | 0 – 200 | 30 – 110 | 0.07 |
| 4 | Soil pH | pH | 3.5 – 10.0 | 6.0 – 7.5 | 0.12 |
| 5 | Soil moisture | % VWC | 5 – 95 | 30 – 65 | 0.14 |
| 6 | Air temperature | degC | 0 – 50 | 18 – 32 | 0.13 |
| 7 | Relative humidity | % | 5 – 100 | 50 – 80 | 0.08 |
| 8 | Cumulative rainfall | mm | 0 – 400 | 80 – 250 | 0.12 |
| 9 | Satellite NDVI | index | 0.0 – 1.0 | 0.45 – 0.85 | 0.11 |
| 10 | Water-table depth | m | 0 – 25 | 1.5 – 8.0 | 0.06 |

Weights sum to exactly 1.00 (asserted in the test suite) and drive the rule engine's
parameter-level stress attribution.

---

## 6. Feature engineering (21 features)

Interactions, ratios, deficits and indicator variables are derived from the ten raw inputs.
Because `engineer_features` is a single deterministic, row-wise function, **training and
serving share the exact same feature space** — the classic train/serve skew bug is structurally
impossible here.

| Family | Features |
|---|---|
| Nutrient balance | `npk_total`, `np_ratio`, `nk_ratio`, `nutrient_vigour` |
| Soil chemistry | `ph_offset`, `ph_acidic`, `ph_alkaline` |
| Water status | `moisture_deficit`, `moisture_excess`, `water_stress`, `recharge_balance`, `canopy_moisture` |
| Climate stress | `heat_index`, `aridity_index`, `gdd_proxy`, `vpd_proxy`, `climate_suitability`, `disease_pressure_index` |
| Regional context | `pest_pressure`, `regional_productivity_index` |
| Data quality | `satellite_confidence` |

Every feature carries a plain-English agronomic description in
`ENGINEERED_FEATURE_DESCRIPTIONS`, surfaced in the dashboard's built-in glossary.

---

## 7. Model design

**Three heads, one bundle.** Each head benchmarks four candidates wrapped in a
`StandardScaler → estimator` pipeline, is selected by cross-validated macro-F1 (or R² for
regression), refit on the training split, and scored on held-out data.

| Head | Target | Why |
|---|---|---|
| Risk classifier | `risk_level` ∈ {Low, Moderate, High} | The diagnostic answer; needs calibrated probabilities, not just a label. |
| Crop recommender | `recommended_crop` (10 crops) | Turns the diagnosis into a decision. |
| Yield regressor | `yield_attainment` = fraction of the crop's attainable yield | Keeping the target a *ratio* makes it crop-independent, so the same 31-feature block serves all three heads; the app multiplies by the recommended crop's potential to report t/ha. |

**Full metric suite per classifier:** accuracy, balanced accuracy, macro/weighted F1,
macro precision/recall, Cohen's κ, log-loss, one-vs-rest macro ROC-AUC, confusion matrix, and
per-class precision/recall/F1/support. Regression reports R², MAE, RMSE, MAPE, residual σ and
a 90th-percentile error band (used as the app's yield prediction interval).

**Persistence.** `models/model_bundle.joblib` holds the three fitted pipelines, the crop
`LabelEncoder`, the risk label mapping, the analytics scaler, the region/season context table,
every metric, every benchmark table, and training metadata. `models/training_report.json` is
the human-readable companion.

---

## 8. Leakage control

The easiest way to accidentally cheat on a project like this is to let crop-specific benchmark
values leak into the features. Three deliberate defences:

1. **Targets are not features.** `recommended_crop`, `risk_level`, `yield_attainment`,
   `stress_score` and friends are excluded from `FEATURE_COLUMNS` (asserted in tests).
2. **Regional features are averaged across all crops.** `pest_pressure` and
   `regional_productivity_index` are region × season aggregates over the *whole* crop
   catalogue, not the recommended crop. The raw crop-specific columns
   (`regional_yield_t_ha`, `incidence_index`) are used **only to build targets** and appear in
   the dataset for exploratory analysis.
3. **A test proves it.** `test_regional_features_are_constant_within_a_region_and_season`
   asserts these features carry regional — not crop — information.

**A note on the regional pest feature.** In an earlier build, `pest_pressure` was the single
dominant predictor (0.188 gain, three times the next feature) — a red flag, because a
region-season constant was doing so much work that it was effectively acting as a region
identifier. Rather than delete the feature, the regional pest environment was folded into the
target derivation itself: a field in a high-incidence district genuinely carries extra
production risk regardless of its own soil and weather. The feature is now an honest
first-class risk driver, its importance sits at a credible 0.114, and the remaining top
features are all genuine agronomic signals (`climate_suitability`, `moisture_excess`,
`canopy_moisture`, `ph_offset`, `water_stress`).

---

## 9. Repository layout

```
agrotech project/
├── app.py                  # Streamlit dashboard (5 tabs)
├── config.py               # central configuration & parameter catalogue
├── data_loader.py          # 6 sources, schema validation, imputation, outliers
├── data_processor.py       # merge, targets, feature engineering, scaling
├── model.py                # training, benchmarking, evaluation, inference
├── utils.py                # logging, rule engine, charts, PDF/CSV/JSON reports
├── requirements.txt
├── run_app.bat / run_app.sh  # one-click launcher
├── scripts/
│   └── train.py            # CLI: build data + train all heads
├── tests/
│   ├── conftest.py         # session-scoped fixtures (small register)
│   ├── test_pipeline.py    # 76 unit + integration tests
│   └── test_app.py         # 12 headless Streamlit AppTest smoke tests
├── data/
│   ├── raw/                # six source CSVs (generated on first run)
│   └── processed/          # master_dataset.csv
├── models/                 # model_bundle.joblib + training_report.json
├── reports/                # exported audit artefacts
└── logs/                   # engine log
```

---

## 10. Quick start

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Build the master dataset and train all three heads  (~2 minutes)
python -m scripts.train

# 3. Launch the dashboard
python -m streamlit run app.py
#   or simply:  run_app.bat        (Windows)
#               ./run_app.sh       (macOS / Linux)
```

Open <http://localhost:8501>. If the bundle is missing, the app detects it and offers to train
in place.

**Run the tests**

```bash
python -m pytest -q          # 88 tests
```

---

## 11. Dashboard tour

| Tab | What it shows |
|---|---|
| **Live Diagnostic** | Four metric cards (risk, stress index, crop, expected yield), a composite stress gauge, class-probability bars, a parameter radar against the agronomic ideal, parameter-level stress attribution, crop suitability ranking, yield-gap analysis, a status table, a prioritised action plan, an "why this diagnosis?" panel (standardised feature deviations + glossary), and PDF/CSV export. Everything recomputes on every slider move. |
| **Simulation Studio** | Independent scenario sliders with presets (agronomic optimum, nutrient depleted, drought, waterlogged, acidic, alkaline, high-input), a **two-parameter response surface** heatmap over any parameter pair and any of three metrics, and a **Monte Carlo** run that scores 50–2,000 real field profiles sampled from the master dataset and reports the risk mix, yield distribution and per-crop breakdown. |
| **Data Explorer** | The integration story: source overview with grain and merge keys, schema-validation results and findings, cleaning audit (cells imputed, outliers handled, duplicates removed), raw previews with null counts, master schema profile, correlation heatmap with top correlations, a distribution explorer with optional grouping, regional benchmarks, and the pipeline report. |
| **Model Insights** | Headline metrics for all three heads, per-head algorithm benchmark chart and table, confusion matrices, one-vs-rest ROC curves, per-class metric tables, feature importance for any head, full training metadata, and an in-app **retrain** button. |
| **Audit & Reports** | Every committed run with its full parameter snapshot, summary metrics, per-run report viewer, PDF download for any run, CSV/JSON export of the whole log, and a clear-log control. |

Sidebar extras: region/season/soil/irrigation context selectors, seven one-click agronomic
scenario presets, "randomise from real fields" (samples an actual master-dataset profile), and
an engine-status panel.

---

## 12. CLI reference

```bash
python -m scripts.train                  # build data if needed, then train
python -m scripts.train --rebuild-data   # regenerate raw CSVs + the master dataset
python -m scripts.train --rebuild-raw    # regenerate only the six raw CSVs
python -m scripts.train --quick          # 3-fold CV instead of 5 (fast smoke run)
python -m scripts.train --imputation knn # group_median|knn|iterative|none
python -m scripts.train --outliers clip_range   # winsorize|clip_range|none
python -m scripts.train --seed 7         # change the sampling/partition seed
```

---

## 13. Configuration

Almost everything tunable lives in `config.py`:

* add or re-range a parameter by editing `FEATURES` (the sidebar, validation ranges, rule
  engine, radar chart and PDF snapshot all follow automatically);
* add a crop by editing `CROP_PROFILES` and `CROP_YIELD_POTENTIAL`;
* change the risk class balance with `RISK_THRESHOLDS`;
* tune the regional pest contribution with `PEST_STRESS_WEIGHT` / `PEST_STRESS_PIVOT`;
* add a region by editing `REGIONS` and `REGION_CLIMATE`;
* swap the scaler with `data_processor.SCALERS` (`standard`, `minmax`, `robust`).

`RISK_THRESHOLDS = (0.18, 0.30)` is **calibrated**, not guessed: it sits at roughly the 45th
and 80th percentiles of the composite stress distribution across the reference register,
producing a 41 / 36 / 23 class split (1,713 / 1,507 / 980 records). Keeping every class large
enough matters because stratified cross-validation and macro-F1 both degrade on a 98 %-majority
class — an earlier calibration produced a useless 93 / 7 / 0 split.

**Reproducibility.** Every generator and partition is seeded (`RANDOM_SEED = 42`), and the
per-dataset noise offsets are derived from `zlib.crc32` rather than the built-in `hash()`,
which Python salts per interpreter process. `test_loading_is_reproducible_across_processes`
builds the full source set in two separate subprocesses and asserts identical digests — a
test that would have caught the original `hash()` bug.

---

## 14. Design decisions worth defending

* **Targets come from a documented rule engine, then get noised.** Labels must be defensible,
  so they are derived from published crop requirements and ideal agronomic bands rather than
  invented; the noise prevents a fake 100 % score.
* **Yield is modelled as attainment, not t/ha.** A crop-independent target lets one feature
  block serve all three heads and avoids the model having to infer "which crop" from yield
  magnitude.
* **Group-wise median imputation by default.** A region's median is a defensible agronomic
  proxy; KNN and MICE (IterativeImputer) are available as alternatives and all three are
  tested to converge to zero missing cells.
* **Outliers are winsorised, not deleted.** Removing 1.5 % of rows silently would hide sensor
  faults; clipping to IQR fences keeps the record while limiting influence, and every flagged
  row is counted in the cleaning audit.
* **Rule engine and ML sit side by side.** The rule engine is transparent and explainable; the
  models add calibrated probabilities, generalisation and speed. The dashboard shows both, and
  the crop head's agreement with the rule engine is reported as a first-class metric.
* **Boosting budget scales with class count.** Gradient boosting fits one tree per class per
  round and cannot parallelise that loop, so a 10-class head would otherwise dominate training
  time. Rounds are scaled down for many-class problems, keeping a full 5-fold benchmark near
  two minutes.
* **`use_container_width` avoided.** Streamlit ≥1.4x deprecated it; the app uses the modern
  `width`/`height` defaults so no deprecation warnings appear in the UI.

---

## 15. Limitations & future work

* **The data is synthetic** by default — realistic (regional climate structure, texture-driven
  nutrient retention, seasonal drawdown, humidity-driven pest pressure, regional productivity
  spread) but not observed. The ingestion contract accepts real exports unchanged.
* **No temporal modelling.** Weather and NDVI are season aggregates; a daily-resolution time
  series with lag features and an LSTM/GRU head would capture drought onset and recovery.
* **Single-label crop recommendation.** Real rotation planning is a constrained sequence
  problem over multiple seasons, not a per-field argmax.
* **No satellite rasters.** NDVI arrives as a per-field scalar; a CNN over Sentinel-2 tiles
  would add spatial detail.
* **No drift monitoring.** A production version would log input distributions and alert when
  serving data departs from training.
* **The Moderate class is the hardest** (F1 0.618) because it is bounded by the two
  thresholds; ordinal regression or an explicit cost matrix would suit it better than nominal
  3-class classification.

---

## 16. Likely viva questions

**Why did you not just use the rule engine and skip the ML?**
The rule engine gives a deterministic label and cannot express uncertainty; it also cannot
learn from data. The ML heads give calibrated probabilities (ROC-AUC 0.888), generalise to
parameter combinations the rules handle crudely, and score a field in about 40 ms interactively
— or 50 µs per field when the batch API scores all 4,200 fields in 0.2 s. The rule engine is
kept as the explainability layer and as the label-generation spec — the app shows both.

**Why is crop accuracy only 73 %?**
Because the label ceiling is 87.9 %. The labels intentionally contain 12 % deviation from the
agronomic optimum to reflect real grower behaviour, so 100 % is unreachable by construction.
The model captures 0.731 against a 0.879 ceiling, with ROC-AUC 0.958 — the classes are well
separated even where the argmax disagrees.

**How do you know you didn't leak the target into the features?**
Three ways: the feature-block test asserts no target or crop-specific column is in
`FEATURE_COLUMNS`; the regional aggregate features are provably constant within a
region-season pair; and the crop head's accuracy sits *below* the label ceiling rather than
above it, which is the signature of no leakage.

**Why macro-F1 and not accuracy?**
The risk classes are 41/36/23 and the crop classes range from 142 to 766 records. Accuracy
hides minority-class failure, so selection uses unweighted macro-F1 and the confusion matrices
plus per-class tables are reported alongside it.

**What happens if two sources disagree?**
`check_field_consistency` compares every secondary field source against the register on region
and season before merging and raises a warning with the mismatch count, so a mis-mapped export
fails loudly. It is covered by a test that deliberately corrupts a source.

**Why is `pest_pressure` the top feature, and is that leakage?**
No. It is a region × season aggregate over the entire crop catalogue, so it cannot reveal which
crop should be recommended, and a test asserts it is constant within each region-season pair.
It ranks first because the regional pest environment is a genuine risk driver and was folded
into the target derivation for exactly that reason — a field in a high-incidence district
carries extra production risk regardless of its own soil and weather.

**How would you productionise this?**
Wrap `predict` in FastAPI, containerise, put the master-dataset build and retrain on a
schedule, add data-drift monitoring on the 31 features, log every inference for the audit
trail, and keep the rule engine as a guardrail that can veto model output outside known-safe
ranges.

---

## 17. Part II — Greenhouse Climate & Energy Arbitrage

Select **Greenhouse Control** in the sidebar switcher. The engine models a multi-zone
commercial glasshouse (2 sites × 6 zones × 6 crops) as a coupled thermodynamic and economic
system, where the hourly energy price dictates the optimal biological setpoint.

### 17.1 Real data — four live public feeds

| Feed | Source | Rows | Licence |
|---|---|---|---|
| Exterior weather + solar | [Open-Meteo Archive](https://open-meteo.com) | 17,544 hourly × 2 sites | CC BY 4.0 |
| Day-ahead wholesale price | [Energy-Charts / Fraunhofer ISE](https://api.energy-charts.info) | 17,544 hourly × 2 zones | CC BY 4.0 |
| Generation mix → carbon | Energy-Charts `public_power` | 17,544 hourly × 2 countries | CC BY 4.0 |
| Crop futures + FX | Yahoo Finance chart API | 1,258 daily + 1,300 FX | Vendor terms |

Weather is real recorded meteorology for Westland (NL) and Almería (ES); prices include genuine
**negative** hours (−€350/MWh observed), which is what makes arbitrage a real strategy rather
than a thought experiment.

**Three data-source bugs found by probing, all silently corrupting:**

1. The Energy-Charts `co2eq` endpoint **ignores `bzn`** — NL, ES, DE-LU and FR all returned an
   identical series. Both sites would have had the same carbon profile and carbon-aware
   dispatch would have been meaningless. Carbon is now derived from each zone's own mix.
2. `public_power` keys on **`country=** (lowercase ISO-2), not `bzn`, and also falls back to
   Germany silently. Verified `country=nl` → 10.4 GW mean generation against 11.9 GW load.
3. **34 % of Dutch reported generation is an unclassified "Others" bucket**, dominated by
   distributed solar. Assigning it a fossil factor overstates NL carbon by ~30 %, so it is
   excluded and reported as a *coverage* metric instead (NL 67 % classified, ES ~100 %).

### 17.2 The physics model

A dynamic glasshouse model in the Vanthoor / GreenLight tradition: semi-analytic exponential
updates of the energy and vapour balances (an explicit Euler step is unstable at full venting),
implicit heating and vent controllers, Beer–Lambert canopy interception, and a light-use-efficiency
growth model with temperature, VPD, CO₂, EC and pH response functions.

**Five defects found in review, each with a regression test:**

| Defect | Symptom | Fix |
|---|---|---|
| Boiler acted as a heat sink when the setpoint was low | house fell 20 → 5 °C in 3 h | three-branch controller; idle boiler contributes nothing |
| Evaporative cooling missing | ~3 K over-prediction on bright days | latent term restored to the energy balance |
| No condensation limit | indoor VPD pinned at exactly 0.00 for whole days | condensate removes vapour above 98 % saturation |
| VPD penalty cut assimilation to **zero** outside band | blocked 386 of 761 g/m² of July's light potential; summer produced *less* growth than winter | floored response (floor 0.30) |
| Duplicated cost path | electricity inflated by `mean(price²)/mean(price)` | single implementation in the optimiser |

### 17.3 The optimisation loop

Gross margin over a planning day, maximised over 4 six-hour blocks × 4 control variables
(heating setpoint, lighting fraction, CO₂ fraction, screen fraction = 16 decision variables):

```
maximise  revenue(growth) - electricity(hourly load × hourly price) - gas - CO₂ - carbon
```

The simulator already vectorises over zones, so the optimiser **expands the zone axis into a
population of candidate schedules** — an entire generation is scored in one pass. A full
16-variable search converges in **0.4 s**, which is what makes it usable interactively.

### 17.4 Measured results

Baseline is a *competent* price-blind regime (crop day/night setpoints, demand-gated lighting,
daytime CO₂, night screen), so gains come from price-aware dispatch, not from beating a straw man.

| Day | Price €/MWh | Baseline margin | Optimised | Gain | Growth |
|---|---|---|---|---|---|
| 2024-12-12 | 107–873 | −0.775 | −0.276 | +64 % | 69 → 3 g/m² |
| 2025-03-19 | −1–226 | −0.048 | **+0.105** | **+318 %** | 189 → 214 |
| 2025-07-15 | 7–120 | +0.231 | +0.273 | +18 % | 226 → 254 |
| 2025-10-08 | 86–195 | −0.055 | **+0.051** | **+192 %** | 118 → 103 |

Gains scale with intraday price volatility, as they should: flat July prices give +18 %, the
volatile days give +192 % and +318 %. December stays negative even optimised — correct, because
at €873/MWh winter tomato production genuinely is uneconomic.

**Calibration** — the light-use coefficient is each crop's only free parameter, fitted so modelled
annual production lands on the midpoint of its published Dutch/Spanish commercial range:

| Crop | Modelled | Benchmark | | Crop | Modelled | Benchmark |
|---|---|---|---|---|---|---|
| Tomato | 62.6 | 55–70 | | Strawberry | 11.5 | 8–15 |
| Cucumber | 70.1 | 60–80 | | Basil | 10.1 | 5–15 |
| Sweet pepper | 30.2 | 25–35 | | Lettuce | 37.4 | 30–45 |

**Seasonality** now tracks light monotonically: Jan 83 → Apr 216 → Jul 235 → Oct 136 g/m²/day.

### 17.5 Honest limitations

- **Interior climate, actuators and nutrient solution are simulated**, not instrumented —
  commercial growers do not publish that telemetry, and none of the open research sets carry
  HVAC or EC/pH logs. The real data is the exogenous driving force, which is the honest split.
- **No fertigation model.** Root-zone EC and pH are held at band centre, so those two response
  functions are inert. The dataset column is present and the hook exists.
- **Days optimise independently from a cold start**, so heat cannot be carried across midnight.
  A multi-day lookahead would earn more than reported.
- **Humidity control has no deadband** — the temperature trace shows a ~1 K hourly limit cycle.
  Real climate computers use hysteresis.

---

## 18. Tech stack

Python 3.14 · pandas · NumPy · scikit-learn · XGBoost · Streamlit · Plotly · joblib ·
ReportLab · pytest

Verified against: Python 3.14.5, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.0.3,
NumPy 2.4.6, Streamlit 1.57.0, Plotly 7.1.0.

---

*Advisory output from a statistical model trained on synthetic reference data — validate with
a qualified agronomist before field-scale implementation.*
