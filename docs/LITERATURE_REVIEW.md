# Literature Review

> **Before you submit this:** I verified every source below exists and confirmed its title, venue
> and URL from live search results. I could **not** verify author lists, volume/issue numbers or
> page ranges, so those are left as `[verify]` in the reference table. Complete them from the
> actual paper — do not submit the placeholders, and do not let anyone invent them for you.
> A fabricated citation is an integrity offence and it is trivially caught.

---

## 1. Scope and organisation

This review covers four bodies of work that the project draws on and one that it argues with:

1. data-driven decision support in open-field agriculture (§2);
2. physical modelling of protected cultivation (§3);
3. energy-aware control of greenhouse climate (§4);
4. the evaluation practice of the crop-recommendation literature (§5) — critically, because it
   is the closest published benchmark to this work and its reported numbers are not comparable.

§6 states the gap, and §7 maps each gap to the specific component that addresses it.

---

## 2. Data-driven decision support in open-field agriculture

### 2.1 Soil-based crop recommendation

The dominant formulation in the literature is supervised classification: a vector of soil and
agronomic measurements (nitrogen, phosphorus, potassium, pH, temperature, humidity, rainfall) is
mapped to a crop label. The most widely used public benchmark is the **Crop Recommendation
Dataset** distributed on Kaggle, comprising roughly 2,200 records over 22 crops with seven input
features. Community implementations built on this dataset routinely report held-out accuracies
above 99 %.

Two observations matter for this project. First, the feature set is essentially the same ten
parameters an agronomist would measure, which validates the choice of inputs. Second, and more
importantly, the near-perfect accuracies are a property of how the dataset was constructed —
features are drawn from tight distributions around each crop's agronomic optimum — rather than
evidence of algorithmic superiority. This is examined in §5.

### 2.2 Remote sensing and vegetation indices

Recent reviews of precision agriculture converge on multi-source data fusion as the principal
direction of travel: soil survey data combined with meteorological telemetry, satellite
vegetation indices and management records. NDVI is the most widely used index, with EVI, LAI and
NDWI used alongside it, and the reviews consistently identify **multi-source integration** and
**data quality** as the binding constraints rather than model choice. A recurring finding is that
prediction quality is limited by the availability and alignment of heterogeneous sources, not by
the sophistication of the learner.

This directly motivates the multi-dataset ingestion and schema-validation layer of the present
work: if integration is the constraint, integration deserves first-class engineering rather than
being an afterthought before `model.fit()`.

### 2.3 Yield prediction

Yield prediction work divides into two traditions. Statistical and process-based models encode
agronomic mechanism and extrapolate; machine-learning models fit observed patterns and interpolate
well but extrapolate poorly. Reviews of the ML literature note that the strongest predictors are
consistently temperature, rainfall, soil type, humidity and vegetation indices — again close to
the parameter set used here.

A methodological point recurs across these reviews: reported gains are frequently attributable to
feature engineering and data cleaning rather than to the model class. The present work takes that
seriously, investing in 21 engineered features and reporting feature importance rather than
claiming a novel architecture.

---

## 3. Protected cultivation and greenhouse modelling

### 3.1 Physical greenhouse climate models

The reference model in this field is **GreenLight**, an open-source dynamic greenhouse model
published in *Biosystems Engineering* (2020). It descends from Vanthoor's model-based greenhouse
design method (2011) and was extended by Katzin (2021) to represent LED and HPS supplemental
lighting. It solves the coupled energy and vapour balances of a glasshouse and has been evaluated
against measured heat requirements under both lamp types. **GreenLightPlus** couples GreenLight to
EnergyPlus to add building-scale energy simulation.

These models are more physically complete than the one implemented in this project: they represent
dehumidification and fogging, cultivar-specific crop parameters, and sub-hourly dynamics, and they
are validated against measured greenhouse data. §3 of the comparative study states this plainly.
The present model is a deliberate simplification — a semi-analytic energy and vapour balance with
a light-use-efficiency growth model — and is **not validated against any real greenhouse**.

### 3.2 Crop growth in controlled environments

Two modelling traditions coexist. Process-based crop models (DSSAT, APSIM, FAO AquaCrop) represent
physiology in detail and carry decades of field validation; APSIM in particular has a published
meta-analysis spanning 76 studies for wheat alone. Light-use-efficiency (LUE) models sit at the
opposite end: they convert absorbed photosynthetically active radiation into biomass through a
single efficiency coefficient modulated by stress factors. LUE models are far less mechanistic but
are far cheaper to calibrate and to run inside a control loop, which is why they remain common in
horticultural practice.

The present work adopts the LUE formulation precisely because it must be evaluated thousands of
times inside an optimiser. Its single free parameter per crop is calibrated so that modelled annual
production matches the midpoint of published commercial ranges for six crops.

### 3.3 Commercial climate control practice

The operational state of the art in industry is the commercial climate computer, which implements
rule-based and PID control with grower-defined setpoints. These systems are ubiquitous but their
algorithms and validation are not published, so they cannot be compared quantitatively in an
academic review — an omission that should be stated rather than glossed over.

---

## 4. Energy-aware greenhouse control

### 4.1 Model predictive control

Model Predictive Control is the most studied advanced control strategy for greenhouse climate.
A representative study comparing MPC against traditional relay control in a high-energy greenhouse
reports savings of approximately **30 % in electrical power** over a 20-hour horizon, while holding
a more consistent temperature trajectory. A data-driven robust MPC formulation reports **12 % less
total energy consumption** than rule-based control.

These figures are the correct benchmark for the energy component of this project, and the
comparative study places this work's 10–82 % band against them, noting that the upper bound arises
on high-volatility days where the absolute saving is modest.

### 4.2 Reinforcement learning

Recent work compares reinforcement learning against MPC for greenhouse climate control, framing the
trade-off as model-based versus learning-based control. The consistent finding is that RL can match
or exceed MPC in simulation but requires far more data and offers weaker guarantees. This is
relevant to the design decision here to use a deterministic model with a derivative-free optimiser
rather than a learned controller: it converges in under a second and its behaviour is auditable.

### 4.3 Price-responsive and carbon-aware operation

A distinct literature addresses demand response: shifting electrical load in response to price
signals or grid carbon intensity. Reviews of thermal-energy-storage-coupled heat pumps identify
load shifting as a major source of both cost and emissions reduction, and note that as variable
renewable generation grows, so does the value of flexibility. Recent work on heat pumps with
thermal storage explicitly optimises against **fluctuating electricity prices**.

This is the closest existing work to the greenhouse engine's core idea. The distinction is that
the present work couples price-responsiveness to a *biological* model — the optimiser trades
energy cost against crop growth, so it can decide that a given hour is not worth growing in.

### 4.4 Thermal storage and load shifting

The greenhouse's own thermal mass is itself a storage medium. The literature on pre-heating ahead
of a price spike depends on the building having meaningful inertia; this project models it
explicitly through an effective thermal capacity, which is what makes pre-heating a real strategy
rather than a fiction in the model.

---

## 5. Evaluation practice — a critical gap

This section is the analytical core of the review, and the part a supervisor is most likely to
value.

### 5.1 The inflated-accuracy problem

The crop-recommendation literature reports accuracies above 99 % on a public benchmark. The present
work reports 73.1 % for the equivalent task and explains why. The explanation is testable, and it
was tested: holding the model, features and split constant and changing only the label definition
moves accuracy from 74.2 % to 86.2 % — a **+12.0 percentage-point swing attributable solely to
label construction**. The shipped label deliberately deviates 12 % of rows from the agronomic
optimum, which caps achievable accuracy at 87.9 %.

The conclusion is that headline accuracy on a synthetic, near-separable benchmark is not a
meaningful basis for comparing systems. This is not a novel observation — it is standard practice
in the ML literature to report class balance and baselines — but it is frequently ignored in the
agricultural ML literature, which makes it worth stating explicitly.

### 5.2 Data leakage and honest reporting

Related concerns include target leakage through features derived from the label, unreported
minority-class performance, and absence of any ceiling or baseline. Mitigations adopted here:
a label ceiling, macro-F1 alongside accuracy, one-vs-rest AUC, per-class precision and recall,
a leakage test that asserts no target- or crop-specific column enters the feature block, and a
cross-process reproducibility test.

### 5.3 Reproducibility

A widely reported practical problem is that published agricultural ML results are rarely
reproducible: code is absent, seeds are unstated, and data splits are unspecified. This project
addresses it directly — fixed seeds, a cross-process digest test, and a documented ingestion
contract.

---

## 6. Synthesis — the gap

Three findings emerge from the literature:

1. **Multi-source integration, not model choice, is the binding constraint** in precision
   agriculture. Yet most published work treats ingestion and validation as preprocessing rather
   than engineering.
2. **Greenhouse models are physically mature but economically naive.** GreenLight-class models
   optimise a climate objective, not a margin objective, and consume no market data. Conversely,
   the demand-response literature optimises cost against building thermal models with no
   biological state.
3. **Reported accuracy in crop recommendation is not comparable across studies**, because dataset
   construction dominates the result, and ceiling/baseline reporting is rare.

**The gap:** no openly documented system was found that (a) ingests real market and weather data,
(b) couples a crop-growth model to an economic objective, and (c) reports its own evaluation
honestly with a stated ceiling and leakage controls.

## 7. How this project responds

| Literature gap | Component addressing it |
|---|---|
| Integration treated as preprocessing | `data_loader.py` — declarative schema registry, validation reports, imputation, three outlier detectors; `data_processor.py` — star-schema merge with cross-source consistency checks |
| Greenhouse models optimise climate, not margin | `greenhouse/optimizer.py` — gross-margin objective over a 16-variable control vector, real day-ahead prices, carbon-aware mode |
| Demand response models have no biological state | `greenhouse/physics.py` — growth reconciled against energy cost each hour |
| Accuracy reported without a ceiling | Label ceiling, macro-F1, AUC, per-class tables; +12.0 pp label-noise experiment |
| Leakage unchecked | Feature-block test; regional features proven constant within region-season |
| Poor reproducibility | Fixed seeds; cross-process digest test |

## 8. References

Complete the `[verify]` fields from the source before submission.

| # | Reference | Status |
|---|---|---|
| 1 | *GreenLight — An open source model for greenhouses with supplemental lighting.* Biosystems Engineering, 2020. https://www.sciencedirect.com/science/article/pii/S1537511020300738 | Title/venue/URL verified; authors, volume, pages `[verify]` |
| 2 | *GreenLight documentation* (based on Vanthoor 2011 and Katzin 2021). https://greenlight.readthedocs.io/en/latest/user/quick_start.html | Verified |
| 3 | Vanthoor, B.H.E. *A model-based greenhouse design method.* PhD thesis, Wageningen University, 2011. | Author/title/year per GreenLight docs; `[verify]` |
| 4 | Katzin, D. *Energy Saving by LED Lighting in Greenhouses: A Process-Based Modelling Approach*, 2021. | Per GreenLight docs; `[verify]` |
| 5 | *GreenLightPlus* — GreenLight coupled to EnergyPlus. https://github.com/greenpeer/GreenLightPlus | Verified; `[verify]` citation form |
| 6 | *Model Predictive Control versus Traditional Relay Control in a High-Energy Greenhouse.* Energies 14(11):3353, 2021. https://www.mdpi.com/1996-1073/14/11/3353 | Title/venue/volume/issue/URL verified; authors `[verify]` |
| 7 | *Efficient Greenhouse Temperature Control with Data-Driven Robust Model Predictive Control.* arXiv:1912.12666. https://arxiv.org/pdf/1912.12666 | Verified; authors `[verify]` |
| 8 | *Reinforcement Learning versus Model Predictive Control on Greenhouse Climate Control.* arXiv:2303.06110. https://arxiv.org/abs/2303.06110 | Verified; authors `[verify]` |
| 9 | *A methodology for model-based greenhouse design: Part 1.* Biosystems Engineering, 2011. https://www.sciencedirect.com/science/article/pii/S1537511011000948 | Title/venue/URL verified; `[verify]` |
| 10 | *Crop Recommendation Dataset.* Kaggle. https://www.kaggle.com/datasets/mayurborkar/crop-recommendation-dataset | Verified |
| 11 | *Crop Recommendation dataset.* IEEE DataPort. https://ieee-dataport.org/documents/crop-recommendation-dataset | Verified |
| 12 | *Crop yield prediction using machine learning: an extensive review.* Smart Agricultural Technology, 2024. https://www.sciencedirect.com/science/article/pii/S2772375524003228 | Verified; `[verify]` |
| 13 | *Crop yield prediction in agriculture: a comprehensive review of machine learning approaches.* Heliyon, 2024. https://www.sciencedirect.com/science/article/pii/S2405844024168673 | Verified; `[verify]` |
| 14 | *Precision agriculture for improving crop yield predictions: a review.* Frontiers in Agronomy, 2025. https://www.frontiersin.org/journals/agronomy/articles/10.3389/fagro.2025.1566201/pdf | Verified (DOI in URL); authors `[verify]` |
| 15 | *Recent developments of thermal energy storage applications in greenhouse horticulture.* 2025. https://www.sciencedirect.com/science/article/pii/S0378778825010722 | Verified; `[verify]` |
| 16 | *Thermal energy storage-coupled heat pump systems: review.* Renewable and Sustainable Energy Reviews, 2025. https://www.sciencedirect.com/science/article/pii/S1364032125008998 | Verified; `[verify]` |
| 17 | *Heat pumps with thermal storage, demand response.* arXiv:2502.03124. https://arxiv.org/pdf/2502.03124 | Verified; `[verify]` |
| 18 | DSSAT and APSIM crop simulation models — primary documentation and the published APSIM wheat meta-analysis. | **Not verified from a primary source in this session — cite from the original papers** |
| 19 | FAO AquaCrop — reference documentation. | **Not verified — cite from the FAO manual** |
| 20 | Zippenfenig, P. *Open-Meteo.com Weather API*, 2023. https://open-meteo.com | Verified from project code |
| 21 | Fraunhofer ISE. *Energy-Charts* API. https://api.energy-charts.info | Verified from project code |

### Notes on citation hygiene

- References 18 and 19 are named in this review because they are central to §3.2, but I did **not**
  open a primary source for either. Either cite them properly from the original papers or drop the
  claims that depend on them.
- The 99.5 % crop-recommendation figure is attributed to community implementations of the Kaggle
  dataset. Cite a specific repository or paper for it, not "widely reported".
- Where this review says "reviews note" or "the literature converges on", be prepared in a viva to
  name the specific review you mean.
