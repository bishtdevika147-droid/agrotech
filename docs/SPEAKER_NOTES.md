# Speaker Notes — one-page script

Print this. Hold it, don't read it. The numbers are on the slides; your job is the argument.

**Total: 12 minutes.** If cut to 8, present slides **1 · 3 · 5 · 7 · 8 · 10 · 13 · 16**.

---

| # | Slide | Say this | Time |
|---|---|---|---|
| 1 | Title | *"Two engines on one platform. One predicts field outcomes from ten measurements. The other decides when a greenhouse should heat and light, using real electricity prices."* Then stop and let it land. | 0:45 |
| 2 | Two problems | *"Both reduce to the same shape — heterogeneous data into a defensible decision. The greenhouse side adds a biological constraint on an economic objective, which is the novel part."* | 0:45 |
| 3 | Architecture | Walk top-down: *"Engine 1 predicts. Engine 2 simulates then optimises. Only one of them is machine learning in the inference path — I want that distinction clear before you ask."* | 1:00 |
| 4 | Field diagnosis | *"Ten inputs, three answers. Thirty-one features from those ten, and one feature function shared by training and serving — so train/serve skew can't happen, it isn't just tested for."* | 0:45 |
| 5 | Field results | *"Accuracy is 0.730, which sounds low — until you notice the ceiling is 0.879. The labels deliberately contain 12 percent deviation, so 100 percent is unreachable by construction. We're at 0.730 against that ceiling, with ROC-AUC 0.888."* | 1:00 |
| 6 | Engine 2 idea | *"The constraint isn't a rule, it's economic. Damaging the crop reduces growth, so the optimiser gets punished for it. Sixteen variables, four blocks, converges in 0.4 seconds."* | 1:00 |
| 7 | Engine 2 results | *"Don't read the numbers — look at the shape. Gains track price volatility: plus 18 percent on a flat July day, plus 192 and plus 318 on the volatile ones. And the 318 percent day is only 15 cents per square metre in absolute terms."* | 1:00 |
| 8 | **It can also say no** | *"December 12th, peak price 873 euros a megawatt-hour. The optimised margin stays negative — and that's the correct answer. Winter tomato production genuinely isn't economic. A yield maximiser would tell you to grow more. This tells you what it costs."* **Pause here.** | 0:50 |
| 9 | Datasets | *"Four real feeds, licence-tracked, 17,544 hourly records each. Interior climate is modelled — and labelled as modelled in this table. Never presented as instrumentation. That was a design requirement."* | 0:45 |
| 10 | **The 99% question** | *"Same model, same features, same split — only the labels changed. Twelve points of accuracy from label construction alone. So the 99 percent benchmark measures its dataset, not its model. We're not more accurate; we're more honestly measured."* | 1:00 |
| 11 | Rigour | *"Six evaluation controls against none. Label ceiling, macro-F1, AUC, per-class metrics, leakage tests, cross-process reproducibility."* | 0:35 |
| 12 | Positioning | *"GreenLight and GreenLightPlus model the greenhouse better than mine does — dehumidification, cultivar parameters, validation against measured data. What mine adds is below that line: real prices, grid carbon, multi-zone margin optimisation."* | 0:50 |
| 13 | **Where we lose** | *"Zero years of accumulated validation against DSSAT's forty. Ten crops against thirty. My greenhouse model has never been validated against a real one. I'd rather say that than have it found."* | 0:40 |
| 14 | Engineering depth | *"Five physics defects I found reviewing my own model — the boiler acting as a heat sink, no condensation limit so VPD pinned at zero, and a VPD penalty that cut assimilation to zero and blocked half the summer light. Each now has a named regression test. 121 tests total."* | 1:00 |
| 15 | Limitations | Read the left column. Then: *"The first thing I'd do next is one season of grower telemetry. That converts every modelled claim into a measured one, and it matters more than any interface work."* | 0:40 |
| 16 | Close | *"Two engines, one platform. One predicts. One decides, using real prices — and says plainly which of its numbers are measured and which are modelled."* **Stop. Do not summarise again.** | 0:30 |

---

## The four questions, verbatim

**"Why only 73 percent?"**
> "The label ceiling is 87.9 percent — the labels intentionally include 12 percent deviation, so 100 is unreachable. I'm at 0.730 against that ceiling. And I proved the point: retraining on noise-free labels gives 86.2 with the same model."

**"Is the greenhouse model validated?"**
> "No. That's the biggest gap and my top future-work item. GreenLight is validated against measured heat requirements; mine isn't validated against anything."

**"Is the data real?"**
> "The four greenhouse feeds are — live downloads with licences tracked. The six field datasets are synthetic, generated from documented ranges. Both are labelled in the provenance table."

**"Why not just use GreenLight?"**
> "GreenLight optimises climate. This optimises margin, from real prices. Different objective."

---

## Three things to avoid

1. **Don't quote +318 % without the absolute figure.** It's a percentage of a near-negative baseline. Say "0.15 euros per square metre per day" in the same breath.
2. **Don't call it an AI system.** Three predictions and one optimiser. Overstating it invites the question you least want.
3. **Don't skip slide 13.** The gap slide is what makes slides 5, 10 and 11 believable.
