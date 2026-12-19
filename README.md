# supply-chain-disruption-prediction

AI-based supply chain disruption prediction. When an earthquake is reported,
this tool estimates, for every supply chain site within 300 km, the
probability that the site will be disrupted, and names the products at risk.

The inputs are the earthquake's magnitude, location and depth, which seismic
agencies publish within minutes. A prediction is therefore available hours
or days before the affected companies issue statements.

```
$ sc-predict predict --magnitude 7.4 --latitude 23.82 --longitude 121.56 --depth 35

Earthquake of magnitude 7.4, depth 35 km
  SITE                                         DISTANCE  PROBABILITY  PREDICTION PRODUCT GROUP
  TSMC Taichung fabs                             102 km          47%  possible   logic foundry
  Micron Taichung fab                            102 km          47%  possible   memory (DRAM)
  TSMC Hsinchu fabs                              125 km          32%  possible   logic foundry
  Micron Fab 2 (former Inotera)                  132 km          28%  possible   memory (DRAM)
  TSMC Tainan fabs (Fab 6, Fab 14, Fab 18)       150 km          21%  possible   logic foundry
  UMC Fab 12A                                    150 km          21%  possible   logic foundry
```

`sc-predict live` does the same for every recent earthquake in the USGS
catalogue.

## Scope of version 0.1.0

The model predicts **earthquake-triggered** disruptions only. Earthquakes are
the single largest cause in the
[semiconductor-disruption-events](https://github.com/nadiaislamtanha225-sketch/semiconductor-disruption-events)
record (8 of 32 events), and the only cause for which a precise, public,
real-time trigger signal exists. Fires, power failures, export controls and
other causes are not predicted.

## What the model learned from

Real data only: 490 pairs of (site, earthquake), each an earthquake of
magnitude 6.0 or more within 300 km of a listed site between 2011 and 2025.
In 21 of those pairs the earthquake is the documented trigger of a
disruption at that site. They come from 132 earthquakes, 8 of which caused
documented disruptions, at 18 sites in Japan and Taiwan.

| Source | Used for |
|---|---|
| USGS earthquake catalogue | Magnitude, location, depth and time of each earthquake |
| semiconductor-disruption-events | Which earthquakes disrupted which sites |
| [supply-chain-fab-hazard-exposure-map](https://github.com/nadiaislamtanha225-sketch/supply-chain-fab-hazard-exposure-map) | The site list and coordinates |

The labelling rules are written at the top of `src/sc_disruption_prediction/dataset.py`
and the resulting table is in `data/training_table.csv`.

## Does it work? Results on earthquakes the model had not seen

Every test keeps all rows of one earthquake on the same side of the split.

**Forward test:** trained on 2011 to 2019 (6 disruptions), tested on 2020 to
2025 (160 pairs, 15 disruptions).

| Method | ROC AUC | Average precision | Disruptions flagged at 15% or more | False alerts |
|---|---|---|---|---|
| Logistic regression (the shipped model) | 0.946 | 0.752 | 5 of 15 | 0 |
| Random forest | 0.933 | 0.674 | 7 of 15 | 4 |
| Gradient boosting | 0.506 | 0.214 | 2 of 15 | 0 |
| Baseline: magnitude only | 0.840 | 0.479 | | |
| Baseline: magnitude 7+ within 200 km | 0.872 | 0.499 | | |

**Leave-earthquakes-out:** eight folds over all 490 pairs (21 disruptions).

| Method | ROC AUC | Average precision | Disruptions flagged at 15% or more | False alerts |
|---|---|---|---|---|
| Logistic regression (the shipped model) | 0.968 | 0.630 | 16 of 21 | 13 |
| Random forest | 0.966 | 0.523 | 17 of 21 | 20 |
| Gradient boosting | 0.940 | 0.435 | 14 of 21 | 17 |
| Baseline: magnitude only | 0.870 | 0.359 | | |
| Baseline: magnitude 7+ within 200 km | 0.823 | 0.403 | | |

How to read this:

- **It ranks well.** Given an earthquake, the model orders sites by risk far
  better than chance (0.5) and better than both rules of thumb.
- **Its probabilities are cautious, and it misses real disruptions.** In the
  forward test it flagged 5 of 15. The misses are mostly large offshore
  earthquakes 130 to 280 km away (February 2021 and March 2022, off
  Fukushima), which halted fabs through blackouts and safety stops and which
  the model scores at 2% to 18%.
- **Simple beats complex here.** With only 21 positive examples, gradient
  boosting fails outright in the forward test. This is why the shipped model
  has three inputs.
- **These numbers come from 21 disruptions.** One or two events more or less
  would move them noticeably. Treat them as encouraging, not established.

Run `sc-predict evaluate` to reproduce both tables and to see the
probability given to each documented disruption by a model that never saw
its earthquake.

## What the model says

```
How each input changes the odds of disruption
  per +0.5 magnitude        multiplies the odds by 4.34
  per halving of distance   multiplies the odds by 8.93
  per +10 km depth          has almost no effect
```

`sc-predict explain` prints this with a table of example probabilities. The
whole model is three coefficients in `model/disruption_model.json`.

## Install and use

Requires Python 3.10 or later, with numpy and scikit-learn.

```
python -m pip install -e ".[dev]"

sc-predict predict --magnitude 7.5 --latitude 37.5 --longitude 137.2 --depth 10
sc-predict live --days 30          # recent earthquakes from USGS (uses the internet)
sc-predict evaluate                # both tests, all methods
sc-predict explain
sc-predict train                   # rebuild the table and refit from data/
```

From Python:

```python
from sc_disruption_prediction import DisruptionModel

model = DisruptionModel.load("model/disruption_model.json")
model.predict(magnitude=7.4, distance_km=110, depth_km=35)
```

Predictions fall into three levels, fixed before the evaluation was run:
**likely** (50% or more), **possible** (15% or more) and **unlikely**.

## Limitations

- **Earthquakes only**, as stated above.
- **Small sample.** 21 disruptions from 8 earthquakes.
- **Unrecorded disruptions count as "no disruption".** The record is not a
  census, so some earthquakes labelled as harmless did cause halts that were
  never documented. This makes the model under-predict.
- **Japan and Taiwan only.** Every positive example is there. The model has
  no evidence about sites in other regions or about buildings to other
  standards.
- **No site-specific knowledge.** Two sites at the same distance get the same
  probability. Soil, construction and backup power are not modelled.
- **Locations are approximate.** Site coordinates are town or district
  centroids, so distances can be off by several kilometres. That matters
  most for nearby earthquakes.
- **Range.** Magnitude 6.0 and above, within 300 km. The tool refuses smaller
  earthquakes and ignores more distant sites.
- **Disruption is yes or no.** The model does not predict how long a site
  will be down; see
  [supply-chain-recovery-time-estimator](https://github.com/nadiaislamtanha225-sketch/supply-chain-recovery-time-estimator).

## Licence

Code: MIT ([LICENSE](LICENSE)). Data sources and their licences are in
[data/README.md](data/README.md).
