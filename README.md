# wafer-defect-cnn

Wafer-map defect-pattern classification on **WM-811K** (811,457 real wafer maps from a
production fab; 172,950 labelled into 8 defect patterns + `none`), with the three
problems that matter in a fab: **extreme class imbalance**, **explainability**
(Grad-CAM) and **what the model is worth on a production line** (confidence-based triage).

All numbers below are on the dataset's **official test split (118,595 wafers)**, never
seen in training. (Picking the weighted model as "best" did use it, see Method.)

## Results

| Strategy | Test macro-F1 | Accuracy | Defect recall¹ | False alarms on normal wafers |
|---|---:|---:|---:|---:|
| baseline (plain cross-entropy) | 0.653 | 93.6% | 70.7% | 3.9% (4,335) |
| **class-weighted loss + rotation/flip augmentation** | **0.739** | **96.1%** | 82.4% | **2.1% (2,358)** |
| class-balanced sampling + augmentation | 0.721 | 94.7% | **88.5%** | 4.0% (4,402) |

¹ share of defective wafers (7,894) that the model did not call `none`.

![per-class recall](figures/recall_by_strategy.png)

**Takeaways**

* Imbalance handling is worth +8.6 macro-F1 points; rare classes gain the most
  (Scratch recall 0.44 → 0.69, Loc 0.46 → 0.61, Donut 0.52 → 0.66).
* Balanced sampling finds the most defects (88.5%) but raises false alarms to 4.0%;
  because 93% of test wafers are normal, that costs precision and macro-F1. Which model
  to deploy is a business decision: weighted when engineer time is scarce, balanced when
  a missed defect is expensive.
* **Distribution shift**: validation macro-F1 (10% of the official *training* split) was
  0.93–0.96 but test macro-F1 is 0.72–0.74. WM-811K's train and test splits come from
  different lots and the test split is 93% `none`; a random validation split hides this.
  In production, validate on a time-/lot-separated holdout.

### Confusion matrix (weighted model)

![confusion](figures/confusion.png)

### Grad-CAM: does the model look at the defect?

![grad-cam](figures/gradcam.png)

For Center, Edge-Loc, Edge-Ring, Loc and Scratch the activation sits on the failing
dies that define the pattern (e.g. the scratch line, the edge cluster). Donut has the
lowest confidence (0.77) and a diffuse map, matching its lower recall. Grad-CAM is a
cheap sanity check that the model is not keying on wafer size or background.

## Production-line value: confidence triage

Instead of fully automating, auto-accept predictions above a confidence threshold and
send the rest to an engineer.

| Threshold | Auto-classified | Accuracy of auto-classified | Defective wafers auto-labelled `none` (missed) |
|---:|---:|---:|---:|
| none (all automatic) | 100.0% | 96.1% | 17.6% |
| 0.90 | 90.9% | 98.9% | 7.1% |
| 0.95 | 86.8% | 99.3% | 4.9% |
| **0.99** | **68.1%** | **99.7%** | **1.7%** |

**Savings estimate** (assumptions are illustrative; replace with real fab numbers):
assume 10,000 wafer maps/day and 20 s of engineer time per map review.

* Manual review of every map: 10,000 × 20 s ≈ **55.6 engineer-hours/day**.
* Threshold 0.99: only 31.9% go to an engineer ≈ **17.7 h/day, a 68% reduction
  (≈ 38 h/day saved)**, while 99.7% of auto-classified maps are correct.
* The 1.7% residual miss rate is the price; the threshold is the knob between engineer
  hours and missed defects.

## Method

* **Data** (`src/prepare.py`): labelled wafers only, resized to 64×64 with
  nearest-neighbour sampling (die values stay {0 background, 1 pass, 2 fail}), encoded as
  two binary channels (pass, fail). Official train/test split kept; 10% of train held out
  (stratified) for model selection.
* **Model** (`src/model.py`): 4 blocks of two 3×3 convs (32-64-128-128 channels, BatchNorm, ReLU),
  max-pooling between blocks, global average pooling, dropout 0.3, linear head; 0.58 M parameters.
* **Training** (`src/train.py`): AdamW (lr 2e-3, wd 1e-4) with one-cycle schedule, batch 256,
  20 epochs; the last epoch is evaluated, so the test split never influences training.
  It did influence the comparison: validation macro-F1 ranks the *baseline* first (0.958, vs 0.951
  balanced and 0.933 weighted), and only the test split shows weighted is better. 0.739 is therefore
  slightly optimistic; a lot-separated validation split would be needed to choose fairly. One seed each. Class weights ∝ 1/√frequency (inverse
  frequency over-corrects at a 1:1000 ratio). Augmentation: random 90° rotations and flips,
  which are label-preserving for wafer maps.
* **Hardware**: Apple M1 (MPS), ~2 min/epoch.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# Download WM-811K (MIR Lab: http://mirlab.org/dataSet/public/MIR-WM811K.zip) to data/raw/ and unzip
.venv/bin/python src/prepare.py                 # -> data/wm811k_64.npz
for s in baseline weighted balanced; do .venv/bin/python src/train.py --strategy $s; done
.venv/bin/python src/analyze.py weighted        # figures/ and results/summary.json
```

Dataset: M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern Recognition and
Similarity Ranking for Large-Scale Data Sets", IEEE TSM 2015.
