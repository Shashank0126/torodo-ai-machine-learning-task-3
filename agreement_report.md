# Agreement Report

## 1. Overall & Pairwise Agreement

Across all 450 training patches in `annotations.csv`:
- **Exact agreement**: 309 / 450 (**68.67%**)
- **Disagreement**: 141 / 450 (**31.33%**)

Pairwise Cohen's $\kappa$ (on patches labelled by both inspectors):

| Pair | Patches ($n$) | Exact Agreement | Cohen's $\kappa$ |
|---|---:|---:|---:|
| A vs B | 300 | 85.00% | 0.7980 |
| A vs C | 299 | 64.88% | 0.5384 |
| B vs C | 150 | 80.67% | 0.7437 |

## 2. Per-Batch Agreement & Cohen's $\kappa$

| Batch | Inspectors | Entry Method | $n$ | Agreement | Cohen's $\kappa$ |
|---:|---|---|---:|---:|---:|
| 1 | A vs B | tablet | 50 | 80.0% | 0.728 |
| 2 | A vs B | tablet | 50 | 92.0% | 0.888 |
| 3 | A vs B | paper sheet, typed later / tablet | 50 | 90.0% | 0.850 |
| 4 | A vs B / A vs C / B vs C | tablet | 50 | 82.0% / 84.0% / 84.0% | 0.767 / 0.788 / 0.791 |
| 5 | A vs B / A vs C / B vs C | tablet | 50 | 82.0% / 86.0% / 74.0% | 0.754 / 0.804 / 0.628 |
| 6 | A vs B / A vs C / B vs C | tablet | 50 | 84.0% / 92.0% / 84.0% | 0.794 / 0.895 / 0.792 |
| 7 | A vs C | paper sheet, typed later / tablet | 50 | **24.0%** | **-0.032** |
| 8 | A vs C | paper sheet, typed later / tablet | 49 | **12.2%** | **-0.118** |
| 9 | A vs C | tablet | 50 | 90.0% | 0.870 |

## 3. Label Problems & Evidence

### Problem 1: 1-Row Transcription Shift in Batches 7 & 8 (Process Error)
- **What it is**: In Batches 7 and 8, Inspector A's labels were shifted by 1 row during `paper sheet, typed later` entry. Because the house rule breaks ties in favour of Senior Inspector A, 2-inspector ties in Batches 7 & 8 were resolved to the *wrong* (shifted) label.
- **Evidence**:
  - Shifting Inspector A by +1 row (equivalently `C.shift(-1)`) jumps agreement in **Batch 7** from **24.0% ($\kappa = -0.032$)** to **91.8% ($\kappa = 0.889$)**, and in **Batch 8** from **12.2% ($\kappa = -0.118$)** to **87.8% ($\kappa = 0.844$)**.
  - In 5-fold CV with the baseline model, **56 of the 65 lowest-probability patches** came from Batches 7 (25) and 8 (31), and the model's high-confidence predictions matched Inspector C rather than Inspector A.

### Problem 2: Inspector C Misses Faint Stains (Human Calibration Error)
- **What it is**: Inspector C (who joined in October 2026) frequently labels faint `stain` patches as `ok`.
- **Evidence**:
  - Excluding the shifted Batches 7 & 8, in A vs C (Batches 4–6, 9), A labelled 35 patches as `stain`, and C labelled **10 of them (28.6%)** as `ok`. Meanwhile A labelled only 2 of C's 74 `ok` patches as `stain`.
  - Similarly, in B vs C (Batches 4–6), B labelled 26 patches as `stain`, and C labelled **8 of them (30.8%)** as `ok`.

### Problem 3: Dataset Hygiene Issues (Non-Label / Pipeline Errors)
- **Unusable dark frames (3 patches)**: `patch_0016`, `patch_0102`, and `patch_0158` have pixel means of 3.97–4.04 and standard deviations of 2.56–2.64 (compared to mean $\ge 105.7$ and std $\ge 7.59$ for all other 447 patches).
- **Gold-set leakage (6 patches)**: Exact MD5 pixel-hash comparison found 6 training patches identical to gold-set images (`patch_0049`=`gold_018`, `patch_0145`=`gold_019`, `patch_0146`=`gold_052`, `patch_0261`=`gold_053`, `patch_0285`=`gold_077`, `patch_0446`=`gold_096`). All 9 were removed from training.
