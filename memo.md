# Memo to the Quality Head

**Subject:** Label Quality Audit — Root Causes & Process Fixes

The first defect model did not fail because of model capacity—it failed because **two preventable issues corrupted our training labels**:

1. **Paper-sheet transcription shift (Batches 7 & 8):** When Inspector A's paper sheets were typed in at the end of the day, labels were shifted by one row. Agreement with Inspector C collapsed to 24.0% ($\kappa = -0.032$) in Batch 7 and 12.2% ($\kappa = -0.118$) in Batch 8; aligning by one row restores agreement to 91.8% and 87.8%. Because our tie-breaker favours Inspector A, this injected ~80+ wrong labels.
2. **Faint-stain calibration gap (Inspector C):** In non-shifted batches, Inspector C labelled ~30% of A's and B's `stain` patches as `ok`.
3. **Hygiene gaps:** 3 completely dark frames and 6 exact pixel duplicates of the gold test set were present in training.

**Impact on the model (120-patch gold set):**
- **House-rule baseline (n=441):** Macro-F1 = **0.8681** (`stain` recall = 0.5789, `slub` recall = 0.7778)
- **Cleaned labels (n=441, shift fixed):** Macro-F1 = **0.9009** (`stain` recall = 0.6842, `slub` recall = 0.9444)
- **Unanimous-only (n=301):** Macro-F1 = **0.9254**

**Three changes for Monday morning:**
1. **Retire paper-sheet entry:** Enter all labels directly on the tablet at the frame so row-shift transcription errors cannot occur.
2. **Calibrate new inspectors on faint stains:** Run a 20-patch calibration check with side-by-side examples of gentle lighting gradients (`ok`) vs. faint `stain` before solo shifts.
3. **Automate pre-training hygiene:** Block frames with mean brightness < 20 or std < 5, and deduplicate against the gold set by pixel hash.
