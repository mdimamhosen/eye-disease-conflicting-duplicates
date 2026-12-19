# RFMiD held-out evaluation: protocol fixed before any result

Written 2026-12-19, before the evaluation kernel was pushed. No RFMiD image or result had been seen.
RFMiD played no part in development: no model, preprocessing step or hyperparameter was chosen with it.

## Data
- RFMiD (Retinal Fundus Multi-disease Image Dataset), Kaggle mirror `andrewmvd/retinal-disease-classification`.
  Labels were assigned by retinal experts (dataset paper: Pachade et al., Data 2021, 6(2), 14).
- All three official parts (training 1,920, validation 640, test 640) are used, because no model is trained on RFMiD.
- Inclusion: an image is kept only if it has exactly one positive disease label and that label maps to one of our classes,
  or if Disease_Risk = 0 with no positive label (Healthy). Images with two or more labels are excluded.
- Mapping (fixed): Normal -> Healthy; DR -> Diabetic Retinopathy; MYA -> Myopia; MS -> Macular Scar;
  CSR -> Central Serous Chorioretinopathy; ODE -> Disc Edema; RP -> Retinitis Pigmentosa;
  ODC (optic disc cupping) -> Glaucoma. ODC is a glaucoma sign, not a diagnosis, so it is a weak mapping.
  Retinal Detachment and Pterygium have no RFMiD label and are not scored.
- Overlap control: the same md5 / pHash (Hamming <= 4) check against our dataset as for JSIEC and Kaggle EDC;
  overlapping, duplicated or label-conflicting images are removed.

## Models (no retraining, no threshold or calibration change)
- S6 full single model, seeds 0, 1, 2 (seed 0 = reused GKF fold-0 checkpoint).
- R1 normalisation, seeds 0, 1, 2. R2 normalisation + strong augmentation, seeds 0, 1, 2.
- S8 three-fold ensemble (descriptive only).
- Each checkpoint is first re-scored on the internal test images; prediction agreement with its saved probabilities
  must be >= 99 %, otherwise the result is reported as not verified.

## Scoring
- Restricted argmax over the mapped classes present, single view (no flip), as for JSIEC and Kaggle EDC.
- Primary metric: accuracy. Secondary: macro-F1.

## Comparisons (fixed)
- Primary: R1 vs S6. Secondary: R2 vs S6, R2 vs R1.
- Per-seed accuracy differences; mean over seeds with a 95 % CI from a paired bootstrap of images
  (2,000 resamples) on seed-averaged correctness; exact McNemar on seed 0.
- Sensitivity analysis: the same comparisons with the Glaucoma (ODC) images removed.

## Reporting
- Results are reported whatever their direction, in the main text, including a null or negative result.

## Deviation (recorded 2026-12-19, after the run)
- The R1 seed-0 checkpoint no longer existed: it had been deleted after scoring, before R1 was added to the list of
  kept checkpoints. A second kernel (`eye-rfmid-r1s0`) searched every earlier output and did not find it.
  R1 is therefore evaluated with seeds 1 and 2, every R1 comparison uses the seeds both models share, and the
  McNemar test for R1 comparisons uses seed 1 instead of seed 0.
  Retraining seed 0 was rejected because the new model would not be the one scored on the other test sets.
- All other checkpoints passed the internal agreement check (0.998 to 1.000).
