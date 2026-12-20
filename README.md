# Conflicting duplicates in the Eye Disease Image Dataset: code and split

Code, data split and analysis scripts for the paper (citation to be added on acceptance).

Archived release: [doi:10.5281/zenodo.25441453](https://doi.org/10.5281/zenodo.25441453) (all versions: [10.5281/zenodo.25441452](https://doi.org/10.5281/zenodo.25441452)).

## Contents
| Path | What it is |
|---|---|
| `data/original_split.csv` | The 5,335 original images: class, file name, MD5, MD5 group, whether the group carries conflicting labels, and our 70/20/10 split |
| `data/augmented_split.csv` | The augmented copies, each assigned to the split of its original |
| `data/conflict_groups.csv` | The 464 groups of byte-identical images filed under more than one class |
| `code/01_train_groupkfold.ipynb` | Training of the full model (ResNet50 + ViT-B/16 attention fusion), three folds |
| `code/02_ablation.ipynb` | Every ablation, baseline and repeated-seed run, plus JSIEC and Kaggle EDC scoring. Set `plan = [...]` to the runs you want |
| `code/03_rfmid_eval.ipynb` | Held-out RFMiD evaluation of the saved checkpoints (no training) |
| `code/04_xai.py` | Grad-CAM++ and ViT attention maps with the masking test |
| `analysis/*.py` | Tables, figures and paired statistics from the saved `probs.npz` files |
| `RFMID_PROTOCOL.md` | RFMiD evaluation protocol, fixed before any RFMiD result was seen |

## Data (not redistributed)
- Eye Disease Image Dataset (Mendeley Data): `Original Dataset` and `Augmented Dataset` folders.
- JSIEC 1000 fundus images (Zenodo 10.5281/zenodo.3477552).
- Kaggle Eye Diseases Classification (`gunavenkatdoddi/eye-diseases-classification`).
- RFMiD (Pachade et al., Data 2021, 6(2), 14; Kaggle mirror `andrewmvd/retinal-disease-classification`).

## Running
The notebooks ran on Kaggle (one NVIDIA T4, PyTorch 2.11.0, torchvision 0.26.0). Attach the datasets above
and the `data/` folder (as `splits/`), then run all cells. Analysis scripts:
`python3 analysis/make_tables.py data/original_split.csv <eye_ablation output dir>`.

## License
Code: MIT (see `LICENSE`). The split and conflict-group files list file names and hashes only; the images belong to their original datasets and keep those licences.
