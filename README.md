# Closed-form four-qubit quantum layer on ViT-B/16: melanoma vs. nevus (HAM10000)

Code for the manuscript *"A Closed-Form Four-Qubit Quantum Layer Shows No Reliable Gain in Vision Transformer-Based Melanoma Classification: A Lesion-Grouped, Multi-Seed Study on HAM10000"*
(Sarulatha Y., Maheswari S.; [manuscript DOI / citation to be added]).

A non-trainable, closed-form four-qubit circuit (RY, RZ, CNOT chain, parity readout) is added to a pretrained ViT-B/16 at one or two positions.
Four variants (`vit`, `q1`, `q2`, `full`) are trained on 13 independent lesion-grouped splits (seeds 42-54).

## What is in the repository

| Path | Content |
|---|---|
| `src/quantum_vit_melanoma.py` | Complete pipeline: data, model, resumable training, statistics, figures, export |
| `notebooks/IAQAMF_FINAL_CORRECTED_SKIP_RESUME.ipynb` | Original Colab notebook used for the reported run (outputs stripped) |
| `notebooks/IAQAMF_single_cell.ipynb` | Same code as one Colab cell |
| `results/` | Per-run metrics (JSON), summary tables (CSV/XLSX) |
| `figures/` | Figures used in the manuscript (PDF) |

The reported numbers were produced by the notebook in `notebooks/`. `src/quantum_vit_melanoma.py` is the same code with the Colab-specific parts (Drive mounting, browser download, keep-alive script) removed; it has been checked for syntax only.

## Setup

```bash
pip install -r requirements.txt
```

Dataset: HAM10000 (`kmader/skin-cancer-mnist-ham10000`) is downloaded with `kagglehub`; a Kaggle account may be required.

Environment of the reported run: Google Colab T4 GPU, PyTorch 2.11.0, CUDA 12.8, Python 3.12.

## Run

```bash
python src/quantum_vit_melanoma.py
```

Set `IAQAMF_RESULTS_DIR` to choose where results are written. Completed runs (`metrics_*.json`) are skipped, and interrupted runs resume from their checkpoint, so the script can be restarted safely. Full run: 52 training jobs, several hours on a T4.

## Protocol in brief

- Task: melanoma (positive) vs. melanocytic nevus; classes balanced 1:1 at lesion level.
- Split: `GroupShuffleSplit` on `lesion_id`, 70/15/15, redrawn per seed; assertions check that no lesion crosses partitions.
- Backbone: torchvision ViT-B/16 (ImageNet-1K), last two encoder layers trainable.
- Quantum layer: no trainable parameters; angles are raw backbone features (Q1: features 0-3, Q2: features 4-7); output is analytically `cos(theta_1) cos(theta_3)`.
- Training: AdamW (lr 5e-5, weight decay 1e-4), one-cycle schedule, batch 32, up to 50 epochs, early stopping (patience 7) on validation AUC, per-sample focal loss (gamma 2, class weights 1.0/1.2).
- Threshold: Youden's index on the validation set only.
- Statistics: Wilcoxon, paired permutation, paired and corrected t tests, Friedman, DeLong, bootstrap intervals, Holm adjustment.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
