# Closed-form four-qubit quantum layer on ViT-B/16: melanoma vs. nevus (HAM10000)

Code for the manuscript *"Reproducible Benchmarking of a Closed-Form Quantum Circuit in Vision Transformer-Based Melanoma Classification"*
(Sarulatha Y., Maheswari S.; submitted to Quantum Machine Intelligence).

A non-trainable, closed-form four-qubit circuit (RY, RZ, CNOT chain, parity readout) is added to a pretrained ViT-B/16 at one or two positions.
Four variants (`vit`, `q1`, `q2`, `full`) are trained on 13 independent lesion-grouped splits (seeds 42-54).

## What is in the repository

| Path | Content |
|---|---|
| `src/quantum_vit_melanoma.py` | Complete pipeline: data, model, resumable training, statistics, figures, export |
| `src/IAQAMF_FINAL_CORRECTED_SKIP_RESUME.ipynb` | Original Colab notebook used for the reported run (outputs stripped) |
| `src/IAQAMF_single_cell.ipynb` | Same code as one Colab cell |
| `quantum_layer_checks.py` | Numerical checks of the closed-form layer: z = cos(x1)cos(x3), sensitivity, invariance, Fourier content, entanglement, shot noise (manuscript Appendix B, Table B1); numpy only, optional Qiskit cross-check |
| `notebooks/IAQAMF_single_cell_with_outputs.ipynb` | The Colab notebook with its printed outputs (main run, controls, BCN20000 run, split counts) |
| `scripts/frozen_backbone_controls.py` | Frozen-backbone classical controls (head-only models), manuscript Section 3.8 |
| `scripts/finetuned_control_ctrl_lin2.py` | Fine-tuned classical control ctrl_lin2 on all 13 splits, Section 3.8 |
| `scripts/external_bcn20000.py` | Retrains ViT and Q1 on the 13 splits and tests on BCN20000, Section 3.9 |
| `results/` | Per-seed outputs of the reported runs: main run, fine-tuned control, BCN20000 test, summaries (see `results/README.md`) |
| `scripts/split_counts.py` | Image and lesion counts per split and seed |

The reported numbers were produced by the notebook in `src/`; `scripts/` holds the Colab cells for the controls and the external test, extracted unchanged (Colab-only: they mount Google Drive and need the main-run `metrics_*.json` files in `RESULTS_DIR`). `src/quantum_vit_melanoma.py` is the same code with the Colab-specific parts (Drive mounting, browser download, keep-alive script) removed; it has been checked for syntax only.

## Setup

```bash
pip install -r requirements.txt
```

Dataset: HAM10000 (`kmader/skin-cancer-mnist-ham10000`) is downloaded with `kagglehub`; a Kaggle account may be required.

Environment of the reported run: Google Colab T4 GPU, PyTorch 2.11.0, CUDA 12.8, Python 3.12.

## Check the quantum layer

```bash
python quantum_layer_checks.py            # numpy only
python quantum_layer_checks.py --qiskit   # also compares with a Qiskit statevector simulation
```

The angles are drawn from [-3, 3] with a fixed seed. Small differences in the last digits from the manuscript's Table B1 are expected when the random draws differ; the conclusions (exact closed form, dependence on x1 and x3 only) do not change.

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
