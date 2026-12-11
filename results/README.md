# Results

Per-seed outputs of the reported runs (seeds 42-54). Each `metrics_*.json` holds the validation and test labels and predicted probabilities, the validation-chosen threshold, and the test metrics, so every table can be recomputed.

| Folder | Content |
|---|---|
| `main_run/` | `metrics_{vit,q1,q2,full}_s{42..54}.json` (4 variants x 13 seeds), main experiment |
| `finetuned_control/` | `metrics_ctrl_lin2_s*.json`, fine-tuned classical control (Section 3.8), and its summary CSVs |
| `external_bcn20000/` | `bcn_{vit,q1}_s*.json` (retrained models applied to BCN20000, Section 3.9; `p_bcn` = predicted probabilities on the 1,805 external images) and summary CSVs |
| `summary/` | Test AUC per seed and mean test metrics of the main run, recomputed from the JSON files |

Checkpoints (`ckpt_*.pth`, about 0.4 GB each) are not included. Split lists were not saved for the reported runs; per-seed split sizes are printed by `scripts/split_counts.py`.
