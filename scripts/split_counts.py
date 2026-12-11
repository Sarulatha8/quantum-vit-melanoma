"""Prints the real image and lesion counts per split and seed (balanced set). Manuscript Section 2.3 / Appendix C.

Extracted unchanged from the Colab notebook that produced the reported numbers
(src/IAQAMF_single_cell.ipynb lineage). It is a Colab cell: it mounts Google Drive and expects the
main-run metrics_*.json files in RESULTS_DIR. Not tested outside Colab.
"""
# CPU only, no GPU needed. Single standalone cell: prints REAL split counts (nothing is guessed).
import os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=False)
import numpy as np, pandas as pd, kagglehub
from sklearn.model_selection import GroupShuffleSplit
BASE_SEED = 42
DATA_DIR = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
CSV_PATH = os.path.join(DATA_DIR, "HAM10000_metadata.csv")

# ---- prepare_data: copied unchanged from your notebook (Cell 4) ----
def prepare_data(seed: int = BASE_SEED):
    """
    Returns (train_df, val_df, test_df) with independent 70/15/15 splits
    resampled per seed, GROUPED BY lesion_id so that images belonging to
    the same physical lesion never appear in more than one split.
    HAM10000 contains multiple dermoscopic images per lesion_id; splitting
    at the image level (as in the original implementation) leaks lesion-
    specific texture/color information from train into test and inflates
    all reported metrics. This fix eliminates that leakage.

    Design rationale (for paper):
      - Binary classification (nv vs mel) targets the clinically highest-risk
        lesion pair, maximising practical specificity.
      - Balanced sampling (1:1) is performed at the LESION level (not image
        level) to avoid class-imbalance confounds without breaking grouping.
      - 70/15/15 split resampled per seed via GroupShuffleSplit: captures
        data-partition variance while guaranteeing no lesion_id crosses
        train/val/test boundaries.
    """
    df = pd.read_csv(CSV_PATH)
    df = df[df["dx"].isin(["nv", "mel"])].copy()
    df["label"] = df["dx"].map({"nv": 0, "mel": 1})

    if "lesion_id" not in df.columns:
        raise KeyError(
            "lesion_id column not found in HAM10000_metadata.csv — "
            "cannot perform leak-safe grouped split. Check CSV_PATH / dataset version."
        )

    # ── Class-balance at the LESION level (a lesion is 'mel' if any of its
    #     images is labelled mel, since we filtered to nv/mel only) ─────────
    lesion_labels = df.groupby("lesion_id")["label"].max()
    min_count = lesion_labels.value_counts().min()

    keep_lesions = pd.concat([
        lesion_labels[lesion_labels == 0].sample(min_count, random_state=seed),
        lesion_labels[lesion_labels == 1].sample(min_count, random_state=seed),
    ]).index

    balanced = df[df["lesion_id"].isin(keep_lesions)].reset_index(drop=True)

    # ── Group-aware 70/15/15 split (lesion_id never crosses splits) ──────────
    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed)
    train_idx, temp_idx = next(gss1.split(balanced, groups=balanced["lesion_id"]))

    temp_df = balanced.iloc[temp_idx].reset_index(drop=True)
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed)  # 15/15 split of remaining 30%
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["lesion_id"]))

    train_df = balanced.iloc[train_idx].reset_index(drop=True)
    val_df   = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df  = temp_df.iloc[test_idx].reset_index(drop=True)

    # ── Sanity check: assert zero lesion_id overlap across splits ────────────
    s_train, s_val, s_test = (set(train_df["lesion_id"]),
                               set(val_df["lesion_id"]),
                               set(test_df["lesion_id"]))
    assert not (s_train & s_val),  f"LEAK detected: train/val share {len(s_train & s_val)} lesion_id(s)"
    assert not (s_train & s_test), f"LEAK detected: train/test share {len(s_train & s_test)} lesion_id(s)"
    assert not (s_val & s_test),   f"LEAK detected: val/test share {len(s_val & s_test)} lesion_id(s)"

    return train_df, val_df, test_df

# Build default split for Cell 5 loader setup (seed=42)
TRAIN_DF, VAL_DF, TEST_DF = prepare_data(seed=BASE_SEED)

# ---- counts ----
raw = pd.read_csv(CSV_PATH); sub = raw[raw.dx.isin(["mel", "nv"])]
print("BEFORE balancing (mel+nv): images", len(sub), "| lesions", sub.lesion_id.nunique(),
      "| mel images", int((sub.dx == "mel").sum()), "| nv images", int((sub.dx == "nv").sum()),
      "| mel lesions", sub[sub.dx == "mel"].lesion_id.nunique(), "| nv lesions", sub[sub.dx == "nv"].lesion_id.nunique())
rows = []
for seed in range(42, 55):
    for name, df in zip(("train", "val", "test"), prepare_data(seed)):
        rows.append(dict(seed=seed, split=name, images=len(df), lesions=df["lesion_id"].nunique(),
                         mel_img=int((df.label == 1).sum()), nv_img=int((df.label == 0).sum())))
r = pd.DataFrame(rows); r.to_csv("split_counts.csv", index=False)
print(r.groupby("split")[["images", "lesions", "mel_img", "nv_img"]].agg(["min", "max"]).to_string())
b = prepare_data(42); allb = pd.concat(b)
print("AFTER balancing, seed 42: images", len(allb), "| lesions", allb.lesion_id.nunique(),
      "| mel lesions", allb[allb.label == 1].lesion_id.nunique(), "| nv lesions", allb[allb.label == 0].lesion_id.nunique())
print(r.to_string(index=False))
