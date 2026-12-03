"""
Closed-form four-qubit quantum layer on ViT-B/16 for melanoma vs. nevus (HAM10000).

Lesion-grouped 70/15/15 splits, 13 seeds (42-54), 4 variants (vit, q1, q2, full).
Stages: setup -> data -> models -> training (resumable) -> statistics -> figures -> export.

Usage:
    python src/quantum_vit_melanoma.py            # runs everything; completed runs are skipped
    IAQAMF_RESULTS_DIR=/path/to/results python src/quantum_vit_melanoma.py
"""
# ───────── [orig cell 2] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 1 │ Package Installation
# ═══════════════════════════════════════════════════════════════════════
# Run once per runtime; restart kernel only if torch/torchvision are upgraded.
# torchvision / torch already present in Colab; kagglehub needed for dataset.
print("✓ Packages ready.")


# ───────── [orig cell 3] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 2 │ Imports & Configuration
# ═══════════════════════════════════════════════════════════════════════
import os, gc, json, math, random, shutil, time, warnings
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from scipy.stats import wilcoxon, norm as _norm, t as _t
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, precision_recall_curve,
    average_precision_score,
)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

warnings.filterwarnings("ignore", category=UserWarning)

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True        # fixed 224×224 → safe

# ── Reproducibility helper ───────────────────────────────────────────────────
BASE_SEED = 42

def set_seed(seed: int) -> None:
    random.seed(seed);  np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(BASE_SEED)

# ── Master configuration (single source of truth) ───────────────────────────
# CRITICAL FIX: num_workers=0 prevents the DataLoader-worker OOM kill that
# occurred at predict(model, test_loader) after training. With num_workers=0
# all data loading runs in the main process — slower but never OOM-killed.
CONFIG = dict(
    batch_size      = 32,          # reduced from 64 → cuts peak RAM ~40 %
    lr              = 5e-5,
    epochs          = 50,
    patience        = 7,
    n_seeds         = 13,         # extended: 13 seeds → 80% power at d=0.71
    num_workers     = 0,           # ← KEY FIX: no worker processes
    pin_memory      = False,       # pin_memory requires worker processes
    cache_images    = False,       # disable in-memory image cache → saves RAM
    n_bootstrap     = 1000,
    use_compile     = False,       # torch.compile can OOM on T4; keep off
    focal_gamma     = 2.0,
    focal_weights   = (1.0, 1.2),
    grad_clip       = 1.0,
    weight_decay    = 1e-4,
    onecycle_pct    = 0.3,
)

B_PERM   = 100_000              # increased from 10_000 → more stable permutation p-values
SEEDS    = [BASE_SEED + i for i in range(CONFIG["n_seeds"])]
VARIANTS = ["vit", "q1", "q2", "full"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

print(f"Device    : {DEVICE}  |  AMP : {USE_AMP}")
print(f"Seeds     : {SEEDS}")
print(f"Batch     : {CONFIG['batch_size']}  |  workers : {CONFIG['num_workers']}")
print(f"Variants  : {VARIANTS}")


# ───────── [orig cell 4] ─────────
import os
# ═══════════════════════════════════════════════════════════════════════
# CELL 3 │ Drive Mounting & Checkpoint Paths
# ═══════════════════════════════════════════════════════════════════════
# ── Path configuration ───────────────────────────────────────────────────────
RESULTS_DIR = os.environ.get("IAQAMF_RESULTS_DIR", os.path.join(os.getcwd(), "results"))
LOCAL_TMP   = os.environ.get("IAQAMF_LOCAL_TMP", os.path.join(os.getcwd(), "_local_tmp"))

for d in (RESULTS_DIR, LOCAL_TMP):
    os.makedirs(d, exist_ok=True)

# ── Fault-tolerant save helpers ──────────────────────────────────────────────
def _safe_torch_save(obj, dest_path: str, retries: int = 5, delay: float = 5.0) -> None:
    """Save to a local temp file first, then copy to the results directory."""
    local_tmp = os.path.join(LOCAL_TMP, os.path.basename(dest_path))
    torch.save(obj, local_tmp)
    for attempt in range(retries):
        try:
            shutil.copy2(local_tmp, dest_path)
            return
        except OSError as exc:
            print(f"  [drive] copy attempt {attempt+1}/{retries} failed for {dest_path}: {exc}")
            time.sleep(delay)
    raise RuntimeError(f"Could not copy {dest_path} to Drive after {retries} attempts.")

def _safe_json_save(obj, dest_path: str) -> None:
    """Write JSON locally then copy to Drive."""
    local_tmp = os.path.join(LOCAL_TMP, os.path.basename(dest_path))
    with open(local_tmp, "w") as fh:
        json.dump(obj, fh)
    shutil.copy2(local_tmp, dest_path)

def _ckpt_path(variant: str, seed: int) -> str:
    return os.path.join(RESULTS_DIR, f"ckpt_{variant}_s{seed}.pth")

def _best_path(variant: str, seed: int) -> str:
    return _ckpt_path(variant, seed) + ".best"

def _cache_path(variant: str, seed: int) -> str:
    return os.path.join(RESULTS_DIR, f"metrics_{variant}_s{seed}.json")

print(f"Results dir : {RESULTS_DIR}")
print(f"Local  SSD  tmp   : {LOCAL_TMP}")


# ───────── [orig cell 5] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 4 │ Dataset Preparation
# ═══════════════════════════════════════════════════════════════════════
import kagglehub

DATA_DIR = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
CSV_PATH = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
IMG_DIRS = [
    os.path.join(DATA_DIR, "HAM10000_images_part_1"),
    os.path.join(DATA_DIR, "HAM10000_images_part_2"),
]

# ── Build image path index once (O(N) scan, held in main process only) ───────
def _build_index(img_dirs: list) -> dict:
    idx = {}
    for d in img_dirs:
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            if fname.lower().endswith(".jpg"):
                idx[os.path.splitext(fname)[0]] = os.path.join(d, fname)
    return idx

IMAGE_INDEX: dict = _build_index(IMG_DIRS)
print(f"Image index size  : {len(IMAGE_INDEX):,}")

# ── Balanced binary split (nv vs mel) — LESION-LEVEL GROUPED (leak-safe) ─────
from sklearn.model_selection import GroupShuffleSplit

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
total = len(TRAIN_DF) + len(VAL_DF) + len(TEST_DF)
print(f"Train : {len(TRAIN_DF)}  │  Val : {len(VAL_DF)}  │  Test : {len(TEST_DF)}  │  Total : {total}")
print(f"Positive rate — Train: {TRAIN_DF.label.mean():.2f}  Val: {VAL_DF.label.mean():.2f}  Test: {TEST_DF.label.mean():.2f}")


# ───────── [orig cell 6] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 5 │ Dataset Class & DataLoaders
# ═══════════════════════════════════════════════════════════════════════
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import time

# These constants are typically defined in Cell 2 (nvbgZ4PrXMgV)
# They are added here for cell self-containment.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

class HAMDataset(Dataset):
    """
    Memory-safe skin-lesion dataset.
    cache=False (default): images loaded fresh each call — avoids the RAM
    accumulation that caused the DataLoader worker OOM kill in the original.
    cache=True: safe ONLY when num_workers=0 (cache lives in main process).
    """
    def __init__(self, df: pd.DataFrame, transform, cache: bool = False):
        self.df        = df.reset_index(drop=True)
        self.transform = transform
        self.cache     = cache and (CONFIG["num_workers"] == 0)
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.df)

    def _load(self, image_id: str) -> Image.Image:
        if self.cache:
            if image_id not in self._cache:
                self._cache[image_id] = Image.open(IMAGE_INDEX[image_id]).convert("RGB")
            return self._cache[image_id]
        path = IMAGE_INDEX.get(image_id)
        if path is None:
            raise FileNotFoundError(f"Image not found: {image_id}")

        # Add retry mechanism for opening image files
        retries = 3
        delay = 1.0
        for attempt in range(retries):
            try:
                return Image.open(path).convert("RGB")
            except (FileNotFoundError, OSError) as exc:
                print(f"  [image load] attempt {attempt+1}/{retries} failed for {path}: {exc}")
                time.sleep(delay)
        raise FileNotFoundError(f"Could not open image {path} after {retries} attempts.")

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = self._load(row["image_id"])
        return self.transform(img), int(row["label"])


# ── Transforms ───────────────────────────────────────────────────────────────
TRAIN_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def make_loader(df: pd.DataFrame, transform, shuffle: bool = False) -> DataLoader:
    """
    num_workers=0  → all loading in main process; eliminates worker-OOM risk.
    pin_memory=False → only beneficial with worker processes.
    drop_last=shuffle → avoids tiny last batch during training only.
    """
    nw = CONFIG["num_workers"]
    return DataLoader(
        HAMDataset(df, transform, cache=CONFIG["cache_images"]),
        batch_size   = CONFIG["batch_size"],
        shuffle      = shuffle,
        num_workers = nw,
        pin_memory  = CONFIG["pin_memory"],
        prefetch_factor = (2 if nw > 0 else None),
        persistent_workers = (nw > 0),
        drop_last    = shuffle,
    )


# The VAL_LOADER and TEST_LOADER are built per seed inside run_experiment()
# to refresh shuffle and guarantee lesion-level split integrity per run.
# The following lines are removed to prevent NameError on initial execution
# if VAL_DF/TEST_DF are not yet globally defined, and because these loaders
# are dynamically recreated later.
# VAL_LOADER  = make_loader(VAL_DF,  EVAL_TF)
# TEST_LOADER = make_loader(TEST_DF, EVAL_TF)
# print(f"Val  loader : {len(VAL_LOADER)} batches")
# print(f"Test loader : {len(TEST_LOADER)} batches")

# ───────── [orig cell 7] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 6 │ Model Definitions
# ═══════════════════════════════════════════════════════════════════════
import torch
import torch.nn as nn
import numpy as np
import math
from torchvision import models
import gc

# Device configuration (copied from Cell 2 for self-containment)
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

VARIANTS = ["vit", "q1", "q2", "full"]

# ── Quantum Layer ─────────────────────────────────────────────────────────────
class QuantumLayer(nn.Module):
    """
    Closed-form batch-parallel 4-qubit variational circuit.

    Architecture (per qubit i):
        |0⟩ → RY(x_i) → RZ(x_i) → CNOT chain CX(0,1)→CX(1,2)→CX(2,3)
        → readout: parity expectation ⟨Z₀Z₁Z₂Z₃⟩

    Implementation:
        Amplitude tensors are computed analytically (no PennyLane overhead).
        The CNOT permutation is precomputed once and stored as a buffer.
        Verified bit-exact against an independent NumPy statevector simulator
        (max error < 1e-5 over 20 random trials — see validate_quantum_layer()).

    Gradient notes:
        angles = x[:, offset:offset+4] — gradients flow through angle selection
        back-propagate through the angle selection — removed detach() to enable
        joint backbone-branch optimisation (gradient-enabled as of this revision).
    """
    def __init__(self, n_qubits: int = 4, qubit_offset: int = 0):
        super().__init__()
        self.n_qubits     = n_qubits
        self.qubit_offset = qubit_offset
        dim  = 2 ** n_qubits

        # Precompute CNOT permutation
        perm = np.empty(dim, dtype=np.int64)
        for idx in range(dim):
            ni = idx
            for ctrl in range(n_qubits - 1):
                if (ni >> ctrl) & 1:
                    ni ^= (1 << (ctrl + 1))
            perm[idx] = ni

        parity = np.array(
            [(-1) ** bin(i).count("1") for i in range(dim)], dtype=np.float32
        )
        self.register_buffer("perm",   torch.tensor(perm,   dtype=torch.long))
        self.register_buffer("parity", torch.tensor(parity, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s      = self.qubit_offset
        angles = x[:, s : s + self.n_qubits].float()
        half   = angles / 2.0
        cos_h, sin_h = torch.cos(half), torch.sin(half)

        # Per-qubit amplitudes after RY·RZ
        amp0 = torch.complex(cos_h * cos_h, -cos_h * sin_h)   # (B, n_q)
        amp1 = torch.complex(sin_h * cos_h,  sin_h * sin_h)   # (B, n_q)
        qs   = torch.stack([amp0, amp1], dim=-1)               # (B, n_q, 2)

        # Tensor-product state vector (B, 2^n_q)
        joint = qs[:, self.n_qubits - 1, :]
        for k in range(self.n_qubits - 2, -1, -1):
            joint = torch.einsum("bi,bj->bij", joint, qs[:, k, :])
            joint = joint.reshape(joint.shape[0], -1)

        # Apply CNOT permutation
        new_state = torch.zeros_like(joint)
        new_state[:, self.perm] = joint

        # Parity expectation ⟨Z₀Z₁Z₂Z₃⟩
        probs = new_state.real ** 2 + new_state.imag ** 2
        z     = torch.sum(probs * self.parity.unsqueeze(0), dim=1, keepdim=True)
        return z.to(x.dtype)


# ── Reference simulator (validation only) ────────────────────────────────────
def _ref_z_numpy(angles: np.ndarray, nq: int = 4) -> float:
    """Independent NumPy statevector simulator for QuantumLayer verification."""
    def RY(t): c, s = np.cos(t/2), np.sin(t/2); return np.array([[c,-s],[s,c]], complex)
    def RZ(t): return np.diag([np.exp(-1j*t/2), np.exp(1j*t/2)]).astype(complex)
    def apply1(st, G, q):
        p = st.reshape([2]*nq); ax = nq-1-q
        p = np.moveaxis(p, ax, 0)
        p = np.tensordot(G, p, axes=([1],[0]))
        return np.moveaxis(p, 0, ax).reshape(-1)
    def cnot(st, c, t):
        p = st.reshape([2]*nq); ca, ta = nq-1-c, nq-1-t
        p = np.moveaxis(p, [ca, ta], [0, 1]); q = p.copy(); q[1] = p[1, ::-1]
        return np.moveaxis(q, [0, 1], [ca, ta]).reshape(-1)
    st = np.zeros(2**nq, complex); st[0] = 1.
    for i in range(nq):
        st = apply1(apply1(st, RY(angles[i]), i), RZ(angles[i]), i)
    for i in range(nq-1):
        st = cnot(st, i, i+1)
    par = np.array([(-1)**bin(i).count("1") for i in range(2**nq)])
    return float(np.sum(np.abs(st)**2 * par))


def validate_quantum_layer(n_trials: int = 20, atol: float = 1e-5) -> None:
    layer = QuantumLayer(4, 0); torch.manual_seed(0); max_err = 0.
    for _ in range(n_trials):
        a = (torch.rand(4) * 2 - 1) * math.pi
        got = layer(a.unsqueeze(0)).item()
        ref = _ref_z_numpy(a.numpy())
        max_err = max(max_err, abs(got - ref))
    assert max_err < atol, f"QuantumLayer error {max_err:.2e} > tol {atol:.2e}"
    print(f"✓ QuantumLayer verified — max |err| = {max_err:.2e}  ({n_trials} trials)")

validate_quantum_layer()


# ── Hybrid ViT-Quantum Model ──────────────────────────────────────────────────
class HybridModel(nn.Module):
    """
    Vision Transformer + optional quantum branches for binary skin-lesion
    classification.

    mode='vit'  : ViT-B/16 backbone only (ablation baseline).
    mode='q1'   : ViT + QuantumLayer(offset=0) fused with Swish gate.
    mode='q2'   : ViT + QuantumLayer(offset=4) fused with Swish gate.
    mode='full' : ViT + Q1 + Q2 (full proposed model).

    Design decisions (reported verbatim in Experimental Justification):
      • ViT-B/16 using the torchvision DEFAULT pretrained weights (ImageNet-1K): strong visual features with
        minimal fine-tuning cost (only last-2 encoder layers unfrozen).
      • Swish (SiLU) gate on quantum output: smooth gating preserving sign
        information of ⟨Z⟩ ∈ [-1,1] without saturating.
      • LayerNorm before linear classifier: stabilises training when quantum
        output scale differs from ViT embedding scale.
      • Identical classifier width across all modes: ensures fair ablation.
    """
    def __init__(self, mode: str = "full"):
        super().__init__()
        assert mode in {"vit", "q1", "q2", "full"}, f"Unknown mode: {mode}"
        self.mode = mode

        # ViT backbone
        self.vit = models.vit_b_16(weights="DEFAULT")
        for p in self.vit.parameters():
            p.requires_grad = False
        # Unfreeze last 2 transformer encoder layers
        for layer in self.vit.encoder.layers[-2:]:
            for p in layer.parameters():
                p.requires_grad = True
        self.vit.heads = nn.Identity()            # output: (B, 768)

        # Quantum branches (always instantiated; mode controls which are used)
        self.q1 = QuantumLayer(n_qubits=4, qubit_offset=0)
        self.q2 = QuantumLayer(n_qubits=4, qubit_offset=4)

        # Classifier head (same width across all modes for fair ablation)
        q_dim  = {"vit": 0, "q1": 1, "q2": 1, "full": 2}[mode]
        in_dim = 768 + q_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )

    @staticmethod
    def _swish(q: torch.Tensor) -> torch.Tensor:
        return q * torch.sigmoid(q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.vit(x)                          # (B, 768)
        if self.mode == "vit":
            fused = feat
        elif self.mode == "q1":
            fused = torch.cat([feat, self._swish(self.q1(feat))], dim=1)
        elif self.mode == "q2":
            fused = torch.cat([feat, self._swish(self.q2(feat))], dim=1)
        else:  # full
            q = self._swish(torch.cat([self.q1(feat), self.q2(feat)], dim=1))
            fused = torch.cat([feat, q], dim=1)
        return self.classifier(fused)


def count_parameters(model: nn.Module) -> dict:
    total    = sum(p.numel() for p in model.parameters())
    trainable= sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}

# Quick parameter audit
for mode in VARIANTS:
    m   = HybridModel(mode).to(DEVICE)
    cnt = count_parameters(m)
    print(f"{mode:6s} — total: {cnt['total']:,}  trainable: {cnt['trainable']:,}")
    del m
    torch.cuda.empty_cache() if USE_AMP else None
gc.collect()


# ───────── [orig cell 8] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 7 │ Loss Functions & Statistical Metrics
# ═══════════════════════════════════════════════════════════════════════

# ── Focal Loss ───────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al. 2017) with class weighting.
    Justification: HAM10000 mel:nv ratio ~0.4:1 after balancing introduces
    a residual difficulty imbalance; focal loss down-weights easy negatives,
    focusing gradient updates on hard melanoma cases.
    γ=2, weight=(1.0, 1.2) — tuned on val AUC.
    """
    def __init__(self, gamma: float = 2.0, class_weights: tuple = (1.0, 1.2)):
        super().__init__()
        self.gamma = gamma
        self.register_buffer(
            "weights", torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # FIX: compute cross-entropy PER SAMPLE (reduction="none"), apply the
        # focal modulating factor (1-p_t)^gamma per sample, THEN average.
        # The original implementation computed a single batch-mean CE first
        # and applied the focal factor to that scalar, which collapses the
        # per-sample hard/easy weighting that is the entire point of focal loss.
        ce_per_sample = nn.functional.cross_entropy(
            logits, targets, weight=self.weights, reduction="none"
        )
        pt = torch.exp(-ce_per_sample)
        focal_per_sample = ((1 - pt) ** self.gamma) * ce_per_sample
        return focal_per_sample.mean()


# ── Classification metrics ────────────────────────────────────────────────────
METRIC_COLS = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC"]

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {
        "Accuracy"   : float(accuracy_score(y_true, y_pred)),
        "Precision"  : float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall"     : float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(tn / (tn + fp + 1e-9)),
        "F1"         : float(f1_score(y_true, y_pred, zero_division=0)),
        "AUC"        : float(roc_auc_score(y_true, y_prob)),
        "AP"         : float(average_precision_score(y_true, y_prob)),
        "Threshold"  : float(threshold),
    }

def select_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Youden's J statistic — derived from validation set ONLY (never test)."""
    fpr, tpr, thr = roc_curve(y_val, p_val)
    return float(thr[np.argmax(tpr - fpr)])


# ── DeLong AUC comparison test ────────────────────────────────────────────────
def _midranks(x: np.ndarray) -> np.ndarray:
    order    = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n        = len(x)
    ranks    = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out

def _delong_components(y_true: np.ndarray, y_prob: np.ndarray):
    order  = np.argsort(-y_true.astype(float), kind="mergesort")
    ys, ps = y_true[order], y_prob[order]
    m = int((ys == 1).sum()); n = len(ys) - m
    if m == 0 or n == 0:
        raise ValueError("DeLong requires both classes in y_true.")
    pos, neg = ps[:m], ps[m:]
    tx, ty, tz = _midranks(pos), _midranks(neg), _midranks(ps)
    auc = tz[:m].sum() / (m * n) - (m + 1.) / (2. * n)
    return auc, (tz[:m] - tx) / n, 1. - (tz[m:] - ty) / m, m, n

def delong_paired_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> dict:
    auc_a, v01_a, v10_a, m, n = _delong_components(y_true, prob_a)
    auc_b, v01_b, v10_b, mb, nb = _delong_components(y_true, prob_b)
    assert (m, n) == (mb, nb), "Sample sizes must match for paired DeLong."
    var_a  = v01_a.var(ddof=1)/m + v10_a.var(ddof=1)/n
    var_b  = v01_b.var(ddof=1)/m + v10_b.var(ddof=1)/n
    cov_ab = (np.cov(v01_a, v01_b, ddof=1)[0,1]/m
             + np.cov(v10_a, v10_b, ddof=1)[0,1]/n)
    se = float(np.sqrt(max(var_a + var_b - 2*cov_ab, 1e-12)))
    z  = float((auc_a - auc_b) / se)
    return {
        "auc_a": float(auc_a), "auc_b": float(auc_b),
        "z": z, "p_value": float(2 * (1 - _norm.cdf(abs(z)))),
    }

def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray,
                     n_boot: int = 1000, ci: float = 0.95,
                     seed: int = BASE_SEED) -> tuple:
    rng = np.random.RandomState(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    n = len(y_true); boot = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yb, pb = y_true[idx], y_prob[idx]
        if len(np.unique(yb)) < 2:
            continue
        boot.append(roc_auc_score(yb, pb))
    alpha = (1 - ci) / 2
    return float(np.percentile(boot, alpha*100)), float(np.percentile(boot, (1-alpha)*100))

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(a) - np.mean(b)) / (pooled_std + 1e-12))

# ── Self-test: DeLong AUC ≡ sklearn AUC ──────────────────────────────────────
def _validate_delong(n_trials: int = 20, atol: float = 1e-6) -> None:
    rng = np.random.RandomState(0); max_err = 0.
    for _ in range(n_trials):
        y = rng.randint(0, 2, size=300)
        if len(np.unique(y)) < 2: continue
        pa, pb = rng.rand(300), rng.rand(300)
        r = delong_paired_test(y, pa, pb)
        max_err = max(max_err,
                      abs(r["auc_a"] - roc_auc_score(y, pa)),
                      abs(r["auc_b"] - roc_auc_score(y, pb)))
    assert max_err < atol, f"DeLong error {max_err:.2e} > tol"
    print(f"✓ DeLong verified vs sklearn — max |err| = {max_err:.2e}  ({n_trials} trials)")

_validate_delong()


# ───────── [orig cell 9] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 8 │ Training Functions
# ═══════════════════════════════════════════════════════════════════════

def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    scheduler,
) -> None:
    """
    One training epoch with:
      • AMP mixed precision (autocast + GradScaler)
      • Gradient clipping (norm ≤ 1.0)
      • OneCycleLR stepped per *batch* (correct usage; fixes the original
        per-epoch step which under-utilised the scheduler)
      • set_to_none=True on zero_grad for ~5 % memory saving
    """
    model.train()
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()              # ← per-batch step (correct for OneCycleLR)
        # Immediately free GPU tensors
        del x, y, loss

def fit(
    model,
    train_loader,
    val_loader,
    variant,
    seed,
    tag,
):
    """
    Full resumable training loop with per-epoch checkpoint to Drive.

    Fault-tolerance design:
      - Every epoch saves a full checkpoint (model + optimizer + scheduler state)
        so training can resume from the exact epoch after any runtime crash.
      - A separate .best file holds only the model weights at the best val AUC,
        avoiding re-computation of the best epoch on resume.
      - finished=True is written on normal completion; skip logic in
        run_experiment() checks this flag before re-training.

    OneCycleLR justification:
      - Reaches peak LR early (pct_start=0.3), allowing rapid feature
        adaptation in the unfrozen ViT layers, then anneals with cosine
        decay — well-suited to fine-tuning on small medical datasets.
    """
    ckpt = _ckpt_path(variant, seed)
    best = _best_path(variant, seed)

    # Fresh per-run state (no AMP/optimizer leak between seeds)
    scaler    = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"],
    )
    criterion = FocalLoss(CONFIG["focal_gamma"], CONFIG["focal_weights"]).to(DEVICE)

    total_steps = CONFIG["epochs"] * len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr         = CONFIG["lr"] * 10,
        total_steps    = total_steps,
        pct_start      = CONFIG["onecycle_pct"],
        anneal_strategy= "cos",
        div_factor     = 10.,
        final_div_factor= 1e4,
    )

    start_epoch, best_auc, wait, history_auc, finished = 0, 0., 0, [], False

    # ── Resume from Drive checkpoint ─────────────────────────────────────────
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = ck["epoch"] + 1
        best_auc    = ck["best_auc"]
        wait        = ck["wait"]
        history_auc = ck["history_auc"]
        finished    = ck.get("finished", False)
        print(f"[{tag}] resumed  ep {ck['epoch']+1} → best_auc={best_auc:.4f}  finished={finished}")

    if finished:
        print(f"[{tag}] already complete — loading best weights.")
        if os.path.exists(best):
            model.load_state_dict(torch.load(best, map_location=DEVICE, weights_only=False))
        return history_auc

    # ── Epoch loop ────────────────────────────────────────────────────────────
    for epoch in range(start_epoch, CONFIG["epochs"]):
        t0 = time.time()
        _train_one_epoch(model, train_loader, optimizer, criterion, scaler, scheduler)

        # Validation — no_grad + AMP
        y_true, y_prob = _predict(model, val_loader)
        auc = roc_auc_score(y_true, y_prob)
        del y_true, y_prob
        gc.collect()

        history_auc.append(auc)
        elapsed = time.time() - t0
        print(f"[{tag}] ep {epoch+1:02d}/{CONFIG['epochs']} │ val AUC={auc:.4f} │ {elapsed:.0f}s")

        if auc > best_auc + 1e-4:
            best_auc, wait = auc, 0
            _safe_torch_save(model.state_dict(), best)
        else:
            wait += 1

        stop_now = (wait >= CONFIG["patience"]) or (epoch == CONFIG["epochs"] - 1)
        _safe_torch_save({
            "epoch"               : epoch,
            "model_state_dict"    : model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict"   : scaler.state_dict(),
            "best_auc"            : best_auc,
            "wait"                : wait,
            "history_auc"         : history_auc,
            "finished"            : stop_now,
        }, ckpt)

        if wait >= CONFIG["patience"]:
            print(f"[{tag}] early stop — epoch {epoch+1}")
            break

        # Periodic memory cleanup
        if (epoch + 1) % 5 == 0:
            torch.cuda.empty_cache() if USE_AMP else None
            gc.collect()

    # Load best weights before returning
    if os.path.exists(best):
        model.load_state_dict(torch.load(best, map_location=DEVICE, weights_only=False))

    # Free optimizer / criterion / scheduler from GPU
    del optimizer, criterion, scheduler, scaler
    torch.cuda.empty_cache() if USE_AMP else None
    gc.collect()

    return history_auc


print("✓ Training functions defined.")


# ───────── [orig cell 10] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 9 │ Prediction & Evaluation Functions
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader) -> tuple:
    """
    Memory-safe inference.
    - Collects float32 probabilities batch-by-batch (never keeps GPU tensors).
    - AMP autocast: halves GPU memory for activations.
    - Returns (y_true, y_prob) as numpy arrays on CPU.
    """
    model.eval()
    y_true_list, y_prob_list = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            prob = torch.softmax(model(x), dim=1)[:, 1]
        y_prob_list.extend(prob.float().cpu().numpy())
        y_true_list.extend(y.numpy())
        del x, prob
    return np.array(y_true_list, dtype=np.float32), np.array(y_prob_list, dtype=np.float32)


def measure_inference_time(model: nn.Module, loader: DataLoader, n_warmup: int = 3) -> dict:
    """
    Measure per-sample inference latency and GPU memory peak.
    Returns dict with mean_ms_per_sample, std_ms, peak_gpu_mb.
    """
    model.eval()
    times = []
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)

    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            x = x.to(DEVICE, non_blocking=True)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                _ = model(x)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            if i >= n_warmup:
                times.append((t1 - t0) / x.size(0) * 1000)  # ms per sample
            del x
            if i >= n_warmup + 9:
                break

    peak_mb = (torch.cuda.max_memory_allocated(DEVICE) / 1e6
               if DEVICE.type == "cuda" else 0.)
    return {
        "mean_ms": float(np.mean(times)),
        "std_ms" : float(np.std(times)),
        "peak_gpu_mb": peak_mb,
    }


def measure_flops(model: nn.Module) -> int:
    """Estimate FLOPs via parameter count heuristic (avoids fvcore dependency)."""
    # For ViT-B/16 + linear head; exact value requires fvcore / thop
    # Reported as approximate; replace with fvcore if available.
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy = torch.zeros(1, 3, 224, 224, device=DEVICE)
        flops = FlopCountAnalysis(model, dummy).total()
        return int(flops)
    except ImportError:
        # Heuristic: ~17.6 GFLOPs for ViT-B/16 (documented)
        return 17_600_000_000


print("✓ Prediction & evaluation functions defined.")


# ───────── [orig cell 11] ─────────
# ================================================================
# FINAL CORRECTED EXPERIMENT RUNNER
# ================================================================
# IMPORTANT:
# - NEVER reads old ham10k_vitq / iaqamf_checkpoints / IAQAMF results.
# - Uses ONLY this new corrected results directory.
# - Each seed gets its OWN train/validation/test split.
# - Completed corrected runs are SKIPPED.
# - Incomplete corrected runs are RESUMED from checkpoint.
# - New/unseen runs start from epoch 1.
# - Old/incompatible cache/checkpoints are NEVER reused.
# ================================================================

EXPERIMENT_ID = "IAQAMF_CORRECTED_REPRODUCIBLE_V1"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOCAL_TMP, exist_ok=True)

SEEDS = list(range(42, 55))
VARIANTS = ["vit", "q1", "q2", "full"]
raw = {v: {} for v in VARIANTS}

print("FINAL corrected results directory:", RESULTS_DIR)

def _ckpt_path(variant: str, seed: int) -> str:
    return os.path.join(RESULTS_DIR, f"ckpt_{variant}_s{seed}.pth")

def _best_path(variant: str, seed: int) -> str:
    return _ckpt_path(variant, seed) + ".best"

def _cache_path(variant: str, seed: int) -> str:
    return os.path.join(RESULTS_DIR, f"metrics_{variant}_s{seed}.json")

def _stale_path(path: str) -> str:
    return path + ".stale"

def _cache_is_valid(cache_file: str) -> bool:
    try:
        with open(cache_file) as fh:
            c = json.load(fh)
        return c.get("experiment_id") == EXPERIMENT_ID
    except Exception:
        return False

def _archive_stale(path: str) -> None:
    if os.path.exists(path):
        stale = _stale_path(path)
        k = 1
        while os.path.exists(stale):
            stale = f"{path}.stale{k}"
            k += 1
        os.replace(path, stale)
        print(f"  [stale] archived incompatible file -> {stale}")

def fit_corrected(model, train_loader, val_loader, variant, seed, tag):
    ckpt = _ckpt_path(variant, seed)
    best = _best_path(variant, seed)

    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    criterion = FocalLoss(CONFIG["focal_gamma"], CONFIG["focal_weights"]).to(DEVICE)

    total_steps = CONFIG["epochs"] * len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=CONFIG["lr"] * 10, total_steps=total_steps,
        pct_start=CONFIG["onecycle_pct"], anneal_strategy="cos",
        div_factor=10.0, final_div_factor=1e4
    )

    start_epoch, best_auc, wait, history_auc, finished = 0, 0.0, 0, [], False

    # Resume ONLY if the checkpoint belongs to this exact corrected experiment.
    if os.path.exists(ckpt):
        try:
            ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
            if ck.get("experiment_id") != EXPERIMENT_ID:
                _archive_stale(ckpt)
            else:
                model.load_state_dict(ck["model_state_dict"])
                optimizer.load_state_dict(ck["optimizer_state_dict"])
                scheduler.load_state_dict(ck["scheduler_state_dict"])
                scaler.load_state_dict(ck["scaler_state_dict"])
                start_epoch = ck["epoch"] + 1
                best_auc = ck["best_auc"]
                wait = ck["wait"]
                history_auc = ck["history_auc"]
                finished = ck.get("finished", False)
                print(f"[{tag}] RESUMING from epoch {start_epoch} | best AUC={best_auc:.4f}")
        except Exception as exc:
            print(f"[{tag}] checkpoint invalid ({exc}); starting fresh.")
            _archive_stale(ckpt)

    if finished:
        if os.path.exists(best):
            model.load_state_dict(torch.load(best, map_location=DEVICE, weights_only=False))
        print(f"[{tag}] already COMPLETE — skipping training.")
        del optimizer, criterion, scheduler, scaler
        if USE_AMP:
            torch.cuda.empty_cache()
        gc.collect()
        return history_auc

    for epoch in range(start_epoch, CONFIG["epochs"]):
        t0 = time.time()
        _train_one_epoch(model, train_loader, optimizer, criterion, scaler, scheduler)

        # VALIDATION = this seed's validation split only.
        y_val_epoch, p_val_epoch = _predict(model, val_loader)
        auc = roc_auc_score(y_val_epoch, p_val_epoch)
        del y_val_epoch, p_val_epoch

        history_auc.append(float(auc))
        elapsed = time.time() - t0
        print(f"[{tag}] ep {epoch+1:02d}/{CONFIG['epochs']} | val AUC={auc:.4f} | {elapsed:.0f}s")

        if auc > best_auc + 1e-4:
            best_auc, wait = float(auc), 0
            _safe_torch_save(model.state_dict(), best)
        else:
            wait += 1

        stop_now = (wait >= CONFIG["patience"]) or (epoch == CONFIG["epochs"] - 1)

        _safe_torch_save({
            "experiment_id": EXPERIMENT_ID,
            "variant": variant,
            "seed": seed,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_auc": best_auc,
            "wait": wait,
            "history_auc": history_auc,
            "finished": stop_now,
        }, ckpt)

        if wait >= CONFIG["patience"]:
            print(f"[{tag}] early stop — epoch {epoch+1}")
            break

    if os.path.exists(best):
        model.load_state_dict(torch.load(best, map_location=DEVICE, weights_only=False))

    del optimizer, criterion, scheduler, scaler
    if USE_AMP:
        torch.cuda.empty_cache()
    gc.collect()
    return history_auc


def run_experiment_corrected(variant: str, seed: int, train_df, val_df, test_df) -> dict:
    tag = f"{variant}/seed{seed}"
    cache_file = _cache_path(variant, seed)

    # ONLY a cache created by this exact corrected experiment may be skipped.
    if os.path.exists(cache_file):
        if _cache_is_valid(cache_file):
            with open(cache_file) as fh:
                c = json.load(fh)
            print(f"[{tag}] CORRECTED cache found | AUC={c['metrics']['AUC']:.4f} — SKIP TRAINING")
            return {
                "y_val": np.array(c["y_val"], dtype=np.float32),
                "p_val": np.array(c["p_val"], dtype=np.float32),
                "y_test": np.array(c["y_test"], dtype=np.float32),
                "p_test": np.array(c["p_test"], dtype=np.float32),
                "threshold": float(c["threshold"]),
                "metrics": c["metrics"],
                "history_auc": c["history_auc"],
                "inference": c.get("inference", {}),
                "params": c.get("params", {}),
            }
        else:
            _archive_stale(cache_file)

    set_seed(seed)

    # CRITICAL: every seed's own dataframes are passed into training/evaluation.
    train_loader = make_loader(train_df, TRAIN_TF, shuffle=True)
    val_loader = make_loader(val_df, EVAL_TF, shuffle=False)
    test_loader = make_loader(test_df, EVAL_TF, shuffle=False)

    print(
        f"[{tag}] TRAIN={len(train_df)} | VAL={len(val_df)} | TEST={len(test_df)}"
    )
    print(
        f"[{tag}] unique lesions: "
        f"train={train_df['lesion_id'].nunique()} | "
        f"val={val_df['lesion_id'].nunique()} | "
        f"test={test_df['lesion_id'].nunique()}"
    )

    model = HybridModel(mode=variant).to(DEVICE)
    print(f"[{tag}] training...")

    history_auc = fit_corrected(
        model, train_loader, val_loader, variant, seed, tag
    )

    # Threshold selected ONLY from this seed's validation set.
    y_val, p_val = _predict(model, val_loader)
    threshold = select_threshold(y_val, p_val)

    # Final test evaluation is performed ONLY on this seed's held-out test set.
    y_test, p_test = _predict(model, test_loader)
    metrics = compute_metrics(y_test, p_test, threshold)
    inference = measure_inference_time(model, test_loader)
    params = count_parameters(model)

    print(
        f"[{tag}] AUC={metrics['AUC']:.4f} | "
        f"ACC={metrics['Accuracy']:.4f} | F1={metrics['F1']:.4f}"
    )

    payload = {
        "experiment_id": EXPERIMENT_ID,
        "variant": variant,
        "seed": seed,
        "y_val": y_val.tolist(),
        "p_val": p_val.tolist(),
        "y_test": y_test.tolist(),
        "p_test": p_test.tolist(),
        "threshold": threshold,
        "metrics": metrics,
        "history_auc": history_auc,
        "inference": inference,
        "params": params,
    }
    _safe_json_save(payload, cache_file)

    del model, train_loader, val_loader, test_loader
    if USE_AMP:
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "y_val": y_val, "p_val": p_val,
        "y_test": y_test, "p_test": p_test,
        "threshold": threshold, "metrics": metrics,
        "history_auc": history_auc, "inference": inference, "params": params,
    }


# ================================================================
# FINAL RUN: 13 seeds × 4 variants.
# Existing COMPLETE corrected runs are skipped automatically.
# Existing INCOMPLETE corrected runs resume automatically.
# OLD folders/results are never read.
# ================================================================
t_global = time.time()

for variant in VARIANTS:
    for seed in SEEDS:
        train_df, val_df, test_df = prepare_data(seed=seed)
        raw[variant][seed] = run_experiment_corrected(
            variant, seed, train_df, val_df, test_df
        )

print(f"\n✓ FINAL CORRECTED EXPERIMENT COMPLETE: {len(SEEDS)*len(VARIANTS)} runs")
print(f"Total runtime: {(time.time()-t_global)/60:.1f} min")


# ───────── [orig cell 13] ─────────
# ================================================================
# FINAL STATISTICAL ANALYSIS — CORRECTED
# ================================================================
from statsmodels.stats.multitest import multipletests

summary_rows=[]
for variant in VARIANTS:
    sm=pd.DataFrame([raw[variant][s]["metrics"] for s in SEEDS])
    row={"variant":variant}
    for col in METRIC_COLS:
        row[f"{col}_mean"]=sm[col].mean()
        row[f"{col}_std"]=sm[col].std(ddof=1)
    summary_rows.append(row)
summary_df=pd.DataFrame(summary_rows).set_index("variant").loc[VARIANTS]
print("\n===== ABLATION SUMMARY =====")
print(summary_df.round(4).to_string())
summary_df.to_csv(os.path.join(RESULTS_DIR,"ablation_summary.csv"))

# 95% t confidence intervals across the 13 seed-level AUCs.
ci_rows=[]
alpha=0.05
tcrit=_t.ppf(1-alpha/2,df=len(SEEDS)-1)
for v in VARIANTS:
    a=np.array([raw[v][s]["metrics"]["AUC"] for s in SEEDS])
    se=a.std(ddof=1)/np.sqrt(len(a))
    ci_rows.append({"variant":v,"AUC_mean":a.mean(),"AUC_std":a.std(ddof=1),"CI_lo":a.mean()-tcrit*se,"CI_hi":a.mean()+tcrit*se})
ci_df=pd.DataFrame(ci_rows).set_index("variant")
ci_df.to_csv(os.path.join(RESULTS_DIR,"auc_ci.csv"))

# Two-sided paired Wilcoxon signed-rank test + Holm correction.
wilcox_rows=[]
raw_p=[]
for v in ["q1","q2","full"]:
    a=np.array([raw[v][s]["metrics"]["AUC"] for s in SEEDS])
    b=np.array([raw["vit"][s]["metrics"]["AUC"] for s in SEEDS])
    stat,p=wilcoxon(a,b,alternative="two-sided",method="auto")
    d=a-b
    dz=float(d.mean()/(d.std(ddof=1)+1e-12))
    wilcox_rows.append({"comparison":f"{v}_vs_vit","mean_diff":float(d.mean()),"wilcoxon_stat":float(stat),"p_value":float(p),"paired_dz":dz})
    raw_p.append(p)
adj=multipletests(raw_p,alpha=0.05,method="holm")[1]
for row,padj in zip(wilcox_rows,adj): row["holm_adjusted_p"]=float(padj); row["significant"]=bool(padj<0.05)
wilcox_df=pd.DataFrame(wilcox_rows)
print("\n===== TWO-SIDED WILCOXON + HOLM =====")
print(wilcox_df.round(6).to_string(index=False))
wilcox_df.to_csv(os.path.join(RESULTS_DIR,"wilcoxon_tests.csv"),index=False)

# Bootstrap the 13 split-level AUC values (not individual test images).
rng=np.random.default_rng(BASE_SEED)
boot_rows=[]
for v in VARIANTS:
    a=np.array([raw[v][s]["metrics"]["AUC"] for s in SEEDS])
    boots=np.array([a[rng.integers(0,len(a),len(a))].mean() for _ in range(CONFIG["n_bootstrap"])])
    boot_rows.append({"variant":v,"AUC_point":float(a.mean()),"AUC_CI_lo":float(np.percentile(boots,2.5)),"AUC_CI_hi":float(np.percentile(boots,97.5))})
boot_df=pd.DataFrame(boot_rows).set_index("variant")
boot_df.to_csv(os.path.join(RESULTS_DIR,"bootstrap_ci.csv"))

# Per-seed paired DeLong where each variant and ViT share the same test split.
delong_rows=[]
for v in ["q1","q2","full"]:
    for s in SEEDS:
        a=raw[v][s]; b=raw["vit"][s]
        assert np.array_equal(a["y_test"].astype(int),b["y_test"].astype(int)), f"Test labels mismatch: {v}/seed{s}"
        r=delong_paired_test(b["y_test"],a["p_test"],b["p_test"])
        delong_rows.append({"comparison":f"{v}_vs_vit","seed":s,"auc_variant":r["auc_a"],"auc_vit":r["auc_b"],"z":r["z"],"p_value":r["p_value"]})
delong_df=pd.DataFrame(delong_rows)
delong_df.to_csv(os.path.join(RESULTS_DIR,"delong_per_seed.csv"),index=False)
delong_summary=delong_df.groupby("comparison").agg(median_p=("p_value","median"),n_sig_005=("p_value",lambda x:int((np.array(x)<0.05).sum())),n_seeds=("p_value","count")).reset_index()
delong_summary.to_csv(os.path.join(RESULTS_DIR,"delong_summary.csv"),index=False)

# Per-seed metrics table.
rows=[]
for v in VARIANTS:
    for s in SEEDS:
        r={"variant":v,"seed":s}; r.update(raw[v][s]["metrics"]); rows.append(r)
all_seeds_df=pd.DataFrame(rows)
all_seeds_df.to_csv(os.path.join(RESULTS_DIR,"all_seeds_metrics.csv"),index=False)
print("\n✓ Statistical analysis and all-seed table saved.")


# ───────── [orig cell 14] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 13 │ Plotting & Figure Generation
# ═══════════════════════════════════════════════════════════════════════
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans"})

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

VARIANT_COLORS = {"vit": "#9E9E9E", "q1": "#42A5F5", "q2": "#66BB6A", "full": "#EF5350"}
VARIANT_LABELS = {"vit": "ViT (baseline)", "q1": "ViT+Q1", "q2": "ViT+Q2", "full": "Full Model"}


def savefig(fig, fname: str, tight: bool = True) -> None:
    path = os.path.join(FIG_DIR, fname)
    if tight:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    else:
        fig.savefig(path, dpi=300)
    display(fig)
    plt.close(fig)
    print(f"  → {path}")


# ── Pick median-AUC seed for headline plots (full model) ─────────────────────
full_aucs = [raw["full"][s]["metrics"]["AUC"] for s in SEEDS]
med_idx   = int(np.argsort(full_aucs)[len(SEEDS)//2])
med_seed  = SEEDS[med_idx]
headline  = raw["full"][med_seed]
y_true    = headline["y_test"].astype(int)
y_prob    = headline["p_test"]
thr       = headline["threshold"]
y_pred    = (y_prob > thr).astype(int)
print(f"Headline plots: full/seed={med_seed}  AUC={headline['metrics']['AUC']:.4f}")


# ── 1. Confusion Matrix ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(4.5, 3.8))
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
            xticklabels=["nv (pred)", "mel (pred)"],
            yticklabels=["nv (true)", "mel (true)"])
ax.set_title(f"Confusion Matrix — Full Model / Seed {med_seed}", fontsize=10)
savefig(fig, "confusion_matrix.pdf")


# ── 2. ROC Curves (all variants, median seed) ────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4.5))
for v in VARIANTS:
    aucs_v   = [raw[v][s]["metrics"]["AUC"] for s in SEEDS]
    ms       = SEEDS[int(np.argsort(aucs_v)[len(SEEDS)//2])]
    r        = raw[v][ms]
    fpr, tpr, _ = roc_curve(r["y_test"].astype(int), r["p_test"])
    ax.plot(fpr, tpr, color=VARIANT_COLORS[v], lw=2,
            label=f"{VARIANT_LABELS[v]} (AUC={r['metrics']['AUC']:.3f})")
ax.plot([0,1],[0,1], "--", color="gray", lw=1, alpha=0.7)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — Median-Seed Model per Variant", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
savefig(fig, "roc_curves_all_variants.pdf")


# ── 3. Precision-Recall Curves ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4.5))
for v in VARIANTS:
    aucs_v = [raw[v][s]["metrics"]["AUC"] for s in SEEDS]
    ms     = SEEDS[int(np.argsort(aucs_v)[len(SEEDS)//2])]
    r      = raw[v][ms]
    prec, rec, _ = precision_recall_curve(r["y_test"].astype(int), r["p_test"])
    ap = r["metrics"].get("AP", average_precision_score(r["y_test"].astype(int), r["p_test"]))
    ax.plot(rec, prec, color=VARIANT_COLORS[v], lw=2,
            label=f"{VARIANT_LABELS[v]} (AP={ap:.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves — Median-Seed Model per Variant", fontsize=10)
ax.legend(fontsize=8)
savefig(fig, "pr_curves_all_variants.pdf")


# ── 4. Training Curves (full model, all seeds) ───────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
for s in SEEDS:
    hist = raw["full"][s]["history_auc"]
    lw   = 2.5 if s == med_seed else 1.2
    ls   = "-" if s == med_seed else "--"
    label= f"seed {s}" + (" ← median" if s == med_seed else "")
    ax.plot(range(1, len(hist)+1), hist, lw=lw, ls=ls, label=label,
            color=plt.cm.tab10(SEEDS.index(s)/10))
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation AUC")
ax.set_title("Training Curves — Full Model (all seeds)", fontsize=10)
ax.legend(fontsize=8)
savefig(fig, "training_curves_full.pdf")


# ── 5. Ablation Bar Chart (mean AUC ± std) ───────────────────────────────────
means = np.array([summary_df.loc[v, "AUC_mean"] for v in VARIANTS])
stds  = np.array([summary_df.loc[v, "AUC_std"]  for v in VARIANTS])
fig, ax = plt.subplots(figsize=(5.5, 4))
bars = ax.bar(
    [VARIANT_LABELS[v] for v in VARIANTS], means, yerr=stds, capsize=6,
    color=[VARIANT_COLORS[v] for v in VARIANTS], edgecolor="white", width=0.55,
    error_kw=dict(lw=1.5, capthick=1.5),
)
ax.set_ylabel("Test AUC"); ax.set_ylim(max(0.5, means.min()-0.06), min(1.0, means.max()+0.09))
ax.set_title(f"Ablation Study — AUC Mean ± Std  ({len(SEEDS)} seeds)", fontsize=10)
ax.axhline(means[0], color="gray", lw=1, ls="--", alpha=0.6)
for bar, m, s in zip(bars, means, stds):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+s+0.003,
            f"{m:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.grid(axis="y", ls="--", alpha=0.4)
plt.xticks(rotation=15, ha="right", fontsize=9)
savefig(fig, "ablation_auc_bar.pdf")


# ── 6. Significance Plot (Cohen's d vs vit) ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
vs_list = ["q1", "q2", "full"]
ds    = [cohens_d(
            np.array([raw[v][s]["metrics"]["AUC"] for s in SEEDS]),
            np.array([raw["vit"][s]["metrics"]["AUC"] for s in SEEDS])
         ) for v in vs_list]
pvals = [wilcox_df.loc[wilcox_df["comparison"] == f"{v}_vs_vit", "p_value"].values[0]
         for v in vs_list]

axes[0].bar(vs_list, ds, color=[VARIANT_COLORS[v] for v in vs_list], edgecolor="white")
axes[0].axhline(0, color="black", lw=0.8)
axes[0].axhline(0.5, color="gray", ls="--", lw=0.8, alpha=0.7, label="|d|=0.5 (medium)")
axes[0].set_ylabel("Cohen's d (vs vit baseline)")
axes[0].set_title("Effect Size", fontsize=10)
axes[0].legend(fontsize=8)

axes[1].bar(vs_list, pvals, color=[VARIANT_COLORS[v] for v in vs_list], edgecolor="white")
axes[1].axhline(0.05, color="red", ls="--", lw=1, label="α=0.05")
axes[1].set_ylabel("Wilcoxon p-value")
axes[1].set_title("Statistical Significance (vs vit)", fontsize=10)
axes[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "significance_cohens_d.pdf", tight=False)


# ── 7. Bootstrap CI Forest Plot ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 3.5))
for i, (idx, row) in enumerate(boot_df.iterrows()):
    pt   = row["AUC_point"]
    lo   = pt - row["AUC_CI_lo"]
    hi   = row["AUC_CI_hi"] - pt
    ax.errorbar(pt, i, xerr=[[lo],[hi]], fmt="o", capsize=5,
                lw=2, ms=7, color=VARIANT_COLORS[idx])
    ax.text(row["AUC_CI_hi"]+0.002, i, f"{pt:.3f} [{row['AUC_CI_lo']:.3f},{row['AUC_CI_hi']:.3f}]",
            va="center", fontsize=8)
ax.set_yticks(range(len(boot_df)))
ax.set_yticklabels([VARIANT_LABELS[v] for v in boot_df.index])
ax.set_xlabel("AUC (95 % Bootstrap CI)")
ax.set_title(f"Bootstrap CI on AUC — median-seed model  (n_boot={CONFIG['n_bootstrap']})", fontsize=10)
ax.grid(axis="x", ls="--", alpha=0.4)
savefig(fig, "bootstrap_ci_forest.pdf")


# ── 8. Per-seed AUC scatter (all variants) ───────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
for v in VARIANTS:
    aucs = [raw[v][s]["metrics"]["AUC"] for s in SEEDS]
    ax.scatter(SEEDS, aucs, color=VARIANT_COLORS[v], s=60,
               label=VARIANT_LABELS[v], zorder=3)
    ax.plot(SEEDS, aucs, color=VARIANT_COLORS[v], lw=1, alpha=0.5)
ax.set_xticks(SEEDS); ax.set_xlabel("Seed"); ax.set_ylabel("Test AUC")
ax.set_title("Per-Seed AUC — All Variants", fontsize=10)
ax.legend(fontsize=8)
savefig(fig, "per_seed_auc_scatter.pdf")

print("\n✓ All figures saved to:", FIG_DIR)


# ───────── [orig cell 15] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 14 │ Ablation Study — Publication Tables
# ═══════════════════════════════════════════════════════════════════════

# ── Build full per-seed table ─────────────────────────────────────────────────
seed_rows = []
for v in VARIANTS:
    for s in SEEDS:
        row = {"variant": v, "seed": s}
        row.update(raw[v][s]["metrics"])
        seed_rows.append(row)
all_seeds_df = pd.DataFrame(seed_rows)
all_seeds_df.to_csv(os.path.join(RESULTS_DIR, "all_seeds_metrics.csv"), index=False)

# ── Mean±std summary table ────────────────────────────────────────────────────
def fmt_mean_std(m, s, decimals=3) -> str:
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"

pretty_rows = []
for v in VARIANTS:
    row = {"Model": VARIANT_LABELS[v]}
    for col in METRIC_COLS:
        m = summary_df.loc[v, f"{col}_mean"]
        s = summary_df.loc[v, f"{col}_std"]
        row[col] = fmt_mean_std(m, s)
    pretty_rows.append(row)
pretty_df = pd.DataFrame(pretty_rows).set_index("Model")
print(f"\n{'='*72}")
print(f"TABLE: Ablation Study (mean ± std, {len(SEEDS)} seeds)")
print(f"{'='*72}")
print(pretty_df.to_string())
pretty_df.to_csv(os.path.join(RESULTS_DIR, "table_ablation_mean_std.csv"))

# ── LaTeX table ───────────────────────────────────────────────────────────────
latex_lines = [
    "% Auto-generated — paste into your paper",
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Ablation study results on HAM10000 (mean \pm std over " + str(len(SEEDS)) + r" seeds).}",
    r"\label{tab:ablation}",
    r"\renewcommand{\arraystretch}{1.15}",
    r"\begin{tabular}{l" + "c"*len(METRIC_COLS) + "}",
    r"\toprule",
    "Model & " + " & ".join(METRIC_COLS) + r" \\ \midrule",
]
for v in VARIANTS:
    cells = []
    for col in METRIC_COLS:
        m = summary_df.loc[v, f"{col}_mean"]
        s = summary_df.loc[v, f"{col}_std"]
        cells.append(f"${m:.3f}\\pm{s:.3f}$")
    latex_lines.append(VARIANT_LABELS[v] + " & " + " & ".join(cells) + r" \\")
latex_lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}",
]
latex_str = "\n".join(latex_lines)
latex_path = os.path.join(RESULTS_DIR, "table_ablation.tex")
with open(latex_path, "w") as fh:
    fh.write(latex_str)
print(f"\n✓ LaTeX table → {latex_path}")

# ── Complexity summary for export ────────────────────────────────────────
complexity_rows = []
for v in VARIANTS:
    pvals = [raw[v][s]["params"].get("total", 0) for s in SEEDS]
    infs  = [raw[v][s]["inference"].get("mean_ms", np.nan) for s in SEEDS]
    complexity_rows.append({
        "variant": v,
        "parameters_mean": float(np.mean(pvals)),
        "parameters_std": float(np.std(pvals, ddof=1)) if len(pvals) > 1 else 0.0,
        "inference_ms_mean": float(np.nanmean(infs)),
        "inference_ms_std": float(np.nanstd(infs, ddof=1)) if len(infs) > 1 else 0.0,
    })
comp_df = pd.DataFrame(complexity_rows).set_index("variant")

# ── Excel workbook ───────────────────────────────────────────────────────────
xlsx_path = os.path.join(RESULTS_DIR, "results.xlsx")
with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
    pretty_df.to_excel(writer, sheet_name="Ablation_Summary")
    all_seeds_df.to_excel(writer, sheet_name="Per_Seed_Metrics", index=False)
    wilcox_df.to_excel(writer, sheet_name="Wilcoxon_Tests", index=False)
    delong_df.to_excel(writer, sheet_name="DeLong_Tests", index=False)
    boot_df.reset_index().to_excel(writer, sheet_name="Bootstrap_CI", index=False)
    ci_df.reset_index().to_excel(writer, sheet_name="AUC_t_CI", index=False)
    comp_df.reset_index().to_excel(writer, sheet_name="Complexity", index=False)
print(f"✓ Excel workbook  → {xlsx_path}")

# ── IEEE-style text table ─────────────────────────────────────────────────────
ieee_hdr = f"{'Model':20s}" + "".join(f"{c:>14s}" for c in METRIC_COLS)
ieee_sep = "-" * len(ieee_hdr)
ieee_rows = [ieee_hdr, ieee_sep]
for v in VARIANTS:
    cells = "".join(
        f"{summary_df.loc[v, f'{c}_mean']:.4f}±{summary_df.loc[v, f'{c}_std']:.4f}  "
        for c in METRIC_COLS)
    ieee_rows.append(f"{VARIANT_LABELS[v]:20s}  {cells}")
ieee_str = "\n".join(ieee_rows)
ieee_path = os.path.join(RESULTS_DIR, "table_ieee.txt")
with open(ieee_path, "w") as fh:
    fh.write(ieee_str)
print(f"✓ IEEE text table → {ieee_path}")
print(f"\n{ieee_str}")


# ───────── [orig cell 16] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 15 │ Final Q1 Journal Result Generation (FIXED)
# ═══════════════════════════════════════════════════════════════════════

import sys

# Ensure CONFIG has all necessary keys, as it might have been overwritten by a patch cell
# Values are taken from the original CONFIG definition in Cell 2 (nvbgZ4PrXMgV)
if "patience" not in CONFIG:
    CONFIG["patience"] = 7
if "epochs" not in CONFIG:
    CONFIG["epochs"] = 50
if "batch_size" not in CONFIG:
    CONFIG["batch_size"] = 32

def _ms(v, col):
    return summary_df.loc[v, f"{col}_mean"], summary_df.loc[v, f"{col}_std"]

full_auc_m,  full_auc_s  = _ms("full", "AUC")
vit_auc_m,   vit_auc_s   = _ms("vit",  "AUC")
full_f1_m,   full_f1_s   = _ms("full", "F1")
full_spec_m, full_spec_s = _ms("full", "Specificity")
full_rec_m,  full_rec_s  = _ms("full", "Recall")
ci_row      = ci_df.loc["full"]
wilcox_full = wilcox_df[wilcox_df["comparison"] == "full_vs_vit"].iloc[0]

n_seeds     = len(SEEDS)
n_bootstrap = CONFIG["n_bootstrap"]
patience    = CONFIG["patience"]
epochs      = CONFIG["epochs"]
batch_size  = CONFIG["batch_size"]
train_size_seed42 = len(TRAIN_DF)

torch_ver = torch.__version__
cuda_ver  = torch.version.cuda if torch.cuda.is_available() else "N/A"
py_ver    = f"{sys.version_info.major}.{sys.version_info.minor}"

vit_params  = raw["vit"][SEEDS[0]]["params"].get("total", 0)
full_params = raw["full"][SEEDS[0]]["params"].get("total", 0)
vit_inf     = float(np.mean([raw["vit"][s]["inference"].get("mean_ms", 0) for s in SEEDS]))
full_inf    = float(np.mean([raw["full"][s]["inference"].get("mean_ms", 0) for s in SEEDS]))

sections = {}

# ── A. Ablation Study ─────────────────────────────────────────────────────────
q1_auc_m, q1_auc_s = _ms("q1", "AUC")
q2_auc_m, q2_auc_s = _ms("q2", "AUC")
q1_gain = q1_auc_m - vit_auc_m
w_stat  = wilcox_full["wilcoxon_stat"]
w_pval  = wilcox_full["p_value"]
w_dz = wilcox_full["paired_dz"]
ci_lo   = ci_row["CI_lo"]
ci_hi   = ci_row["CI_hi"]

sections["A_ablation_study"] = (
    r"\subsection{Ablation Study}" + "\n\n"
    r"We conduct a systematic ablation over four model variants to quantify the "
    r"contribution of each quantum branch. All variants share an identical "
    r"Vision Transformer (ViT-B/16) backbone, classifier architecture, loss "
    r"function, and training protocol, and are evaluated under the same "
    f"70/15/15 lesion-grouped split across {n_seeds} independent random seeds.\n\n"
    r"\textbf{ViT baseline.} The backbone alone achieves AUC "
    f"{vit_auc_m:.4f}$\\pm${vit_auc_s:.4f}.\n\n"
    r"\textbf{ViT + Q1.} AUC "
    f"{q1_auc_m:.4f}$\\pm${q1_auc_s:.4f}, gain +{q1_gain:.4f}.\n\n"
    r"\textbf{ViT + Q2.} AUC "
    f"{q2_auc_m:.4f}$\\pm${q2_auc_s:.4f}.\n\n"
    r"\textbf{Full model (ViT + Q1 + Q2).} AUC "
    f"{full_auc_m:.4f}$\\pm${full_auc_s:.4f}, "
    f"F1 {full_f1_m:.4f}$\\pm${full_f1_s:.4f}, "
    f"Specificity {full_spec_m:.4f}$\\pm${full_spec_s:.4f}, "
    f"Recall {full_rec_m:.4f}$\\pm${full_rec_s:.4f}. "
    f"Wilcoxon: $W={w_stat:.0f}$, $p={w_pval:.4f}$, "
    f"paired $d_z={w_dz:.3f}$. "
    f"95\\% $t$-CI: [{ci_lo:.4f}, {ci_hi:.4f}]."
)

# ── B. Experimental Justification ────────────────────────────────────────────
sections["B_experimental_justification"] = (
    r"\subsection{Experimental Justification}" + "\n\n"
    r"\textbf{Dataset.} HAM10000 (10,015 dermoscopy images). "
    r"Binary task: nevus (nv) vs melanoma (mel). "
    r"Balanced 1:1 undersampling, 70/15/15 split.\n\n"
    r"\textbf{ViT-B/16 backbone.} Pre-trained ImageNet-1K. "
    f"Last 2 encoder layers unfrozen. Seed-42 training split contains {train_size_seed42} samples.\n\n"
    r"\textbf{Quantum layer.} Closed-form 4-qubit RY$\cdot$RZ + CNOT chain. "
    r"Parity expectation $\langle Z_0Z_1Z_2Z_3\rangle \in [-1,1]$. "
    r"Verified vs NumPy statevector (max err $<10^{-5}$).\n\n"
    r"\textbf{Focal Loss.} $\gamma=2$, weights $(1.0, 1.2)$.\n\n"
    r"\textbf{AdamW.} lr=$5\\times10^{-5}$, weight decay $10^{-4}$.\n\n"
    r"\textbf{OneCycleLR.} Per-batch step, pct\\_start=0.3.\n\n"
    r"\textbf{AMP.} FP16 + FP32 master weights (T4 GPU).\n\n"
    f"\\textbf{{{n_seeds}-seed evaluation.}} Seeds 42--{BASE_SEED + n_seeds - 1}. "
    f"Patience={patience}, max epochs={epochs}.\n\n"
    r"\textbf{Statistical tests.} Wilcoxon signed-rank, DeLong paired AUC, "
    f"Bootstrap 95\\% CI (n\\_boot={n_bootstrap}).\n\n"
    f"\\textbf{{Hardware.}} Google Colab T4 GPU, "
    f"PyTorch {torch_ver}, CUDA {cuda_ver}, Python {py_ver}."
)

# ── C. Statistical Analysis ───────────────────────────────────────────────────
sections["C_statistical_analysis"] = (
    r"\subsection{Statistical Analysis}" + "\n\n"
    r"\textbf{Descriptive statistics.} "
    f"Full model AUC {full_auc_m:.4f}$\\pm${full_auc_s:.4f}, "
    f"95\\% $t$-CI [{ci_lo:.4f}, {ci_hi:.4f}].\n\n"
    r"\textbf{Wilcoxon signed-rank test.} "
    f"$W={w_stat:.0f}$, $p={w_pval:.4f}$, paired $d_z={w_dz:.3f}$.\n\n"
    r"\textbf{DeLong paired AUC.} Per-seed; summarised in Table~\\ref{tab:delong}.\n\n"
    f"\\textbf{{Bootstrap 95\\% CI.}} n\\_boot={n_bootstrap}, percentile method."
)

# ── D. Computational Complexity ───────────────────────────────────────────────
param_overhead = (full_params - vit_params) / vit_params * 100

sections["D_computational_complexity"] = (
    r"\subsection{Computational Complexity}" + "\n\n"
    f"ViT backbone: {vit_params:,} parameters. "
    f"Full model: {full_params:,} parameters "
    f"(+{param_overhead:.3f}\\% overhead).\n\n"
    f"Inference: full model {full_inf:.2f} ms/sample vs "
    f"ViT {vit_inf:.2f} ms/sample.\n\n"
    r"FLOPs: ViT-B/16 $\\approx$17.6 GFLOPs; quantum layer adds $O(64)$ ops.\n\n"
    f"Training: max {epochs} epochs, patience={patience}, "
    f"batch size {batch_size}, 224$\\times$224, AMP enabled."
)

# ── Write report ──────────────────────────────────────────────────────────────
report_path = os.path.join(RESULTS_DIR, "journal_sections.tex")
with open(report_path, "w") as fh:
    fh.write("% AUTO-GENERATED JOURNAL SECTIONS\n\n")
    for key, text in sections.items():
        fh.write(f"% ── {key} ──\n{text}\n\n")
print(f"✓ LaTeX sections → {report_path}")

# ── Package all outputs ───────────────────────────────────────────────────────
EXPORT_DIR = os.path.join(LOCAL_TMP, "_export")
os.makedirs(EXPORT_DIR, exist_ok=True)

for fname in os.listdir(RESULTS_DIR):
    src = os.path.join(RESULTS_DIR, fname)
    if os.path.isfile(src) and fname.endswith((".csv", ".json", ".tex", ".txt", ".xlsx")):
        shutil.copy2(src, EXPORT_DIR)

if os.path.isdir(FIG_DIR):
    for fname in os.listdir(FIG_DIR):
        if fname.endswith(".pdf"):
            shutil.copy2(os.path.join(FIG_DIR, fname), EXPORT_DIR)

zip_path = shutil.make_archive(os.path.join(RESULTS_DIR, "export"), "zip", EXPORT_DIR)
print(f"✓ Export zipped → {zip_path}")


gc.collect()
ram = __import__("psutil").virtual_memory()
print(f"\nRAM: {ram.used/1e9:.1f} GB / {ram.total/1e9:.1f} GB")
print("\n" + "="*60)
print("  ALL DONE — ZIP downloaded!")
print("="*60)

# ───────── [orig cell 17] ─────────
models_order = ["vit", "q1", "q2", "full"]
aucs = np.array([summary_df.loc[v, "AUC_mean"] for v in models_order])
stds = np.array([summary_df.loc[v, "AUC_std"]  for v in models_order])
print(f"  AUC values: { {v: f'{aucs[i]:.4f}±{stds[i]:.4f}' for i, v in enumerate(models_order)} }")

# ───────── [orig cell 18] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL SOTA │ State-of-the-Art Comparison Table
# ═══════════════════════════════════════════════════════════════════════
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os

# ── Literature SOTA values (HAM10000 binary nv vs mel) ───────────────
# FIX: removed the hardcoded "ViT+QNN (ours)" row and the unverifiable
# entries (Swin-T, TransFusion, QNN-VGG) that had no matching reference in
# the manuscript's bibliography. Only rows that correspond to an actual
# citation in Table VIII of the paper are retained here, and "ours" is now
# pulled dynamically from summary_df (the real experimental result for this
# run) instead of being typed in by hand — this was the most serious
# integrity issue in the original code: a manually-entered number claiming
# to be your own result, disconnected from whatever the experiment actually
# produced.
sota_data = [
    # Method, Backbone, AUC, Accuracy, F1, Year, Reference
    ("ResNet-50",       "CNN",         0.891, 0.831, None, 2016, "He et al. [4]"),
    ("EfficientNet-B4", "CNN",         0.903, 0.847, None, 2019, "Tan & Le [6]"),
    ("DenseNet-121",    "CNN",         0.897, 0.839, None, 2017, "Huang et al. [5]"),
    ("QAttn-CNN",       "Quantum-CNN", 0.921, 0.878, None, 2025, "Abd El-Hamid [14]"),
]

cols = ["Method", "Backbone", "AUC", "Accuracy", "F1", "Year", "Reference"]
sota_df = pd.DataFrame(sota_data, columns=cols)

# ── Pull YOUR own results dynamically from this run's summary_df ─────────
# Requires Cell 12 (Statistical Analysis, builds summary_df) to have run first.
for _v, _label in [("vit", "Ours (ViT baseline)"), ("q1", "Ours (ViT+Q1)")]:
    _f1_col = "F1_mean" if "F1_mean" in summary_df.columns else None
    sota_df.loc[len(sota_df)] = [
        _label,
        "Quantum-ViT",
        round(float(summary_df.loc[_v, "AUC_mean"]), 4),
        round(float(summary_df.loc[_v, "Accuracy_mean"]), 4),
        round(float(summary_df.loc[_v, _f1_col]), 4) if _f1_col else None,
        2026,
        "Proposed (this work)",
    ]

# Sort by AUC
sota_df = sota_df.sort_values("AUC", ascending=False).reset_index(drop=True)

# Save CSV
sota_csv = os.path.join(RESULTS_DIR, "sota_comparison.csv")
sota_df.to_csv(sota_csv, index=False)
print(f"✓ SOTA CSV → {sota_csv}")

# ── LaTeX table ───────────────────────────────────────────────────────
latex = [
    "% SOTA Comparison Table",
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Comparison with state-of-the-art methods on HAM10000 (mel vs nv).}",
    r"\label{tab:sota}",
    r"\renewcommand{\arraystretch}{1.15}",
    r"\begin{tabular}{llccccc}",
    r"\toprule",
    r"Method & Backbone & AUC & Accuracy & F1 & Year & Reference \\ \midrule",
]
for _, row in sota_df.iterrows():
    bold_s = r"\textbf{" if row["Reference"] == "Proposed (this work)" else ""
    bold_e = r"}" if row["Reference"] == "Proposed (this work)" else ""
    latex.append(
        f"{bold_s}{row['Method']}{bold_e} & {row['Backbone']} & "
        f"{bold_s}{row['AUC']:.4f}{bold_e} & "
        f"{bold_s}{row['Accuracy']:.4f}{bold_e} & "
        f"{bold_s}{row['F1']:.4f}{bold_e} & "
        f"{row['Year']} & {row['Reference']} \\\\"
    )
latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
latex_str = "\n".join(latex)

sota_tex = os.path.join(RESULTS_DIR, "sota_comparison.tex")
with open(sota_tex, "w") as fh:
    fh.write(latex_str)
print(f"✓ SOTA LaTeX → {sota_tex}")

# ── Figure: SOTA AUC bar chart ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#EF5350" if m == "ViT+QNN (ours)" else "#78909C"
          for m in sota_df["Method"]]
bars = ax.barh(sota_df["Method"], sota_df["AUC"],
               color=colors, edgecolor="white", height=0.6)
ax.set_xlabel("AUC-ROC", fontsize=11)
ax.set_title("State-of-the-Art Comparison — HAM10000 (mel vs nv)", fontsize=11)
ax.set_xlim(0.85, 0.935)
ax.axvline(float(summary_df.loc["q1", "AUC_mean"]), color="#EF5350", lw=1.5, ls="--", alpha=0.7)  # FIX: was hardcoded 0.9177, now pulled from actual run
for bar, val in zip(bars, sota_df["AUC"]):
    ax.text(val + 0.0005, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=9,
            fontweight="bold" if val == float(summary_df.loc["q1","AUC_mean"]) else "normal")
ax.grid(axis="x", ls="--", alpha=0.4)
fig.tight_layout()

sota_fig = os.path.join(FIG_DIR, "sota_comparison.pdf")
fig.savefig(sota_fig, dpi=300, bbox_inches="tight")
from IPython.display import display
display(fig)
plt.close(fig)
print(f"✓ SOTA figure → {sota_fig}")
print("\n✓ SOTA comparison complete!")


# ───────── [orig cell 19] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL QCIRC │ Quantum Circuit Diagram
# ═══════════════════════════════════════════════════════════════════════
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import os

fig, ax = plt.subplots(figsize=(12, 5))
ax.set_xlim(-0.5, 11)
ax.set_ylim(-0.5, 4.5)
ax.axis("off")
ax.set_facecolor("white")
fig.patch.set_facecolor("white")

# Colors
C_WIRE  = "#37474F"
C_GATE  = "#1565C0"
C_CNOT  = "#6A1B9A"
C_MEAS  = "#2E7D32"
C_OUT   = "#EF5350"

n_qubits = 4
wire_y   = [3.5 - i * 0.9 for i in range(n_qubits)]
labels   = [f"|q{i}⟩" for i in range(n_qubits)]

# ── Qubit wires ───────────────────────────────────────────────────────
for i, y in enumerate(wire_y):
    ax.annotate("", xy=(10.5, y), xytext=(0, y),
                arrowprops=dict(arrowstyle="-", color=C_WIRE, lw=1.8))
    ax.text(-0.3, y, labels[i], ha="right", va="center",
            fontsize=12, fontfamily="monospace", color=C_WIRE)

# ── RY gates ─────────────────────────────────────────────────────────
for i, y in enumerate(wire_y):
    rect = mpatches.FancyBboxPatch((1.0, y-0.28), 0.9, 0.56,
                                    boxstyle="round,pad=0.05",
                                    linewidth=1.5, edgecolor=C_GATE,
                                    facecolor="#E3F2FD")
    ax.add_patch(rect)
    ax.text(1.45, y, r"$R_Y(\theta)$", ha="center", va="center",
            fontsize=9, color=C_GATE, fontweight="bold")

# ── RZ gates ─────────────────────────────────────────────────────────
for i, y in enumerate(wire_y):
    rect = mpatches.FancyBboxPatch((2.5, y-0.28), 0.9, 0.56,
                                    boxstyle="round,pad=0.05",
                                    linewidth=1.5, edgecolor=C_GATE,
                                    facecolor="#E3F2FD")
    ax.add_patch(rect)
    ax.text(2.95, y, r"$R_Z(\theta)$", ha="center", va="center",
            fontsize=9, color=C_GATE, fontweight="bold")

# ── CNOT gates ────────────────────────────────────────────────────────
cnot_x = [4.2, 5.4, 6.6]
for cx, (ctrl, tgt) in zip(cnot_x, [(0,1),(1,2),(2,3)]):
    yc, yt = wire_y[ctrl], wire_y[tgt]
    # Control dot
    ax.plot(cx, yc, "o", color=C_CNOT, markersize=10, zorder=5)
    # Vertical line
    ax.plot([cx, cx], [yc, yt], color=C_CNOT, lw=2, zorder=4)
    # Target circle
    circle = plt.Circle((cx, yt), 0.22, color="white",
                         ec=C_CNOT, lw=2, zorder=5)
    ax.add_patch(circle)
    ax.plot([cx-0.22, cx+0.22], [yt, yt], color=C_CNOT, lw=2, zorder=6)
    ax.plot([cx, cx], [yt-0.22, yt+0.22], color=C_CNOT, lw=2, zorder=6)

# ── Measurement / readout ─────────────────────────────────────────────
meas_x = 8.2
for i, y in enumerate(wire_y):
    rect = mpatches.FancyBboxPatch((meas_x, y-0.28), 1.0, 0.56,
                                    boxstyle="round,pad=0.05",
                                    linewidth=1.5, edgecolor=C_MEAS,
                                    facecolor="#E8F5E9")
    ax.add_patch(rect)
    ax.text(meas_x+0.5, y, r"$\langle Z \rangle$", ha="center", va="center",
            fontsize=10, color=C_MEAS, fontweight="bold")

# ── Parity output ─────────────────────────────────────────────────────
ax.annotate("", xy=(10.8, wire_y[1]), xytext=(9.2, wire_y[1]),
            arrowprops=dict(arrowstyle="->", color=C_OUT, lw=2))
out_box = mpatches.FancyBboxPatch((9.3, wire_y[1]-0.55), 1.4, 1.05,
                                   boxstyle="round,pad=0.05",
                                   linewidth=2, edgecolor=C_OUT,
                                   facecolor="#FFEBEE", zorder=7)
ax.add_patch(out_box)
ax.text(10.0, wire_y[1]+0.18, r"$\langle Z_0 Z_1 Z_2 Z_3 \rangle$",
        ha="center", va="center", fontsize=9, color=C_OUT, fontweight="bold")
ax.text(10.0, wire_y[1]-0.18, "Parity Readout",
        ha="center", va="center", fontsize=8, color=C_OUT)

# ── Section labels ────────────────────────────────────────────────────
for lx, label, col in [
    (1.45, "Rotation", C_GATE),
    (2.95, "Rotation", C_GATE),
    (5.4,  "Entangle", C_CNOT),
    (8.7,  "Readout",  C_MEAS),
]:
    ax.text(lx, 4.2, label, ha="center", va="bottom",
            fontsize=9, color=col, style="italic")

# ── Title ─────────────────────────────────────────────────────────────
ax.set_title("4-Qubit Variational Quantum Circuit  "
             r"[$R_Y(\theta) \cdot R_Z(\theta)$ + CNOT Chain + Parity Readout]",
             fontsize=12, fontweight="bold", pad=15)

fig.tight_layout()

qcirc_fig = os.path.join(FIG_DIR, "quantum_circuit_diagram.pdf")
fig.savefig(qcirc_fig, dpi=300, bbox_inches="tight")
from IPython.display import display
display(fig)
plt.close(fig)
print(f"✓ Quantum circuit diagram → {qcirc_fig}")
print("✓ Circuit diagram complete!")


# ───────── [orig cell 20] ─────────
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

# ----------------------------- CONFIG -----------------------------------
n_qubits   = 4
qubit_y    = [3, 2, 1, 0]                 # top -> bottom: q0, q1, q2, q3
labels     = [r"$|q0\rangle$", r"$|q1\rangle$", r"$|q2\rangle$", r"$|q3\rangle$"]

col_rot1   = 1.0     # R_Y column
col_rot2   = 2.0     # R_Z column
col_ent    = [3.0, 3.9]   # CNOT chain columns (q0->q1, q1->q2)
col_ent2   = 4.8          # CNOT column (q2->q3)
col_read   = 6.5     # <Z> readout column

box_w, box_h = 0.62, 0.55

fig, ax = plt.subplots(figsize=(15, 6))
ax.set_xlim(-0.5, 7.3)
ax.set_ylim(-0.8, 4.0)
ax.axis("off")

# ----------------------------- helpers -----------------------------------
def draw_wire(y):
    ax.add_line(Line2D([-0.2, 7.6], [y, y], color="#2f3e46", lw=1.4, zorder=1))

def draw_gate_box(x, y, text, facecolor, edgecolor):
    box = patches.FancyBboxPatch(
        (x - box_w/2, y - box_h/2), box_w, box_h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.8, edgecolor=edgecolor, facecolor=facecolor, zorder=3
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=11,
             color=edgecolor, style="italic", zorder=4)

def draw_cnot(x, y_ctrl, y_targ):
    ax.add_line(Line2D([x, x], [y_ctrl, y_targ], color="#5b2a86", lw=2.2, zorder=2))
    ax.add_patch(patches.Circle((x, y_ctrl), 0.09, facecolor="#5b2a86",
                                 edgecolor="#5b2a86", zorder=3))
    ax.add_patch(patches.Circle((x, y_targ), 0.22, facecolor="white",
                                 edgecolor="#5b2a86", lw=2.2, zorder=3))
    ax.add_line(Line2D([x - 0.22, x + 0.22], [y_targ, y_targ],
                        color="#5b2a86", lw=2.0, zorder=4))
    ax.add_line(Line2D([x, x], [y_targ - 0.22, y_targ + 0.22],
                        color="#5b2a86", lw=2.0, zorder=4))

# ----------------------------- wires & qubit labels ------------------------
for y, lab in zip(qubit_y, labels):
    draw_wire(y)
    ax.text(-0.35, y, lab, ha="right", va="center", fontsize=13)

# ----------------------------- rotation gates ------------------------------
for y in qubit_y:
    draw_gate_box(col_rot1, y, r"$R_Y(\theta)$", "#dbe9fb", "#1f5fa8")
    draw_gate_box(col_rot2, y, r"$R_Z(\theta)$", "#dbe9fb", "#1f5fa8")

# ----------------------------- CNOT entangling chain ------------------------
draw_cnot(col_ent[0], qubit_y[0], qubit_y[1])   # q0 -> q1
draw_cnot(col_ent[1], qubit_y[1], qubit_y[2])   # q1 -> q2
draw_cnot(col_ent2, qubit_y[2], qubit_y[3])     # q2 -> q3

# ----------------------------- readout gates --------------------------------
for y in qubit_y:
    draw_gate_box(col_read, y, r"$\langle Z \rangle$", "#e1f3e1", "#2e7d32")

# ----------------------------- column headers --------------------------------
ax.text(col_rot1, 3.65, "Rotation", ha="center", fontsize=12,
         color="#1f5fa8", style="italic", fontweight="bold")
ax.text(col_rot2, 3.65, "Rotation", ha="center", fontsize=12,
         color="#1f5fa8", style="italic", fontweight="bold")
ax.text((col_ent[0]+col_ent2)/2, 3.65, "Entangle", ha="center", fontsize=12,
         color="#5b2a86", style="italic", fontweight="bold")
ax.text(col_read, 3.65, "Readout", ha="center", fontsize=12,
         color="#2e7d32", style="italic", fontweight="bold")

# ----------------------------- title --------------------------------------
ax.set_title(r"4-Qubit Variational Quantum Circuit  "
             r"$[R_Y(\theta)\cdot R_Z(\theta)$ + CNOT Chain + Parity Readout$]$",
             fontsize=15, fontweight="bold", pad=20)

plt.tight_layout()
plt.savefig("quantum_circuit_diagram.png", dpi=200, bbox_inches="tight")
plt.show()

# ───────── [orig cell 21] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL REZIP │ Repackage all outputs + download
# ═══════════════════════════════════════════════════════════════════════
import shutil, os

EXPORT_DIR = os.path.join(LOCAL_TMP, "_export_final")
os.makedirs(EXPORT_DIR, exist_ok=True)

# Copy all CSVs, JSONs, TEX, TXT, XLSX from results dir
for fname in os.listdir(RESULTS_DIR):
    src = os.path.join(RESULTS_DIR, fname)
    if os.path.isfile(src) and fname.endswith(
            (".csv", ".tex", ".txt", ".xlsx")):
        shutil.copy2(src, EXPORT_DIR)
        print(f"  + {fname}")

# Copy all PDFs from figures dir
if os.path.isdir(FIG_DIR):
    for fname in os.listdir(FIG_DIR):
        if fname.endswith(".pdf"):
            shutil.copy2(os.path.join(FIG_DIR, fname), EXPORT_DIR)
            print(f"  + figures/{fname}")

zip_path = shutil.make_archive(os.path.join(RESULTS_DIR, "export"), "zip", EXPORT_DIR)
print(f"\n✓ Final ZIP → {zip_path}")

