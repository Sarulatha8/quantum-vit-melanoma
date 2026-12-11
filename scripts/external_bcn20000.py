"""Retrains ViT and Q1 on the 13 lesion-grouped HAM10000 splits and applies them to BCN20000 (ISIC 2019 training set) with the HAM10000 validation threshold. Manuscript Section 3.9.

Extracted unchanged from the Colab notebook that produced the reported numbers
(src/IAQAMF_single_cell.ipynb lineage). It is a Colab cell: it mounts Google Drive and expects the
main-run metrics_*.json files in RESULTS_DIR. Not tested outside Colab.
"""
# ======================================================================================
# STANDALONE fine-tuned classical control (ctrl_lin2) -- ONE cell, runs on a fresh Colab runtime / account.
# Part 1 = the real definition cells of your notebook (setup, data, models, loss, training), copied unchanged.
# Part 2 = the fast control.  NOT included: the main experiment loop (nothing is retrained except ctrl_lin2).
# Needs in RESULTS_DIR: metrics_vit_s*.json and metrics_q1_s*.json of the main run (share that Drive folder).
# Runtime -> Change runtime type -> T4 GPU first.  Set QUICK=True below for seeds 42-46 only.
# ======================================================================================
# ───────── [orig cell 2] ─────────
# ═══════════════════════════════════════════════════════════════════════
# CELL 1 │ Package Installation
# ═══════════════════════════════════════════════════════════════════════
# Run once per runtime; restart kernel only if torch/torchvision are upgraded.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + 'kagglehub openpyxl xlsxwriter'.split(), check=False)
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

# ── Anti-idle keep-alive (fights IDLE timeout only) ──────────────────────────
try:
    from IPython.display import Javascript, display as _disp
    _disp(Javascript("""
        if (window._kaTimer) clearInterval(window._kaTimer);
        window._kaTimer = setInterval(() => {
            try {
                document.querySelector("#top-toolbar > colab-connect-button")
                    ?.shadowRoot?.querySelector("#connect")?.click();
            } catch(e) {}
        }, 55000);
    """))
    print("Anti-idle timer started (55 s interval).")
except Exception:
    pass


# ───────── [orig cell 4] ─────────
import os
# ═══════════════════════════════════════════════════════════════════════
# CELL 3 │ Drive Mounting & Checkpoint Paths
# ═══════════════════════════════════════════════════════════════════════
from google.colab import drive

if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")
else:
    print("Drive already mounted.")

# ── Path configuration ───────────────────────────────────────────────────────
DRIVE_BASE   = "/content/drive/MyDrive/ham10k_vitq_FINAL_CORRECTED"
RESULTS_DIR  = DRIVE_BASE                         # checkpoints + results live here
LOCAL_TMP    = "/content/_local_tmp"               # fast local SSD buffer

for d in (RESULTS_DIR, LOCAL_TMP):
    os.makedirs(d, exist_ok=True)

# ── Fault-tolerant save helpers ──────────────────────────────────────────────
def _safe_torch_save(obj, dest_path: str, retries: int = 5, delay: float = 5.0) -> None:
    """Save to local SSD first, then copy to Drive (avoids Drive I/O errors)."""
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

print(f"Drive results dir : {RESULTS_DIR}")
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



# ---------- Part 2: control --------------------------------------------------------------------------
RESULTS_DIR = "/content/drive/MyDrive/IAQAMF_FINAL_CORRECTED"     # folder with the main run's metrics_*.json
SEEDS = list(range(42, 55))
assert DEVICE.type == "cuda", "No GPU: Runtime > Change runtime type > T4 GPU, then run again."

# ═════════════ EXTERNAL VALIDATION ON BCN20000 (13 seeds, ViT vs Q1) ═════════════
# Retrains ViT and Q1 with the SAME protocol/splits as the main run (lesion-grouped HAM10000, same hyper-parameters,
# validation-only Youden threshold), then applies each trained model, with its own threshold, to BCN20000 images
# that are NOT in HAM10000. Nothing is tuned on BCN20000. Every run is cached in Drive (resumable).
import copy, glob, json, os, time, gc
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score, confusion_matrix
from scipy import stats
import kagglehub

NUM_WORKERS = 2
VARS = ["vit", "q1"]
N_PER_CLASS = 2000                     # BCN images per class (one image per lesion, fixed random draw, same for all runs)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True

def _bcn_cache(v, s): return os.path.join(RESULTS_DIR, f"bcn_{v}_s{s}.json")

# ---- 1. BCN20000 from ISIC 2019 (the ISIC 2019 training set also contains HAM10000, so keep BCN lesions only) ----
root = kagglehub.dataset_download("andrewmvd/isic-2019")
gt = glob.glob(f"{root}/**/ISIC_2019_Training_GroundTruth.csv", recursive=True)[0]
md = glob.glob(f"{root}/**/ISIC_2019_Training_Metadata.csv", recursive=True)[0]
G = pd.read_csv(gt).merge(pd.read_csv(md), on="image")
print("lesion_id prefixes:", G.lesion_id.astype(str).str.split("_").str[0].value_counts().head(6).to_dict())
G = G[G.lesion_id.astype(str).str.startswith("BCN")]
assert len(G) > 1000, "no BCN lesions found: check the lesion_id prefixes printed above"
G = G[(G.MEL == 1) | (G.NV == 1)].drop_duplicates("lesion_id")          # melanoma or nevus, one image per lesion
parts = [G[G.MEL == 1], G[G.NV == 1]]
print("BCN20000 lesions available  mel:", len(parts[0]), " nv:", len(parts[1]))
parts = [p.sample(n=min(N_PER_CLASS, len(p)), random_state=0) for p in parts]
BCN = pd.concat(parts).reset_index(drop=True); BCN["label"] = (BCN.MEL == 1).astype(int)
paths = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{root}/**/ISIC_*.jpg", recursive=True)}
BCN["path"] = BCN.image.map(paths); assert BCN.path.notna().all(), "image files missing"
print("BCN external set: n =", len(BCN), "| melanoma", int(BCN.label.sum()), "| nevus", int((BCN.label == 0).sum()))

class _Ext(Dataset):
    def __len__(self): return len(BCN)
    def __getitem__(self, i): return EVAL_TF(Image.open(BCN.path[i]).convert("RGB")), int(BCN.label[i])
_t0 = time.time(); xs, ys = [], []
for x, y in DataLoader(_Ext(), batch_size=64, shuffle=False, num_workers=NUM_WORKERS):
    xs.append(x.half()); ys.append(y)
XB, yB = torch.cat(xs), torch.cat(ys).numpy().astype(np.float32); del xs, ys
print(f"BCN images decoded once in {(time.time() - _t0) / 60:.1f} min  ({XB.shape})")

# ---- 2. training helpers (same as the control run) ----
def make_train_loader(df):
    return DataLoader(HAMDataset(df, TRAIN_TF), batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True,
                      num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0, prefetch_factor=(4 if NUM_WORKERS > 0 else None),
                      pin_memory=True)
def cache_eval(df):
    dl = DataLoader(HAMDataset(df, EVAL_TF), batch_size=64, shuffle=False, num_workers=NUM_WORKERS)
    xs, ys = [], []
    for x, y in dl: xs.append(x.half()); ys.append(y)
    return torch.cat(xs).to(DEVICE), torch.cat(ys).numpy().astype(np.float32)
@torch.no_grad()
def predict_cached(model, X, y, bs=128):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            xb = X[i:i + bs].to(DEVICE)
            out.append(torch.softmax(model(xb), dim=1)[:, 1].float().cpu())
    return y, torch.cat(out).numpy().astype(np.float32)
def fit_fast(model, train_loader, Xv, yv, tag):
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    criterion = FocalLoss(CONFIG["focal_gamma"], CONFIG["focal_weights"]).to(DEVICE)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=CONFIG["lr"] * 10, total_steps=CONFIG["epochs"] * len(train_loader),
                pct_start=CONFIG["onecycle_pct"], anneal_strategy="cos", div_factor=10., final_div_factor=1e4)
    best_auc, wait, hist, best = 0., 0, [], None
    for epoch in range(CONFIG["epochs"]):
        t0 = time.time(); _train_one_epoch(model, train_loader, optimizer, criterion, scaler, scheduler)
        yt, yp = predict_cached(model, Xv, yv); auc = roc_auc_score(yt, yp); hist.append(auc)
        if auc > best_auc + 1e-4:
            best_auc, wait = auc, 0; best = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        else: wait += 1
        print(f"[{tag}] ep {epoch + 1:02d} | val AUC={auc:.4f} | {time.time() - t0:.0f}s")
        if wait >= CONFIG["patience"]: print(f"[{tag}] early stop at epoch {epoch + 1}"); break
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best: p.copy_(best[n])
    return hist

# ---- 3. main loop: seed x {vit, q1}; resumable ----
jobs = [(s, v) for s in SEEDS for v in VARS]; t_all = time.time(); done = 0
for k, (seed, v) in enumerate(jobs):
    tag = f"{v}/seed{seed}"; cf = _bcn_cache(v, seed)
    if os.path.exists(cf):
        c = json.load(open(cf)); print(f"[{tag}] cached  HAM AUC={c['ham_auc']:.4f}  BCN AUC={c['bcn_auc']:.4f}"); continue
    t0 = time.time(); set_seed(seed)
    train_df, val_df, test_df = prepare_data(seed=seed)
    Xv, yv = cache_eval(val_df); Xt, yt = cache_eval(test_df)
    model = HybridModel(mode=v).to(DEVICE); loader = make_train_loader(train_df)
    fit_fast(model, loader, Xv, yv, tag)
    y_val, p_val = predict_cached(model, Xv, yv); thr = select_threshold(y_val, p_val)
    y_t, p_t = predict_cached(model, Xt, yt); ham_auc = float(roc_auc_score(y_t, p_t))
    y_b, p_b = predict_cached(model, XB, yB); bcn_auc = float(roc_auc_score(y_b, p_b))
    tn, fp, fn, tp = confusion_matrix(y_b, (p_b > thr).astype(int), labels=[0, 1]).ravel()
    orig = json.load(open(_cache_path(v, seed)))["metrics"]["AUC"]
    res = dict(variant=v, seed=seed, threshold=thr, ham_auc=ham_auc, ham_auc_main_run=orig, bcn_auc=bcn_auc,
               bcn_recall=float(tp / (tp + fn)), bcn_specificity=float(tn / (tn + fp)), n_bcn=int(len(y_b)), p_bcn=p_b.tolist())
    _safe_json_save(res, cf); done += 1
    print(f"[{tag}] HAM AUC={ham_auc:.4f} (main run {orig:.4f}) | BCN AUC={bcn_auc:.4f} recall={res['bcn_recall']:.3f} spec={res['bcn_specificity']:.3f}"
          f" | run {(time.time() - t0) / 60:.1f} min  ETA {(time.time() - t_all) / done * (len(jobs) - k - 1) / 60:.0f} min")
    del model, loader, Xv, Xt; torch.cuda.empty_cache(); gc.collect()
print(f"done in {(time.time() - t_all) / 60:.1f} min")

# ---- 4. analysis ----
R = pd.DataFrame([{k: v for k, v in json.load(open(_bcn_cache(v, s))).items() if k != "p_bcn"} for s in SEEDS for v in VARS])
W = R.pivot(index="seed", columns="variant", values="bcn_auc")
H = R.pivot(index="seed", columns="variant", values="ham_auc")
print("\nBCN20000 AUC by variant (mean, SD over 13 seeds):\n", W.agg(["mean", "std"]).round(4).to_string())
print("HAM10000 test AUC of the retrained models:\n", H.agg(["mean", "std"]).round(4).to_string())
print("max |retrained - main-run| HAM AUC per variant:", {v: round(float((R[R.variant == v].ham_auc - R[R.variant == v].ham_auc_main_run).abs().max()), 4) for v in VARS})
d = (W["q1"] - W["vit"]).values; se = d.std(ddof=1) / np.sqrt(len(d)); tc = stats.t.ppf(0.975, len(d) - 1)
out = pd.DataFrame([dict(comparison="q1 - vit (BCN20000)", n_seeds=len(d), mean_diff=d.mean(), t_lo=d.mean() - tc * se, t_hi=d.mean() + tc * se,
                         wilcoxon_p=stats.wilcoxon(W["q1"], W["vit"]).pvalue, won=int((d > 0).sum()), lost=int((d < 0).sum()))])
print(out.round(4).to_string(index=False))
print("BCN operating point at the HAM-validation threshold (mean over seeds):\n", R.groupby("variant")[["bcn_recall", "bcn_specificity"]].mean().round(3).to_string())
out.to_csv(os.path.join(RESULTS_DIR, "external_bcn_paired.csv"), index=False)
R.to_csv(os.path.join(RESULTS_DIR, "external_bcn_per_seed.csv"), index=False)
