"""Frozen-backbone classical controls (head-only models on cached ViT features), manuscript Section 3.8.

Extracted unchanged from the Colab notebook that produced the reported numbers
(src/IAQAMF_single_cell.ipynb lineage). It is a Colab cell: it mounts Google Drive and expects the
main-run metrics_*.json files in RESULTS_DIR. Not tested outside Colab.
"""
# ---- set these first (needed if the runner cell was not run) ----
RESULTS_DIR = "/content/drive/MyDrive/IAQAMF_FINAL_CORRECTED"
SEEDS = list(range(42, 55))

# Ensure dependencies are imported or present
import numpy as np, pandas as pd, torch, torch.nn as nn, os, json, time
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from sklearn.model_selection import GroupShuffleSplit

# Dynamically resolve DEVICE, USE_AMP, and transforms if not in globals
DEVICE = globals().get('DEVICE', torch.device("cuda" if torch.cuda.is_available() else "cpu"))
USE_AMP = globals().get('USE_AMP', DEVICE.type == "cuda")

CONFIG = {
    "batch_size": 32,
    "lr": 5e-5,
    "epochs": 50,
    "patience": 7,
    "num_workers": 0,
    "pin_memory": False,
    "focal_gamma": 2.0,
    "focal_weights": (1.0, 1.2),
    "grad_clip": 1.0,
    "weight_decay": 1e-4,
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
EVAL_TF = globals().get('EVAL_TF', transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
]))

# Dynamically resolve CSV_PATH from globals or fallback search locally
if 'CSV_PATH' in globals() and os.path.exists(globals()['CSV_PATH']):
    CSV_PATH = globals()['CSV_PATH']
else:
    try:
        import kagglehub
        DATA_DIR = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
        CSV_PATH = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
    except Exception:
        CSV_PATH = "/content/drive/MyDrive/IAQAMF_FINAL_CORRECTED/HAM10000_metadata.csv"

# Resolve IMAGE_INDEX if not in globals
if 'IMAGE_INDEX' in globals():
    IMAGE_INDEX = globals()['IMAGE_INDEX']
else:
    _data_dir = os.path.dirname(CSV_PATH)
    _img_dirs = [
        os.path.join(_data_dir, "HAM10000_images_part_1"),
        os.path.join(_data_dir, "HAM10000_images_part_2"),
    ]
    IMAGE_INDEX = {}
    for _d in _img_dirs:
        if os.path.isdir(_d):
            for _fname in os.listdir(_d):
                if _fname.lower().endswith(".jpg"):
                    IMAGE_INDEX[os.path.splitext(_fname)[0]] = os.path.join(_d, _fname)

# ---- Re-define missing experimental helper functions locally ----
def prepare_data(seed: int = 42):
    df = pd.read_csv(CSV_PATH)
    df = df[df["dx"].isin(["nv", "mel"])].copy()
    df["label"] = df["dx"].map({"nv": 0, "mel": 1})
    lesion_labels = df.groupby("lesion_id")["label"].max()
    min_count = lesion_labels.value_counts().min()
    keep_lesions = pd.concat([
        lesion_labels[lesion_labels == 0].sample(min_count, random_state=seed),
        lesion_labels[lesion_labels == 1].sample(min_count, random_state=seed),
    ]).index
    balanced = df[df["lesion_id"].isin(keep_lesions)].reset_index(drop=True)
    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed)
    train_idx, temp_idx = next(gss1.split(balanced, groups=balanced["lesion_id"]))
    temp_df = balanced.iloc[temp_idx].reset_index(drop=True)
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["lesion_id"]))
    return balanced.iloc[train_idx].reset_index(drop=True), temp_df.iloc[val_idx].reset_index(drop=True), temp_df.iloc[test_idx].reset_index(drop=True)

class QuantumLayer(nn.Module):
    def __init__(self, n_qubits: int = 4, qubit_offset: int = 0):
        super().__init__()
        self.n_qubits     = n_qubits
        self.qubit_offset = qubit_offset
        dim  = 2 ** n_qubits
        perm = np.empty(dim, dtype=np.int64)
        for idx in range(dim):
            ni = idx
            for ctrl in range(n_qubits - 1):
                if (ni >> ctrl) & 1: ni ^= (1 << (ctrl + 1))
            perm[idx] = ni
        parity = np.array([(-1) ** bin(i).count("1") for i in range(dim)], dtype=np.float32)
        self.register_buffer("perm",   torch.tensor(perm,   dtype=torch.long))
        self.register_buffer("parity", torch.tensor(parity, dtype=torch.float32))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s      = self.qubit_offset
        angles = x[:, s : s + self.n_qubits].float()
        half   = angles / 2.0
        cos_h, sin_h = torch.cos(half), torch.sin(half)
        amp0 = torch.complex(cos_h * cos_h, -cos_h * sin_h)
        amp1 = torch.complex(sin_h * cos_h,  sin_h * sin_h)
        qs   = torch.stack([amp0, amp1], dim=-1)
        joint = qs[:, self.n_qubits - 1, :]
        for k in range(self.n_qubits - 2, -1, -1):
            joint = torch.einsum("bi,bj->bij", joint, qs[:, k, :])
            joint = joint.reshape(joint.shape[0], -1)
        new_state = torch.zeros_like(joint)
        new_state[:, self.perm] = joint
        probs = new_state.real ** 2 + new_state.imag ** 2
        z     = torch.sum(probs * self.parity.unsqueeze(0), dim=1, keepdim=True)
        return z.to(x.dtype)

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, class_weights: tuple = (1.0, 1.2)):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weights", torch.tensor(class_weights, dtype=torch.float32, device=DEVICE))
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_per_sample = nn.functional.cross_entropy(logits, targets, weight=self.weights, reduction="none")
        pt = torch.exp(-ce_per_sample)
        focal_per_sample = ((1 - pt) ** self.gamma) * ce_per_sample
        return focal_per_sample.mean()

def select_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y_val, p_val)
    return float(thr[np.argmax(tpr - fpr)])

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    y_pred = (y_prob > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {
        "Accuracy"   : float(accuracy_score(y_true, y_pred)),
        "Precision"  : float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall"     : float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(tn / (tn + fp + 1e-9)),
        "F1"         : float(f1_score(y_true, y_pred, zero_division=0)),
        "AUC"        : float(roc_auc_score(y_true, y_prob)),
    }

# ============================================================================
# FAST CLASSICAL CONTROLS (about 15 minutes on a Colab T4)
# ----------------------------------------------------------------------------
# What it does: the ViT-B/16 backbone is run ONCE (frozen, ImageNet weights, no
# augmentation) to cache the 768-d [CLS] feature of every nevus/melanoma image.
# For each of the 13 lesion-grouped splits (same prepare_data(seed) as the main
# experiment) the head-only models are then trained on the cached features.
# ============================================================================
FAST_LR, FAST_EPOCHS, FAST_PATIENCE, FAST_BS = 1e-3, 40, 7, 32
FAST_VARIANTS = ["vit", "q1", "q2", "full", "ctrl_lin2", "ctrl_lin768", "ctrl_cos"]
FAST_DIR = os.path.join(RESULTS_DIR, "fast_controls"); os.makedirs(FAST_DIR, exist_ok=True)

# ---- 1. cache frozen backbone features once -------------------------------------------------
feat_file = os.path.join(FAST_DIR, "vit_features.npz")
if os.path.exists(feat_file):
    z = np.load(feat_file, allow_pickle=True); FEATS = dict(zip(z["ids"], z["f"]))
else:
    meta = pd.read_csv(CSV_PATH); meta = meta[meta["dx"].isin(["nv", "mel"])]
    ids = meta["image_id"].unique().tolist()
    class _DS(Dataset):
        def __len__(s): return len(ids)
        def __getitem__(s, i):
            from PIL import Image
            return EVAL_TF(Image.open(IMAGE_INDEX[ids[i]]).convert("RGB"))
    vit = models.vit_b_16(weights="DEFAULT"); vit.heads = nn.Identity(); vit = vit.to(DEVICE).eval()
    out = []; t0 = time.time()
    with torch.no_grad(), torch.autocast(DEVICE.type, enabled=USE_AMP):
        for k, x in enumerate(DataLoader(_DS(), batch_size=64, num_workers=2)):
            out.append(vit(x.to(DEVICE)).float().cpu().numpy())
            if k % 20 == 0: print(f"features {k*64}/{len(ids)}  {time.time()-t0:.0f}s")
    F = np.concatenate(out); np.savez(feat_file, ids=np.array(ids), f=F)
    FEATS = dict(zip(ids, F)); del vit; torch.cuda.empty_cache()
print("cached features:", len(FEATS))

# ---- 2. head-only models (same head as the main experiment) ---------------------------------
class FastHead(nn.Module):
    def __init__(self, mode):
        super().__init__(); self.mode = mode
        extra = {"vit": 0, "q1": 1, "q2": 1, "full": 2}.get(mode, 1)
        self.q1, self.q2 = QuantumLayer(4, 0), QuantumLayer(4, 4)
        self.classifier = nn.Sequential(nn.LayerNorm(768 + extra), nn.Linear(768 + extra, 256),
                                        nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 2))
        self.unit = nn.Linear(2, 1) if mode == "ctrl_lin2" else nn.Linear(768, 1) if mode == "ctrl_lin768" else None
    @staticmethod
    def _sw(q): return q * torch.sigmoid(q)
    def forward(self, f):
        m = self.mode
        if m == "vit": fused = f
        elif m == "q1": fused = torch.cat([f, self._sw(self.q1(f))], 1)
        elif m == "q2": fused = torch.cat([f, self._sw(self.q2(f))], 1)
        elif m == "full": fused = torch.cat([f, self._sw(torch.cat([self.q1(f), self.q2(f)], 1))], 1)
        elif m == "ctrl_lin2": fused = torch.cat([f, self._sw(torch.tanh(self.unit(f[:, [1, 3]])))], 1)
        elif m == "ctrl_lin768": fused = torch.cat([f, self._sw(torch.tanh(self.unit(f)))], 1)
        else: fused = torch.cat([f, self._sw((torch.cos(f[:, 1]) * torch.cos(f[:, 3])).unsqueeze(1))], 1)
        return self.classifier(fused)

def _prob(model, X):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 512): out.append(torch.softmax(model(X[i:i+512]), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)

def run_fast(mode, seed):
    cache = os.path.join(FAST_DIR, f"{mode}_s{seed}.json")
    if os.path.exists(cache): return json.load(open(cache))["metrics"]
    tr, va, te = prepare_data(seed=seed)
    g = lambda d: (torch.tensor(np.stack([FEATS[i] for i in d["image_id"]]), dtype=torch.float32, device=DEVICE),
                   torch.tensor(d["label"].values, dtype=torch.long, device=DEVICE))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = g(tr), g(va), g(te)
    torch.manual_seed(seed); np.random.seed(seed)
    model = FastHead(mode).to(DEVICE)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=FAST_LR, weight_decay=CONFIG["weight_decay"])
    crit = FocalLoss(CONFIG["focal_gamma"], CONFIG["focal_weights"]).to(DEVICE)
    best, wait, best_state = 0., 0, None
    for ep in range(FAST_EPOCHS):
        model.train(); perm = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(perm) - FAST_BS + 1, FAST_BS):
            b = perm[i:i+FAST_BS]; opt.zero_grad(); crit(model(Xtr[b]), ytr[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"]); opt.step()
        auc = roc_auc_score(yva.cpu().numpy(), _prob(model, Xva))
        if auc > best + 1e-4: best, wait, best_state = auc, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= FAST_PATIENCE: break
    model.load_state_dict(best_state)
    pv, pt = _prob(model, Xva), _prob(model, Xte)
    thr = select_threshold(yva.cpu().numpy(), pv)
    m = compute_metrics(yte.cpu().numpy(), pt, thr)
    json.dump({"metrics": m, "seed": seed, "mode": mode}, open(cache, "w"))
    return m

# ---- 3. run -------------------------------------------------------------------------------
t0 = time.time(); FAST = {v: {} for v in FAST_VARIANTS}
for v in FAST_VARIANTS:
    for s in SEEDS:
        FAST[v][s] = run_fast(v, s)
    print(f"{v:12s} mean AUC {np.mean([FAST[v][s]['AUC'] for s in SEEDS]):.4f}   ({(time.time()-t0)/60:.1f} min)")

# ---- 4. paired analysis ---------------------------------------------------------------------
auc = {v: np.array([FAST[v][s]["AUC"] for s in SEEDS]) for v in FAST_VARIANTS}
rows = []
for v in FAST_VARIANTS[1:]:
    for ref in (["vit"] if v in ("q1", "q2", "full") else ["vit", "q1"]):
        d = auc[v] - auc[ref]; se = d.std(ddof=1) / np.sqrt(len(d)); tc = stats.t.ppf(.975, len(d) - 1)
        try: pw = stats.wilcoxon(auc[v], auc[ref]).pvalue
        except ValueError: pw = 1.0
        rows.append(dict(variant=v, vs=ref, mean_auc=auc[v].mean(), sd_auc=auc[v].std(ddof=1), mean_diff=d.mean(),
                         t_lo=d.mean() - tc * se, t_hi=d.mean() + tc * se, wilcoxon_p=pw, won=int((d > 0).sum()), lost=int((d < 0).sum())))
out = pd.DataFrame(rows); print(out.round(4).to_string(index=False))
out.to_csv(os.path.join(FAST_DIR, "fast_controls_summary.csv"), index=False)
pd.DataFrame(auc, index=SEEDS).to_csv(os.path.join(FAST_DIR, "fast_controls_per_seed_auc.csv"))
pd.DataFrame({v: pd.DataFrame([FAST[v][s] for s in SEEDS]).mean(numeric_only=True) for v in FAST_VARIANTS}).T.to_csv(os.path.join(FAST_DIR, "fast_controls_all_metrics_mean.csv"))
print("saved to", FAST_DIR)
