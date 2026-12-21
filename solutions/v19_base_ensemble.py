"""Name That LLM — V19: all-layer mean/max features + SVC/LogReg soft-voting ensemble."""
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from transformers import AutoTokenizer, AutoModel

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TRAIN_PATH = "/kaggle/input/competitions/name-that-llm/train.csv"
TEST_PATH = "/kaggle/input/competitions/name-that-llm/test.csv"
OUT_PATH = "submission.parquet"
MODEL_DIR = "/kaggle/input/models/matterhorn3838/deberta-v3-base/transformers/default/1"
TOKENIZER_DIR = "/kaggle/input/notebooks/yasufuminakama/fb3-deberta-v3-base-baseline-train/tokenizer"
MAX_LEN = 384
BATCH = 16

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
train["text"] = train["text"].fillna("").astype(str)
test["text"] = test["text"].fillna("").astype(str)
LABELS = np.array(sorted(train["model"].unique()))
y = train["model"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
groups = train["prompt_id"].astype(str).to_numpy()
print(f"train={train.shape} classes={len(LABELS)}", flush=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device={device}", flush=True)

tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
encoder = AutoModel.from_pretrained(MODEL_DIR).to(device).eval()
encoder.config.output_hidden_states = True
NH = len(encoder.config.num_hidden_layers * [0]) + 1  # embeddings + 12 layers
print(f"hidden states: {NH}", flush=True)


@torch.no_grad()
def embed(texts):
    n = len(texts)
    D = encoder.config.hidden_size
    means = np.zeros((n, NH, D), dtype=np.float32)
    maxs = np.zeros((n, NH, D), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, BATCH):
        enc = tok(list(texts[s:s + BATCH]), truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        out = encoder(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        for li, h in enumerate(out.hidden_states[:NH]):
            hm = h.float().cpu().numpy()
            mm = mask.squeeze(-1).cpu().numpy().astype(bool)
            summed = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            means[s:s + BATCH, li] = summed.float().cpu().numpy()
            for b in range(h.shape[0]):
                maxs[s + b, li] = hm[b][mm[b]].max(axis=0)
        done = s + BATCH
        if done % 640 == 0 or done >= n:
            print(f"embedded {done}/{n} in {time.time()-t0:.0f}s", flush=True)
    return means, maxs


Mtr, Xtr_max = embed(train["text"].tolist())
Mte, Xte_max = embed(test["text"].tolist())
del encoder
torch.cuda.empty_cache()

# feature sets: (name, train, test)
all_mean_tr = Mtr.reshape(len(train), -1)
all_mean_te = Mte.reshape(len(test), -1)
FEATS = {
    "last1": (Mtr[:, -1, :], Mte[:, -1, :]),
    "last4": (Mtr[:, -4:, :].reshape(len(train), -1), Mte[:, -4:, :].reshape(len(test), -1)),
    "all13mean": (all_mean_tr, all_mean_te),
    "last4meanmax": (
        np.hstack([Mtr[:, -4:, :].reshape(len(train), -1), Xtr_max[:, -4:, :].reshape(len(train), -1)]),
        np.hstack([Mte[:, -4:, :].reshape(len(test), -1), Xte_max[:, -4:, :].reshape(len(test), -1)]),
    ),
}
folds = list(GroupKFold(n_splits=5).split(all_mean_tr, y, groups))


def oof_proba(Xtr, Xte, make_clf):
    p = np.zeros((len(train), len(LABELS)), dtype=np.float64)
    pt = np.zeros((len(test), len(LABELS)), dtype=np.float64)
    for fit_idx, val_idx in folds:
        clf = make_clf()
        clf.fit(Xtr[fit_idx], y[fit_idx])
        p[val_idx] = clf.predict_proba(Xtr[val_idx])
        pt += clf.predict_proba(Xte) / 5
    return p, pt


models = {}
for fname, (Xtr, Xte) in FEATS.items():
    for cname, mk in [
        ("svc3", lambda: make_pipeline(StandardScaler(), SVC(C=3, gamma="scale", probability=True, random_state=42))),
        ("svc10", lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=42))),
        ("svc30", lambda: make_pipeline(StandardScaler(), SVC(C=30, gamma="scale", probability=True, random_state=42))),
        ("lr0.1", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))),
    ]:
        p, pt = oof_proba(Xtr, Xte, mk)
        score = balanced_accuracy_score(y, p.argmax(1))
        print(f"{fname}/{cname}: OOF={score:.4f}", flush=True)
        models[(fname, cname)] = (score, p, pt)

best = max(models.items(), key=lambda kv: kv[1][0])
print(f"BEST SINGLE: {best[0]} OOF={best[1][0]:.4f}", flush=True)

# soft voting over top-5 models by OOF
top5 = sorted(models.items(), key=lambda kv: kv[1][0], reverse=True)[:5]
vote = np.mean([v[1] for _, v in top5], axis=0)
vote_t = np.mean([v[2] for _, v in top5], axis=0)
vote_score = balanced_accuracy_score(y, vote.argmax(1))
print(f"TOP5 VOTE: OOF={vote_score:.4f}  models={[k for k,_ in top5]}", flush=True)

if vote_score >= best[1][0]:
    pred_ids = vote_t.argmax(1)
    print("using vote", flush=True)
else:
    pred_ids = best[1][2].argmax(1)
    print("using best single", flush=True)

pred = LABELS[pred_ids]
sub = pd.DataFrame({"id": test["id"], "model": pred})
if OUT_PATH.lower().endswith(".csv"):
    sub.to_csv(OUT_PATH, index=False)
else:
    sub.to_parquet(OUT_PATH, index=False)
print(f"wrote {OUT_PATH}: {sub.shape}", flush=True)
print(sub, flush=True)
