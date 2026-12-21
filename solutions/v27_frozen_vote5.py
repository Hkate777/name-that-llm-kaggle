"""Name That LLM — V24: base+large probability ensemble at MAX_LEN 512."""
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
from transformers import AutoTokenizer, AutoModel

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TRAIN_PATH = "/kaggle/input/competitions/name-that-llm/train.csv"
TEST_PATH = "/kaggle/input/competitions/name-that-llm/test.csv"
OUT_PATH = "submission.parquet"
TOKENIZER_DIR = "/kaggle/input/notebooks/yasufuminakama/fb3-deberta-v3-base-baseline-train/tokenizer"
MODELS = {
    "base": "/kaggle/input/models/matterhorn3838/deberta-v3-base/transformers/default/1",
    "large": "/kaggle/input/models/tailen/detect-ai-text-deberta-v3-large/pytorch/large/1",
}
MAX_LEN = 512
BATCH = 8

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
train["text"] = train["text"].fillna("").astype(str)
test["text"] = test["text"].fillna("").astype(str)
LABELS = np.array(sorted(train["model"].unique()))
y = train["model"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
groups = train["prompt_id"].astype(str).to_numpy()
print(f"train={train.shape} classes={len(LABELS)}", flush=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device={device} max_len={MAX_LEN}", flush=True)
tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)


@torch.no_grad()
def embed(encoder, texts):
    n = len(texts)
    NH = encoder.config.num_hidden_layers + 1
    D = encoder.config.hidden_size
    means = np.zeros((n, NH, D), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, BATCH):
        enc = tok(list(texts[s:s + BATCH]), truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        out = encoder(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        for li, h in enumerate(out.hidden_states[:NH]):
            means[s:s + BATCH, li] = ((h * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy()
        done = s + BATCH
        if done % 540 == 0 or done >= n:
            print(f"  embedded {done}/{n} in {time.time()-t0:.0f}s", flush=True)
    return means


def run_feats(Mtr, Mte, tag, fold_list):
    ntr, nte = len(train), len(test)
    Xtr_all = Mtr.reshape(ntr, -1)
    Xte_all = Mte.reshape(nte, -1)
    configs = [("all", Xtr_all, Xte_all), ("last6", Mtr[:, -6:, :].reshape(ntr, -1), Mte[:, -6:, :].reshape(nte, -1))]
    models = []
    for fname, Xtr, Xte in configs:
        for C in [0.01]:
            p = np.zeros((ntr, len(LABELS)), dtype=np.float64)
            pt = np.zeros((nte, len(LABELS)), dtype=np.float64)
            for fit_idx, val_idx in fold_list:
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C))
                clf.fit(Xtr[fit_idx], y[fit_idx])
                p[val_idx] = clf.predict_proba(Xtr[val_idx])
                pt += clf.predict_proba(Xte) / 5
            score = balanced_accuracy_score(y, p.argmax(1))
            print(f"{tag}/{fname}/C{C}: OOF={score:.4f}", flush=True)
            models.append((score, f"{tag}/{fname}/C{C}", p, pt))
    models.sort(key=lambda m: m[0], reverse=True)
    return models


all_models = []
feat_store = {}
for name, path in MODELS.items():
    try:
        print(f"loading {name}", flush=True)
        enc = AutoModel.from_pretrained(path).to(device).eval()
        enc.config.output_hidden_states = True
        print(f"  layers={enc.config.num_hidden_layers} hidden={enc.config.hidden_size}", flush=True)
        Mtr = embed(enc, train["text"].tolist())
        Mte = embed(enc, test["text"].tolist())
        feat_store[name] = (Mtr, Mte)
        del enc
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"{name} embed FAILED: {str(e)[:200]}", flush=True)

if not feat_store:
    raise RuntimeError("all models failed")

first = next(iter(feat_store.values()))[0]
fold_list = list(GroupKFold(n_splits=5).split(first.reshape(len(train), -1), y, groups))

for name, (Mtr, Mte) in feat_store.items():
    all_models += run_feats(Mtr, Mte, name, fold_list)

# concat features from base + large
if "base" in feat_store and "large" in feat_store:
    btr, bte = feat_store["base"]
    ltr, lte = feat_store["large"]
    Xtr = np.hstack([btr.reshape(len(train), -1), ltr.reshape(len(train), -1)])
    Xte = np.hstack([bte.reshape(len(test), -1), lte.reshape(len(test), -1)])
    for C in [0.01]:
        p = np.zeros((len(train), len(LABELS)), dtype=np.float64)
        pt = np.zeros((len(test), len(LABELS)), dtype=np.float64)
        for fit_idx, val_idx in fold_list:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C))
            clf.fit(Xtr[fit_idx], y[fit_idx])
            p[val_idx] = clf.predict_proba(Xtr[val_idx])
            pt += clf.predict_proba(Xte) / 5
        score = balanced_accuracy_score(y, p.argmax(1))
        print(f"concat/C{C}: OOF={score:.4f}", flush=True)
        all_models.append((score, f"concat/C{C}", p, pt))

all_models.sort(key=lambda m: m[0], reverse=True)
print(f"BEST SINGLE: {all_models[0][1]} OOF={all_models[0][0]:.4f}", flush=True)

strategies = [(all_models[0][0], all_models[0][3], all_models[0][1])]
for topn in [3, 5, 8]:
    vote = np.mean([m[2] for m in all_models[:topn]], axis=0)
    vote_t = np.mean([m[3] for m in all_models[:topn]], axis=0)
    s = balanced_accuracy_score(y, vote.argmax(1))
    print(f"TOP{topn}: OOF={s:.4f}", flush=True)
    strategies.append((s, vote_t, f"vote{topn}"))

# base-only vote + large-only vote 50:50
base_vote = [m for m in all_models if m[1].startswith("base/")][:3]
large_vote = [m for m in all_models if m[1].startswith("large/")][:3]
if base_vote and large_vote:
    bp = np.mean([m[2] for m in base_vote], axis=0)
    lp = np.mean([m[2] for m in large_vote], axis=0)
    bt = np.mean([m[3] for m in base_vote], axis=0)
    lt = np.mean([m[3] for m in large_vote], axis=0)
    for w in [0.5]:
        mix = (1 - w) * lp + w * bp
        mix_t = (1 - w) * lt + w * bt
        s = balanced_accuracy_score(y, mix.argmax(1))
        print(f"MIX base{w:.1f}: OOF={s:.4f}", flush=True)
        strategies.append((s, mix_t, f"mix{w}"))

best = max(strategies, key=lambda t: t[0])
print(f"WINNER: {best[2]} OOF={best[0]:.4f}", flush=True)
pred = LABELS[best[1].argmax(1)]
sub = pd.DataFrame({"id": test["id"], "model": pred})
if OUT_PATH.lower().endswith(".csv"):
    sub.to_csv(OUT_PATH, index=False)
else:
    sub.to_parquet(OUT_PATH, index=False)
print(f"wrote {OUT_PATH}: {sub.shape}", flush=True)
print(sub, flush=True)
