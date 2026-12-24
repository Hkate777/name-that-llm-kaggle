"""Name That LLM — V28: end-to-end fine-tune large (top layers unfrozen) + frozen-feature ensemble."""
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
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel, get_linear_schedule_with_warmup

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TRAIN_PATH = "/kaggle/input/competitions/name-that-llm/train.csv"
TEST_PATH = "/kaggle/input/competitions/name-that-llm/test.csv"
OUT_PATH = "submission.parquet"
TOK_DIR = "/kaggle/input/notebooks/yasufuminakama/fb3-deberta-v3-base-baseline-train/tokenizer"
BASE_DIR = "/kaggle/input/models/matterhorn3838/deberta-v3-base/transformers/default/1"
LARGE_DIR = "/kaggle/input/models/tailen/detect-ai-text-deberta-v3-large/pytorch/large/1"
MAX_LEN = 256
BATCH = 12
EPOCHS = 12
LR_HEAD = 2e-4
LR_ENC = 1e-5
UNFREEZE_TOP = 4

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
tok = AutoTokenizer.from_pretrained(TOK_DIR)
folds = list(GroupKFold(n_splits=5).split(np.zeros(len(train)), y, groups))


def tokenize(texts):
    return tok(list(texts), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")


@torch.no_grad()
def predict_proba(model, texts):
    model.eval()
    out_list = []
    enc_all = tokenize(texts)
    for s in range(0, len(texts), BATCH):
        batch = {k: v[s:s + BATCH].to(device) for k, v in enc_all.items()}
        logits = model(**batch).logits
        out_list.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.vstack(out_list)


# ---------- Part 1: end-to-end fine-tune large ----------
ft_oof = np.zeros((len(train), len(LABELS)), dtype=np.float64)
ft_test = np.zeros((len(test), len(LABELS)), dtype=np.float64)

for fold, (fit_idx, val_idx) in enumerate(folds):
    print(f"fold {fold}: loading large", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        LARGE_DIR, num_labels=len(LABELS), ignore_mismatched_sizes=True).to(device)
    # freeze embeddings + all but top N encoder layers
    for p in model.base_model.embeddings.parameters():
        p.requires_grad = False
    layers = model.base_model.encoder.layer
    for i, layer in enumerate(layers):
        for p in layer.parameters():
            p.requires_grad = (i >= len(layers) - UNFREEZE_TOP)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"  trainable params={sum(p.numel() for p in trainable)/1e6:.1f}M", flush=True)
    clf_ids = {id(p) for p in model.classifier.parameters()}
    enc_params = [p for p in trainable if id(p) not in clf_ids]
    opt = AdamW([
        {"params": model.classifier.parameters(), "lr": LR_HEAD},
        {"params": enc_params, "lr": LR_ENC},
    ], weight_decay=0.01)
    n_steps = len(fit_idx) // BATCH * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(n_steps * 0.1), n_steps)

    ytr = torch.tensor(y[fit_idx], device=device)
    best_score = -1
    best_val = None
    best_test = None
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        order = np.random.permutation(fit_idx)
        total_loss = 0.0
        nb = 0
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            enc = tokenize(train["text"].iloc[idx].tolist())
            batch = {k: v.to(device) for k, v in enc.items()}
            batch["labels"] = torch.tensor(y[idx], device=device)
            out = model(**batch)
            loss = out.loss
            if not torch.isfinite(loss):
                print(f"  ep{ep} NON-FINITE loss, skip", flush=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total_loss += float(loss.detach())
            nb += 1
        vp = predict_proba(model, train["text"].iloc[val_idx].tolist())
        score = balanced_accuracy_score(y[val_idx], vp.argmax(1))
        print(f"  ep{ep}: loss={total_loss/max(nb,1):.4f} val_balacc={score:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if score > best_score and np.isfinite(vp).all():
            best_score = score
            best_val = vp
            best_test = predict_proba(model, test["text"].tolist())
    ft_oof[val_idx] = best_val if best_val is not None else np.full((len(val_idx), len(LABELS)), 1.0 / len(LABELS))
    ft_test += best_test / 5 if best_test is not None else np.full((len(test), len(LABELS)), 1.0 / len(LABELS)) / 5
    print(f"  fold {fold} best val={best_score:.4f}", flush=True)
    del model, opt, sched
    torch.cuda.empty_cache()

ft_score = balanced_accuracy_score(y, ft_oof.argmax(1))
print(f"FINETUNE OOF={ft_score:.4f}", flush=True)

# ---------- Part 2: frozen features (base + large), C=0.01 ----------
@torch.no_grad()
def embed(mpath, texts):
    m = AutoModel.from_pretrained(mpath).to(device).eval()
    m.config.output_hidden_states = True
    NH = m.config.num_hidden_layers + 1
    D = m.config.hidden_size
    feats = np.zeros((len(texts), NH, D), dtype=np.float32)
    enc_all = tokenize(texts)
    for s in range(0, len(texts), BATCH):
        batch = {k: v[s:s + BATCH].to(device) for k, v in enc_all.items()}
        out = m(**batch)
        mask = batch["attention_mask"].unsqueeze(-1).float()
        for li, h in enumerate(out.hidden_states[:NH]):
            feats[s:s + BATCH, li] = ((h * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy()
    del m
    torch.cuda.empty_cache()
    return feats.reshape(len(texts), -1)


frz_probs = []
for name, path in [("base", BASE_DIR), ("large", LARGE_DIR)]:
    print(f"frozen embedding {name}...", flush=True)
    Xtr = embed(path, train["text"].tolist())
    Xte = embed(path, test["text"].tolist())
    p = np.zeros((len(train), len(LABELS)), dtype=np.float64)
    pt = np.zeros((len(test), len(LABELS)), dtype=np.float64)
    for fit_idx, val_idx in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01))
        clf.fit(Xtr[fit_idx], y[fit_idx])
        p[val_idx] = clf.predict_proba(Xtr[val_idx])
        pt += clf.predict_proba(Xte) / 5
    s = balanced_accuracy_score(y, p.argmax(1))
    print(f"frozen {name} OOF={s:.4f}", flush=True)
    frz_probs.append((p, pt))
    del Xtr, Xte

# ---------- Part 3: ensemble ----------
strategies = [(ft_score, ft_test, "finetune")]
base_p, base_t = frz_probs[0]
large_p, large_t = frz_probs[1]
strategies.append((balanced_accuracy_score(y, large_p.argmax(1)), large_t, "frozen_large"))
frz_mix_p = 0.5 * base_p + 0.5 * large_p
frz_mix_t = 0.5 * base_t + 0.5 * large_t
strategies.append((balanced_accuracy_score(y, frz_mix_p.argmax(1)), frz_mix_t, "frozen_mix"))
for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    p = w * ft_oof + (1 - w) * frz_mix_p
    pt = w * ft_test + (1 - w) * frz_mix_t
    s = balanced_accuracy_score(y, p.argmax(1))
    print(f"MIX finetune{w:.1f}+frozen{1-w:.1f}: OOF={s:.4f}", flush=True)
    strategies.append((s, pt, f"mix_ft{w}"))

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
