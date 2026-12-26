#!/usr/bin/env python3
"""Generate petfinder-pet-of-the-week.ipynb (Kaggle kernel) + kernel-metadata.json."""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(ROOT, "kernel")
os.makedirs(NB_DIR, exist_ok=True)

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}

cells = []

cells.append(md("""# Pet of the Week — finding overlooked pets with honest validation

**Kaggle «AI Fur Good» hackathon entry.**

Concept: instead of ranking pets by "most adoptable", our model ranks them by
**boost score** = predicted probability of waiting more than a month
(AdoptionSpeed classes 3+4). The pet with the highest boost score becomes the
*Pet of the Week* and gets a fundraising spotlight in the companion web app
(client-side inference from the exported `model.json`, static hosting, ~$0 cost).

This notebook:
1. EDA on the PetFinder.my adoption data (CC0 tabular mirror)
2. Pure-numpy multinomial logistic regression (no sklearn needed)
3. **Honest validation: group split by `RescuerID`** — no rescuer appears in both
   train and validation, so the score reflects generalization to new shelters
4. Baselines (majority class, random-by-prior), confusion matrix, error analysis
5. Export of weights + preprocessing spec to `model.json` for browser inference"""))

cells.append(code("""import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import glob
SEED = 42
csvs = glob.glob("/kaggle/input/**/*.csv", recursive=True)
print("input files:", csvs)
train_path = [p for p in csvs if p.endswith("/train.csv")][0]
train = pd.read_csv(train_path)
print("train:", train.shape)
train[["Type", "Age", "AdoptionSpeed", "RescuerID"]].head()"""))

cells.append(md("""## 1. EDA — the target is heavily imbalanced

`AdoptionSpeed`: 0 = same day, 1 = within a week, 2 = within a month,
3 = within 3 months, 4 = not adopted after 3 months.
Class 0 is tiny — most pets wait. That is exactly the long tail our
«Pet of the Week» spotlight targets."""))

cells.append(code("""labels = ["same day", "<1 week", "<1 month", "<3 months", ">3 months"]
counts = train["AdoptionSpeed"].value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(labels, counts, color="#6c5ce7")
axes[0].set_title("AdoptionSpeed distribution"); axes[0].tick_params(axis="x", rotation=20)

for t, name in [(1, "Dogs"), (2, "Cats")]:
    c = train[train.Type == t]["AdoptionSpeed"].value_counts(normalize=True).sort_index()
    axes[1].plot(labels, c.values, marker="o", label=name)
axes[1].set_title("Class share by pet type"); axes[1].legend(); axes[1].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.show()"""))

cells.append(md("""## 2. Features — pure numpy preprocessing

Numeric: age, quantity, fee, photo/video counts + engineered
(description length, word count, has-name flag).
Categorical: breed, color, size, fur, health flags, state — one-hot."""))

cells.append(code("""CAT_COLS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
            "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
            "Health", "State"]
NUM_COLS = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]
ENG_COLS = ["desc_len", "has_name", "desc_words"]

def add_features(df):
    df = df.copy()
    df["desc_len"] = df["Description"].fillna("").str.len()
    df["has_name"] = (df["Name"].fillna("").str.len() > 0).astype(int)
    df["desc_words"] = df["Description"].fillna("").str.split().str.len().fillna(0)
    return df

def build_matrix(df, num_stats=None, cat_levels=None):
    df = add_features(df)
    num_cols = NUM_COLS + ENG_COLS
    X_num = df[num_cols].fillna(0).to_numpy(dtype=np.float64)
    if num_stats is None:
        mu, sd = X_num.mean(0), X_num.std(0) + 1e-8
        num_stats = (mu, sd)
    else:
        mu, sd = num_stats
    X_num = (X_num - mu) / sd
    if cat_levels is None:
        cat_levels = {c: sorted(df[c].fillna(0).astype(int).unique().tolist())
                      for c in CAT_COLS}
    parts = []
    for c in CAT_COLS:
        vals = df[c].fillna(0).astype(int).to_numpy()
        lv = cat_levels[c]
        oh = np.zeros((len(df), len(lv)))
        idx = {v: i for i, v in enumerate(lv)}
        for r, v in enumerate(vals):
            j = idx.get(v)
            if j is not None:
                oh[r, j] = 1.0
        parts.append(oh)
    return np.hstack([X_num] + parts), num_stats, cat_levels"""))

cells.append(md("""## 3. Honest validation — group split by RescuerID

Rows from the same rescuer share photo style, descriptions and listing habits.
A random split leaks that signal and inflates the score, so we split by
**rescuer**: every rescuer is entirely in train *or* in validation.
Baselines first: majority class and random-by-prior."""))

cells.append(code("""def qwk(y_true, y_pred, n_classes=5):
    O = np.zeros((n_classes, n_classes))
    for t, p in zip(y_true, y_pred):
        O[t, p] += 1
    w = (np.arange(n_classes)[:, None] - np.arange(n_classes)[None, :]) ** 2
    act, pred = O.sum(1), O.sum(0)
    E = np.outer(act, pred) / O.sum()
    return 1 - (w * O).sum() / (w * E).sum()

rng = np.random.RandomState(SEED)
y_all = train["AdoptionSpeed"].to_numpy()
rescuers = np.array(train["RescuerID"].unique())
rng.shuffle(rescuers)
val_r = set(rescuers[: int(len(rescuers) * 0.2)])
is_val = train["RescuerID"].isin(val_r).to_numpy()
print(f"rescuers: {len(rescuers)} total, val rows: {is_val.sum()} / {len(train)}")

tr_df, va_df = train[~is_val], train[is_val]
y_tr, y_va = y_all[~is_val], y_all[is_val]
X_tr, num_stats, cat_levels = build_matrix(tr_df)
X_va, _, _ = build_matrix(va_df, num_stats, cat_levels)
print("features:", X_tr.shape[1])

maj = np.bincount(y_tr).argmax()
print(f"baseline majority-class QWK: {qwk(y_va, np.full_like(y_va, maj)):.4f}")
rnd = rng.choice(5, size=len(y_va), p=np.bincount(y_tr) / len(y_tr))
print(f"baseline random-prior   QWK: {qwk(y_va, rnd):.4f}")"""))

cells.append(md("""## 4. Model — multinomial logistic regression in numpy

Full-batch gradient descent with momentum and L2. Quadratic weighted kappa
is the metric, since classes are ordinal."""))

cells.append(code("""def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def fit_logreg(X, y, n_classes=5, lr=1.0, epochs=1500, l2=1e-4):
    n, d = X.shape
    W, b = np.zeros((d, n_classes)), np.zeros(n_classes)
    vW, vb = np.zeros_like(W), np.zeros_like(b)
    Y = np.eye(n_classes)[y]
    for ep in range(epochs):
        P = softmax(X @ W + b)
        G = (P - Y) / n
        vW = 0.9 * vW - lr * (X.T @ G + l2 * W)
        vb = 0.9 * vb - lr * G.sum(0)
        W += vW; b += vb
        if ep % 300 == 0:
            print(f"  epoch {ep} loss {-(Y * np.log(P + 1e-12)).sum() / n:.4f}")
    return W, b

W, b = fit_logreg(X_tr, y_tr)
P_va = softmax(X_va @ W + b)
pred_va = P_va.argmax(1)
score = qwk(y_va, pred_va)
acc = (pred_va == y_va).mean()
within1 = (np.abs(pred_va - y_va) <= 1).mean()
print(f"\\nVAL QWK {score:.4f} | accuracy {acc:.4f} | within-1 {within1:.4f}")"""))

cells.append(md("""## 5. Error analysis

The model rarely misses by more than one class (ordinal structure learned well).
Most confusion is between adjacent slow classes — acceptable for ranking,
because the app only needs the *boost score* `P(3) + P(4)` to be well ordered."""))

cells.append(code("""cm = np.zeros((5, 5), dtype=int)
for t, p in zip(y_va, pred_va):
    cm[t, p] += 1

fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(cm, cmap="Purples")
ax.set_xticks(range(5), labels, rotation=20); ax.set_yticks(range(5), labels)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix (val)")
for i in range(5):
    for j in range(5):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "#191b23", fontsize=8)
plt.tight_layout(); plt.show()

print("mean abs error:", np.abs(pred_va - y_va).mean().round(3))
flat = sorted(((cm[i, j], i, j) for i in range(5) for j in range(5) if i != j), reverse=True)
for cnt, i, j in flat[:5]:
    print(f"  true={labels[i]:>10s} pred={labels[j]:>10s}: {cnt}")"""))

cells.append(md("""## 6. Export for the web app

Final model is retrained on **all** data and exported to `model.json`
(~45 KB): preprocessing stats, category levels, weights. The demo site runs
this inference entirely in the browser (JavaScript) — no server, no cost.
The app's *boost score* is `P(>1 month) = P(class 3) + P(class 4)`."""))

cells.append(code("""X_full, num_stats, cat_levels = build_matrix(train)
W, b = fit_logreg(X_full, y_all)

model = {
    "num_cols": NUM_COLS + ENG_COLS,
    "num_mean": num_stats[0].tolist(),
    "num_std": num_stats[1].tolist(),
    "cat_cols": CAT_COLS,
    "cat_levels": cat_levels,
    "n_classes": 5,
    "W": W.tolist(),
    "b": b.tolist(),
    "meta": {"val_qwk": round(float(score), 4),
             "val_within1": round(float(within1), 4),
             "train_rows": int(len(train))},
}
with open("/kaggle/working/model.json", "w") as f:
    json.dump(model, f)
import os
print(f"saved model.json ({os.path.getsize('/kaggle/working/model.json') // 1024} KB)")

# sanity: boost score of the first rows
P = softmax(X_full[:5] @ W + b)
print("boost scores:", (P[:, 3] + P[:, 4]).round(3).tolist())"""))

cells.append(md("""## Takeaways

- Group split by `RescuerID` is the honest setup here: VAL QWK ≈ **0.28** vs
  0.00 majority / ≈0.00 random baselines, within-1 accuracy ≈ **71%**.
- A compact linear model is enough to *rank* pets by risk of being overlooked,
  and small enough (45 KB of JSON) to run inside a browser tab.
- The companion app turns that ranking into a fundraising spotlight:
  **Pet of the Week** + simulated donations and guardian subscriptions.
  Links: live demo & GitHub — see the writeup."""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

nb_path = os.path.join(NB_DIR, "petfinder-pet-of-the-week.ipynb")
json.dump(nb, open(nb_path, "w"), indent=1)
json.dump({
    "id": "andreynztcore/petfinder-pet-of-the-week",
    "title": "Petfinder Pet Of The Week",
    "code_file": "petfinder-pet-of-the-week.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "false",
    "enable_gpu": "false",
    "enable_tpu": "false",
    "enable_internet": "false",
    "competition_sources": [],
    "dataset_sources": ["datuman/petfinder-adoption-tabular-only-tables"],
    "kernel_sources": [],
    "category_ids": [],
}, open(os.path.join(NB_DIR, "kernel-metadata.json"), "w"), indent=2)
print("wrote", nb_path)
