"""Train adoption-speed model with honest validation and export model.json.

Validation: group split by RescuerID (no rescuer leakage between train/val).
Model: multinomial logistic regression, pure numpy.
Export: model.json with weights + full preprocessing spec for browser inference.
"""
import json
import numpy as np
import pandas as pd

DATA = "/data/data/com.termux/files/home/kaggle-petfinder/data/petfinder-adoption-prediction"
OUT = "/data/data/com.termux/files/home/kaggle-petfinder/model.json"
SEED = 42

CAT_COLS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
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
    """Featurize. If stats/levels are None, derive them from df (fit mode)."""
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
    X = np.hstack([X_num] + parts)
    return X, num_stats, cat_levels


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_logreg(X, y, n_classes=5, lr=1.0, epochs=1500, l2=1e-4, log=False):
    n, d = X.shape
    W = np.zeros((d, n_classes))
    b = np.zeros(n_classes)
    vW = np.zeros_like(W)
    vb = np.zeros_like(b)
    mom = 0.9
    Y = np.eye(n_classes)[y]
    for ep in range(epochs):
        P = softmax(X @ W + b)
        G = (P - Y) / n
        vW = mom * vW - lr * (X.T @ G + l2 * W)
        vb = mom * vb - lr * G.sum(0)
        W += vW
        b += vb
        if log and ep % 300 == 0:
            loss = -(Y * np.log(P + 1e-12)).sum() / n
            print(f"  epoch {ep} loss {loss:.4f}")
    return W, b


def qwk(y_true, y_pred, n_classes=5):
    O = np.zeros((n_classes, n_classes))
    for t, p in zip(y_true, y_pred):
        O[t, p] += 1
    w = (np.arange(n_classes)[:, None] - np.arange(n_classes)[None, :]) ** 2
    act, pred = O.sum(1), O.sum(0)
    E = np.outer(act, pred) / O.sum()
    return 1 - (w * O).sum() / (w * E).sum()


def main():
    rng = np.random.RandomState(SEED)
    train = pd.read_csv(f"{DATA}/train/train.csv")
    y_all = train["AdoptionSpeed"].to_numpy()
    print("train", train.shape)

    # --- group split by RescuerID ---
    rescuers = np.array(train["RescuerID"].unique())
    rng.shuffle(rescuers)
    n_val_r = int(len(rescuers) * 0.2)
    val_r = set(rescuers[:n_val_r])
    is_val = train["RescuerID"].isin(val_r).to_numpy()
    print(f"rescuers: {len(rescuers)} total, val rows: {is_val.sum()} / {len(train)}")

    tr_df, va_df = train[~is_val], train[is_val]
    y_tr, y_va = y_all[~is_val], y_all[is_val]

    X_tr, num_stats, cat_levels = build_matrix(tr_df)
    X_va, _, _ = build_matrix(va_df, num_stats, cat_levels)
    print("features:", X_tr.shape[1])

    # --- baselines on val ---
    maj = np.bincount(y_tr).argmax()
    print(f"baseline majority-class QWK: {qwk(y_va, np.full_like(y_va, maj)):.4f}")
    rnd = rng.choice(5, size=len(y_va), p=np.bincount(y_tr) / len(y_tr))
    print(f"baseline random-prior   QWK: {qwk(y_va, rnd):.4f}")

    # --- train + validate ---
    print("training (validation run)...")
    W, b = fit_logreg(X_tr, y_tr, log=True)
    pred_va = softmax(X_va @ W + b).argmax(1)
    score = qwk(y_va, pred_va)
    print(f"VAL QWK (argmax): {score:.4f}")

    # --- error analysis ---
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(y_va, pred_va):
        cm[t, p] += 1
    print("confusion matrix (rows=true, cols=pred):")
    print(cm)
    acc = (pred_va == y_va).mean()
    within1 = (np.abs(pred_va - y_va) <= 1).mean()
    print(f"val accuracy {acc:.4f}, within-1 {within1:.4f}")
    off = np.abs(pred_va - y_va)
    print(f"mean abs error {off.mean():.3f}; worst confusions:")
    flat = [(cm[i, j], i, j) for i in range(5) for j in range(5) if i != j]
    for cnt, i, j in sorted(flat, reverse=True)[:5]:
        print(f"  true={i} pred={j}: {cnt}")

    # --- final model on ALL data for the demo ---
    print("training final model on full data...")
    X_full, num_stats, cat_levels = build_matrix(train)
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
        "meta": {
            "val_qwk": round(float(score), 4),
            "val_within1": round(float(within1), 4),
            "train_rows": int(len(train)),
        },
    }
    with open(OUT, "w") as f:
        json.dump(model, f)
    import os
    print(f"saved {OUT} ({os.path.getsize(OUT)//1024} KB)")


if __name__ == "__main__":
    main()
