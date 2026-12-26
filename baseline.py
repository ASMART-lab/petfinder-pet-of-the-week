"""Tabular baseline for petfinder-ai-fur-good (QWK metric, classes 0-4)."""
import numpy as np
import pandas as pd

DATA = "/data/data/com.termux/files/home/kaggle-petfinder/data/petfinder-adoption-prediction"

CAT_COLS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
            "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
            "Health", "State"]
NUM_COLS = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]


def add_features(df):
    df = df.copy()
    df["desc_len"] = df["Description"].fillna("").str.len()
    df["has_name"] = (df["Name"].fillna("").str.len() > 0).astype(int)
    df["desc_words"] = df["Description"].fillna("").str.split().str.len().fillna(0)
    return df


def build_matrix(train, test):
    train = add_features(train)
    test = add_features(test)
    num = NUM_COLS + ["desc_len", "has_name", "desc_words"]
    Xtr_num = train[num].fillna(0).to_numpy(dtype=np.float64)
    Xte_num = test[num].fillna(0).to_numpy(dtype=np.float64)
    mu, sd = Xtr_num.mean(0), Xtr_num.std(0) + 1e-8
    Xtr_num, Xte_num = (Xtr_num - mu) / sd, (Xte_num - mu) / sd

    def one_hot(df):
        parts = []
        for c in CAT_COLS:
            d = pd.get_dummies(df[c].fillna(0).astype(int), prefix=c)
            parts.append(d)
        return pd.concat(parts, axis=1)

    Xtr_cat = one_hot(train)
    Xte_cat = one_hot(test)
    Xtr_cat, Xte_cat = Xtr_cat.align(Xte_cat, join="outer", axis=1, fill_value=0)
    Xtr = np.hstack([Xtr_num, Xtr_cat.to_numpy(dtype=np.float64)])
    Xte = np.hstack([Xte_num, Xte_cat.to_numpy(dtype=np.float64)])
    return Xtr, Xte


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_logreg(X, y, n_classes=5, lr=1.0, epochs=2000, l2=1e-4):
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
        if ep % 400 == 0:
            loss = -(Y * np.log(P + 1e-12)).sum() / n
            acc = (P.argmax(1) == y).mean()
            print(f"epoch {ep} loss {loss:.4f} acc {acc:.4f}")
    return W, b


def qwk(y_true, y_pred, n_classes=5):
    O = np.zeros((n_classes, n_classes))
    for t, p in zip(y_true, y_pred):
        O[t, p] += 1
    w = np.zeros((n_classes, n_classes))
    for i in range(n_classes):
        for j in range(n_classes):
            w[i, j] = (i - j) ** 2
    act = O.sum(1)
    pred = O.sum(0)
    E = np.outer(act, pred) / O.sum()
    return 1 - (w * O).sum() / (w * E).sum()


def tune_thresholds(probs, y=None):
    """Convert class probs to ordinal predictions via cumulative thresholds."""
    cum = np.cumsum(probs, axis=1)[:, :-1]
    best_t, best_score = None, -1
    if y is None:
        t = np.array([0.5, 0.5, 0.5, 0.5])
        return t
    # greedy search over thresholds
    t = np.full(4, 0.5)
    grid = np.linspace(0.05, 0.95, 37)
    improved = True
    while improved:
        improved = False
        for k in range(4):
            cur = t[k]
            for cand in grid:
                t[k] = cand
                pred = (cum > t).sum(1)
                s = qwk(y, pred)
                if s > best_score:
                    best_score, cur, improved = s, cand, True
            t[k] = cur
    print("tuned thresholds:", t, "train QWK:", best_score)
    return t


def predict_ord(probs, t):
    cum = np.cumsum(probs, axis=1)[:, :-1]
    return (cum > t).sum(1)


def main():
    train = pd.read_csv(f"{DATA}/train/train.csv")
    test = pd.read_csv(f"{DATA}/test/test.csv")
    print("train", train.shape, "test", test.shape)
    Xtr, Xte = build_matrix(train, test)
    y = train["AdoptionSpeed"].to_numpy()
    print("features:", Xtr.shape[1])

    W, b = fit_logreg(Xtr, y)
    probs_tr = softmax(Xtr @ W + b)
    pred_tr = probs_tr.argmax(1)
    print("train QWK (argmax):", qwk(y, pred_tr))
    probs_te = softmax(Xte @ W + b)
    pred = probs_te.argmax(1)

    sub = pd.DataFrame({"PetID": test["PetID"], "AdoptionSpeed": pred.astype(int)})
    sub.to_csv("/data/data/com.termux/files/home/kaggle-petfinder/submission.csv", index=False)
    print(sub["AdoptionSpeed"].value_counts().sort_index())
    print("saved submission.csv")


if __name__ == "__main__":
    main()
