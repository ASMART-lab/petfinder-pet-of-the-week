import numpy as np
import pandas as pd
from scipy.optimize import minimize

DATA = "data/petfinder-adoption-prediction"

train = pd.read_csv(f"{DATA}/train/train.csv")
test = pd.read_csv(f"{DATA}/test/test.csv")

num_cols = ["Type", "Age", "Gender", "MaturitySize", "FurLength", "Vaccinated",
            "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "VideoAmt",
            "PhotoAmt"]
cat_cols = ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State"]

def build(df, cat_maps=None):
    df = df.copy()
    df["Name_len"] = df["Name"].fillna("").str.len()
    df["Desc_len"] = df["Description"].fillna("").str.len()
    df["Has_name"] = df["Name"].notna().astype(float)
    df["Fee_free"] = (df["Fee"] == 0).astype(float)
    X_num = df[num_cols + ["Name_len", "Desc_len", "Has_name", "Fee_free"]].to_numpy(float)
    if cat_maps is None:
        cat_maps = {c: {v: i for i, v in enumerate(pd.concat([train[c], test[c]]).fillna(-1).unique())}
                    for c in cat_cols}
    onehots = []
    for c in cat_cols:
        m = cat_maps[c]
        idx = df[c].fillna(-1).map(m).to_numpy()
        oh = np.zeros((len(df), len(m)))
        oh[np.arange(len(df)), idx] = 1.0
        onehots.append(oh)
    return np.hstack([X_num] + onehots), cat_maps

X_all, cat_maps = build(train)
X_test, _ = build(test, cat_maps)
y = train["AdoptionSpeed"].to_numpy()

mu, sd = X_all[:, :len(num_cols)+4].mean(0), X_all[:, :len(num_cols)+4].std(0) + 1e-9
X_all[:, :len(num_cols)+4] = (X_all[:, :len(num_cols)+4] - mu) / sd
X_test[:, :len(num_cols)+4] = (X_test[:, :len(num_cols)+4] - mu) / sd

rng = np.random.default_rng(42)
idx = rng.permutation(len(X_all))
val_n = int(0.15 * len(X_all))
vi, ti = idx[:val_n], idx[val_n:]
X_tr, y_tr = X_all[ti], y[ti]
X_val, y_val = X_all[vi], y[vi]

n, d = X_tr.shape
K = 5
Xb_tr = np.hstack([X_tr, np.ones((len(X_tr), 1))])
Xb_val = np.hstack([X_val, np.ones((len(X_val), 1))])
Y = np.eye(K)[y_tr]

def loss(w):
    W = w.reshape(-1, K)
    Z = Xb_tr @ W
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z); P /= P.sum(1, keepdims=True)
    ll = -np.log(P[np.arange(n), y_tr] + 1e-12).mean() + 1e-3 * (W ** 2).sum()
    G = (Xb_tr.T @ (P - Y)) / n + 2e-3 * W
    return ll, G.ravel()

res = minimize(loss, np.zeros((d + 1) * K), jac=True, method="L-BFGS-B",
               options={"maxiter": 500})
W = res.x.reshape(-1, K)
print("train loss:", res.fun)

def qwk(a, b):
    a, b = np.asarray(a), np.asarray(b)
    O = np.zeros((K, K))
    for i, j in zip(a, b):
        O[i, j] += 1
    Wm = (np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2 / (K - 1) ** 2
    ha, hb = O.sum(1), O.sum(0)
    E = np.outer(ha, hb) / O.sum()
    return 1 - (Wm * O).sum() / (Wm * E).sum()

val_pred = (Xb_val @ W).argmax(1)
print(f"holdout quadratic kappa: {qwk(y_val, val_pred):.4f}")

W = res.x.reshape(-1, K)

Xb_test = np.hstack([X_test, np.ones((len(X_test), 1))])
pred = (Xb_test @ W).argmax(1)
sub = pd.DataFrame({"PetID": test["PetID"], "AdoptionSpeed": pred.astype(int)})
sub.to_csv("submission.csv", index=False)
print(sub["AdoptionSpeed"].value_counts().sort_index())
print("saved submission.csv", len(sub))
