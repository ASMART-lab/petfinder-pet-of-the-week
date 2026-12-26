"""Tabular baseline for PetFinder.ai Fur Good (QWK metric) - runs on Kaggle."""
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found"
    return hits[0]


train = pd.read_csv(find("train.csv"))
test = pd.read_csv(find("test.csv"))

TARGET = "AdoptionSpeed"
CAT_COLS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
            "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
            "Health", "State", "RescuerID"]
NUM_COLS = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]


def add_features(df):
    df = df.copy()
    df["Name_len"] = df["Name"].fillna("").astype(str).str.len()
    df["Has_name"] = df["Name"].notna().astype(int)
    df["Desc_len"] = df["Description"].fillna("").astype(str).str.len()
    df["Pure_breed"] = (df["Breed2"] == 0).astype(int)
    df["Is_free"] = (df["Fee"] == 0).astype(int)
    return df


train = add_features(train)
test = add_features(test)

features = CAT_COLS + NUM_COLS + ["Name_len", "Has_name", "Desc_len", "Pure_breed", "Is_free"]

full = pd.concat([train[features], test[features]], ignore_index=True)
for c in CAT_COLS:
    full[c] = full[c].fillna(-1).astype(str)
    full[c], _ = pd.factorize(full[c])
X = full.iloc[:len(train)].reset_index(drop=True)
X_test = full.iloc[len(train):].reset_index(drop=True)
y = train[TARGET].values


def fit_model(Xtr, ytr):
    m = lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=63,
                          subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
                          n_jobs=-1, verbose=-1)
    m.fit(Xtr, ytr)
    return m


def optimize_thresholds(oof, y):
    best_t = [0.5, 1.5, 2.5, 3.5]
    best_k = cohen_kappa_score(y, np.digitize(oof, best_t), weights="quadratic")
    for _ in range(60):
        improved = False
        for i in range(4):
            for delta in np.linspace(-0.3, 0.3, 25):
                t = best_t.copy()
                t[i] += delta
                if any(t[j] >= t[j + 1] for j in range(3)):
                    continue
                k = cohen_kappa_score(y, np.digitize(oof, t), weights="quadratic")
                if k > best_k:
                    best_k, best_t = k, t
                    improved = True
        if not improved:
            break
    return best_t, best_k


kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(train))
test_preds = np.zeros(len(test))

for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
    m = fit_model(X.iloc[tr_idx], y[tr_idx])
    oof[val_idx] = m.predict(X.iloc[val_idx])
    test_preds += m.predict(X_test) / kf.n_splits
    print(f"fold {fold} done", flush=True)

thresholds, qwk = optimize_thresholds(oof, y)
print(f"OOF QWK={qwk:.4f}  thresholds={np.round(thresholds, 3)}")

pred_labels = np.digitize(test_preds, thresholds)
sub = pd.DataFrame({"PetID": test["PetID"], "AdoptionSpeed": pred_labels.astype(int)})
sub.to_csv("submission.csv", index=False)
print(sub["AdoptionSpeed"].value_counts().sort_index())
print("saved submission.csv")
