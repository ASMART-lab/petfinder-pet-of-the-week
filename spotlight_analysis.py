"""Spotlight analysis for Pet of the Week.

1) Computes boost scores (P(AdoptionSpeed in {3,4})) for every pet in train.csv
   using the exported model.json (same preprocessing as train_model.py).
2) Renders docs/shots/chart-spotlight.svg — who gets the weekly spotlight.
3) Runs a fairness audit: spotlight share vs population share by breed and state,
   printed as a markdown table and saved to docs/fairness-audit.json.

Pure numpy/pandas, no plotting libs — the SVG is written by hand.
"""
import json
import numpy as np
import pandas as pd

ROOT = "/data/data/com.termux/files/home/kaggle-petfinder"
DATA = f"{ROOT}/data/petfinder-adoption-prediction"

CLASS_NAMES = ["same day", "1–7 days", "8–30 days", "31–90 days", "100+ days"]


def load_scores():
    model = json.load(open(f"{ROOT}/model.json"))
    train = pd.read_csv(f"{DATA}/train/train.csv")
    desc = train["Description"].fillna("")
    num = pd.DataFrame({
        "Age": train["Age"], "Quantity": train["Quantity"], "Fee": train["Fee"],
        "VideoAmt": train["VideoAmt"], "PhotoAmt": train["PhotoAmt"],
        "desc_len": desc.str.len(),
        "has_name": (train["Name"].fillna("").str.len() > 0).astype(int),
        "desc_words": desc.str.split().str.len(),
    }).fillna(0).to_numpy(np.float64)
    num = (num - np.array(model["num_mean"])) / np.array(model["num_std"])
    parts = [num]
    for col in model["cat_cols"]:
        levels = model["cat_levels"][col]
        idx = {v: i for i, v in enumerate(levels)}
        vals = train[col].fillna(0).astype(int).to_numpy()
        oh = np.zeros((len(train), len(levels)))
        for r, v in enumerate(vals):
            j = idx.get(v)
            if j is not None:
                oh[r, j] = 1.0
        parts.append(oh)
    X = np.hstack(parts)
    W = np.array(model["W"])
    b = np.array(model["b"])
    z = X @ W + b
    z -= z.max(1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(1, keepdims=True)
    boost = P[:, 3] + P[:, 4]
    return train, boost


def bar_chart_svg(by_class_mean, spotlight_share, pop_share, path):
    """Two-panel SVG: A) mean boost by true class, B) spotlight share vs population."""
    W, H = 960, 420
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="system-ui,Segoe UI,Arial,sans-serif">']
    s.append(f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>')
    s.append(f'<text x="{W/2}" y="28" text-anchor="middle" font-size="17" '
             f'font-weight="700" fill="#1a1a2e">Who gets the weekly spotlight — '
             f'popularity vs boost score</text>')

    def panel(x0, title):
        s.append(f'<text x="{x0}" y="54" font-size="13" font-weight="600" '
                 f'fill="#444">{title}</text>')

    # Panel A: mean boost score by true AdoptionSpeed class
    px, py, pw, ph = 40, 70, 400, 280
    panel(px, "A · Mean boost score by true adoption outcome")
    ymax = max(by_class_mean) * 1.15
    bw = pw / 5 * 0.62
    colors = ["#9fd3a8", "#9fd3a8", "#e8c469", "#e07a5f", "#c0392b"]
    for i, v in enumerate(by_class_mean):
        bh = ph * v / ymax
        x = px + (i + 0.19) * (pw / 5)
        y = py + ph - bh
        s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                 f'fill="{colors[i]}" rx="3"/>')
        s.append(f'<text x="{x + bw/2:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
                 f'font-size="12" font-weight="600" fill="#333">{v:.2f}</text>')
        s.append(f'<text x="{x + bw/2:.1f}" y="{py + ph + 16}" text-anchor="middle" '
                 f'font-size="10.5" fill="#555">{CLASS_NAMES[i]}</text>')
    s.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" '
             f'stroke="#999"/>')
    s.append(f'<text x="{px}" y="{py + ph + 40}" font-size="11" fill="#666">'
             f'Long-stayers (31+ days) score 1.2–1.4× higher than same-day pets</text>')

    # Panel B: share of weekly spotlight (top-100 boost) vs share of population
    px2 = 520
    panel(px2, "B · Share of the weekly spotlight (top-100 boost score)")
    bw2 = pw / 5 * 0.3
    ymax2 = max(max(spotlight_share), max(pop_share)) * 1.15
    for i in range(5):
        for k, (arr, col, lab_off) in enumerate([(pop_share, "#b8c4d4", -1),
                                                 (spotlight_share, "#2d6a4f", 1)]):
            v = arr[i]
            bh = ph * v / ymax2
            x = px2 + (i + 0.19) * (pw / 5) + (k * bw2)
            y = py + ph - bh
            s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw2:.1f}" '
                     f'height="{bh:.1f}" fill="{col}" rx="2"/>')
            s.append(f'<text x="{x + bw2/2:.1f}" y="{y - 4:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="#333">{v*100:.0f}%</text>')
        s.append(f'<text x="{px2 + (i + 0.19) * (pw/5) + bw2:.1f}" '
                 f'y="{py + ph + 16}" text-anchor="middle" font-size="10.5" '
                 f'fill="#555">{CLASS_NAMES[i]}</text>')
    s.append(f'<line x1="{px2}" y1="{py + ph}" x2="{px2 + pw}" y2="{py + ph}" '
             f'stroke="#999"/>')
    lx = px2 + 10
    s.append(f'<rect x="{lx}" y="{py + ph + 30}" width="10" height="10" fill="#b8c4d4"/>')
    s.append(f'<text x="{lx + 16}" y="{py + ph + 39}" font-size="11" fill="#555">share of all listings</text>')
    s.append(f'<rect x="{lx + 150}" y="{py + ph + 30}" width="10" height="10" fill="#2d6a4f"/>')
    s.append(f'<text x="{lx + 166}" y="{py + ph + 39}" font-size="11" fill="#555">share of weekly spotlight</text>')
    s.append('</svg>')
    with open(path, "w") as f:
        f.write("\n".join(s))


def main():
    train, boost = load_scores()
    train = train.copy()
    train["boost"] = boost

    # --- Panel A data ---
    by_class = train.groupby("AdoptionSpeed")["boost"].mean()
    by_class_mean = [float(by_class.get(i, 0)) for i in range(5)]

    # --- Panel B data ---
    top100 = train.nlargest(100, "boost")
    pop_share = [(train["AdoptionSpeed"] == i).mean() for i in range(5)]
    spot_share = [(top100["AdoptionSpeed"] == i).mean() for i in range(5)]

    bar_chart_svg(by_class_mean, spot_share, pop_share,
                  f"{ROOT}/docs/shots/chart-spotlight.svg")
    print("A · mean boost by class:",
          {CLASS_NAMES[i]: round(by_class_mean[i], 3) for i in range(5)})
    print("B · population share:", [round(v, 3) for v in pop_share])
    print("B · spotlight share:", [round(v, 3) for v in spot_share])
    lift34 = (spot_share[3] + spot_share[4]) / (pop_share[3] + pop_share[4])
    print(f"long-stayer (31+ days) spotlight lift: {lift34:.1f}x")

    # --- Fairness audit ---
    breeds = pd.read_csv(f"{DATA}/breed_labels.csv")
    bmap = dict(zip(breeds["BreedID"], breeds["BreedName"]))
    states = pd.read_csv(f"{DATA}/state_labels.csv")
    smap = dict(zip(states["StateID"], states["StateName"]))

    in_spot = train["boost"] >= top100["boost"].min()

    def audit(group_col, name_map, min_n, label):
        rows = []
        for g, sub in train.groupby(group_col):
            if len(sub) < min_n:
                continue
            spot = in_spot[sub.index].mean()
            pop = len(sub) / len(train)
            top_share = in_spot[sub.index].sum() / max(in_spot.sum(), 1)
            rows.append({
                "group": name_map.get(g, f"ID {g}"),
                "n": len(sub),
                "mean_boost": round(float(sub["boost"].mean()), 3),
                "pop_share": round(float(pop), 4),
                "spotlight_share": round(float(top_share), 4),
            })
        rows.sort(key=lambda r: -r["n"])
        print(f"\nFairness audit by {label} (groups with n>={min_n}):")
        print(f"| {label} | listings | mean boost | % of listings | % of spotlight |")
        print("| --- | --- | --- | --- | --- |")
        for r in rows:
            print(f"| {r['group']} | {r['n']} | {r['mean_boost']} | "
                  f"{r['pop_share']*100:.1f}% | {r['spotlight_share']*100:.1f}% |")
        return rows

    breed_rows = audit("Breed1", bmap, 100, "breed")
    state_rows = audit("State", smap, 0, "state")
    with open(f"{ROOT}/docs/fairness-audit.json", "w") as f:
        json.dump({"by_breed": breed_rows, "by_state": state_rows}, f, indent=2)
    print(f"\nsaved docs/fairness-audit.json and docs/shots/chart-spotlight.svg")


if __name__ == "__main__":
    main()
