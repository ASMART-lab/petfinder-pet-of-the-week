"""Weekly email digest generator for Pet of the Week.

Reads docs/pets.json + docs/model.json, scores every pet with the same
client-side model, and renders a ready-to-send HTML email:
"Pets near you who keep being skipped" — top-N long-stayers with photos,
boost scores and donate links.

Output: docs/digest-sample.html (a real rendered sample of the weekly email).
In production this would run as a cron job on any free tier (GitHub Actions)
and send via an email API (SendGrid/Mailgun free tier) — still $0/month.
"""
import json

ROOT = "/data/data/com.termux/files/home/kaggle-petfinder"
BASE = "https://asmart-lab.github.io/petfinder-pet-of-the-week"
TOP_N = 5


def sigmoid_softmax(logits):
    m = max(logits)
    e = [pow(2.718281828459045, z - m) for z in logits]
    s = sum(e)
    return [v / s for v in e]


def boost(pet, model):
    x = []
    for i, c in enumerate(model["num_cols"]):
        v = pet.get(c, pet["f"].get(c, 0)) or 0
        x.append((v - model["num_mean"][i]) / model["num_std"][i])
    for c in model["cat_cols"]:
        v = pet["f"].get(c, 0)
        x.extend(1.0 if v == lv else 0.0 for lv in model["cat_levels"][c])
    logits = []
    for j in range(model["n_classes"]):
        z = model["b"][j]
        for i, xi in enumerate(x):
            z += xi * model["W"][i][j]
        logits.append(z)
    p = sigmoid_softmax(logits)
    return p[3] + p[4]


def card(p):
    pct = round(p["boost"] * 100)
    desc = (p.get("Description") or "")[:180]
    return f"""
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0"
           style="margin:0 0 24px;border:1px solid #e8e8e8;border-radius:12px;overflow:hidden">
      <tr>
        <td width="140">
          <img src="{BASE}/{p['photo']}" width="140" height="140" alt="{p['Name']}"
               style="display:block;object-fit:cover">
        </td>
        <td style="padding:14px 16px;vertical-align:top;font-family:Arial,sans-serif">
          <div style="font-size:11px;letter-spacing:.08em;text-transform:uppercase;
                      color:#2d6a4f;font-weight:700">Waiting the longest</div>
          <div style="font-size:20px;font-weight:700;color:#1a1a2e;margin:2px 0">
            {p['Name']}</div>
          <div style="font-size:12px;color:#777;margin-bottom:6px">
            {p['Breed']} · {p['TypeName']} · {p['State']}</div>
          <div style="font-size:13px;color:#444;line-height:1.4;margin-bottom:8px">
            {desc}&hellip;</div>
          <div style="font-size:12px;color:#888;margin-bottom:8px">
            Chance of waiting over a month: <b>{pct}%</b></div>
          <a href="{BASE}/?pet={p['PetID']}"
             style="display:inline-block;background:#2d6a4f;color:#ffffff;
                    text-decoration:none;padding:9px 18px;border-radius:8px;
                    font-size:14px;font-weight:600">Donate to {p['Name']}</a>
        </td>
      </tr>
    </table>"""


def main():
    model = json.load(open(f"{ROOT}/docs/model.json"))
    pets = json.load(open(f"{ROOT}/docs/pets.json"))
    for p in pets:
        p["boost"] = boost(p, model)
    top = sorted(pets, key=lambda p: -p["boost"])[:TOP_N]

    cards = "\n".join(card(p) for p in top)
    html = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8">
<title>Pet of the Week — weekly digest</title></head>
<body style="margin:0;background:#f4f4f4;padding:24px 0">
  <div style="max-width:560px;margin:0 auto;background:#ffffff;border-radius:12px;
              padding:24px;font-family:Arial,sans-serif">
    <h1 style="font-size:22px;color:#1a1a2e;margin:0 0 4px">
      Pets near you who keep being skipped</h1>
    <p style="font-size:13px;color:#777;margin:0 0 20px">
      Your weekly Pet of the Week digest — {TOP_N} pets our model thinks will
      wait the longest without your help.</p>
    {cards}
    <p style="font-size:12px;color:#999;text-align:center;margin-top:16px">
      You are receiving this because you subscribed to Pet of the Week.<br>
      <a href="{BASE}" style="color:#2d6a4f">Open the full gallery</a> ·
      <a href="{BASE}" style="color:#999">Unsubscribe</a>
    </p>
  </div>
</body>
</html>"""
    out = f"{ROOT}/docs/digest-sample.html"
    with open(out, "w") as f:
        f.write(html)
    print(f"saved {out}")
    for p in top:
        print(f"  {p['Name']:<12} boost {p['boost']:.3f}  {p['Breed']}, {p['State']}")


if __name__ == "__main__":
    main()
