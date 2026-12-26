#!/usr/bin/env python3
"""Download freely-licensed pet photos from Wikimedia Commons into docs/photos/
and assign them to pets in docs/pets.json (adds a "photo" field)."""
import json, os, re, sys, urllib.parse, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(ROOT, "demo")
PHOTOS = os.path.join(DEMO, "photos")
os.makedirs(PHOTOS, exist_ok=True)

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "petfinder-ai-fur-good-docs/1.0 (kaggle hackathon demo)"}

def api_get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

def list_category(cat, limit):
    out, cont = [], {}
    while len(out) < limit:
        params = {
            "action": "query", "generator": "categorymembers",
            "gcmtitle": cat, "gcmtype": "file", "gcmlimit": "50",
            "prop": "imageinfo", "iiprop": "url|size|extmetadata",
            "iiurlwidth": "600", "format": "json",
        }
        params.update(cont)
        data = api_get(params)
        for p in data.get("query", {}).get("pages", {}).values():
            ii = p.get("imageinfo", [{}])[0]
            if ii.get("thumburl") and ii.get("width", 0) >= 600:
                out.append({"title": p["title"], "thumb": ii["thumburl"],
                            "desc_url": ii.get("descriptionurl", "")})
        if "continue" in data:
            cont = data["continue"]
        else:
            break
    return out[:limit]

def download(url, path):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
        f.write(r.read())

def fetch_set(category, prefix, n):
    items = list_category(category, n * 3)
    got = []
    for it in items:
        if len(got) >= n:
            break
        fn = f"{prefix}{len(got):02d}.jpg"
        try:
            download(it["thumb"], os.path.join(PHOTOS, fn))
            got.append({"file": fn, "src": it["desc_url"]})
            print("ok", fn)
        except Exception as e:
            print("skip", it["title"], e, file=sys.stderr)
    return got

dogs = fetch_set("Category:Featured pictures of dogs", "dog", 16)
cats = fetch_set("Category:Featured pictures of cats", "cat", 12)

pets_path = os.path.join(DEMO, "pets.json")
pets = json.load(open(pets_path))
di = ci = 0
for p in pets:
    if p["Type"] == 1:
        p["photo"] = "photos/" + dogs[di % len(dogs)]["file"]; di += 1
    else:
        p["photo"] = "photos/" + cats[ci % len(cats)]["file"]; ci += 1
json.dump(pets, open(pets_path, "w"), ensure_ascii=False, indent=1)

credits = {"source": "Wikimedia Commons featured pictures (freely licensed)",
           "dogs": dogs, "cats": cats}
json.dump(credits, open(os.path.join(PHOTOS, "credits.json"), "w"), indent=1)
print(f"assigned {di} dog / {ci} cat photos, saved credits.json")
