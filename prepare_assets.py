#!/usr/bin/env python3
"""1) Normalize pet photos to uniform 600x450 (4:3) center-crop.
2) Fetch real US pet-product photos from Wikimedia Commons into docs/products/."""
import json, os, time, urllib.parse, urllib.request
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(ROOT, "demo")
PHOTOS = os.path.join(DEMO, "photos")
PROD = os.path.join(DEMO, "products")
os.makedirs(PROD, exist_ok=True)
UA = {"User-Agent": "petfinder-ai-fur-good-docs/1.0 (kaggle hackathon demo)"}

def crop_to(path, out, ratio, size):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    cur = w / h
    if cur > ratio:  # too wide -> crop sides
        nw = int(h * ratio); x = (w - nw) // 2; im = im.crop((x, 0, x + nw, h))
    else:            # too tall -> bias crop toward upper part (faces)
        nh = int(w / ratio); y = max(0, int((h - nh) * 0.25)); im = im.crop((0, y, w, y + nh))
    im.resize(size, Image.LANCZOS).save(out, "JPEG", quality=85)

# --- 1) pet photos -> uniform 4:3 600x450 ---
n = 0
for fn in sorted(os.listdir(PHOTOS)):
    if fn.endswith(".jpg"):
        p = os.path.join(PHOTOS, fn)
        crop_to(p, p, 4 / 3, (600, 450)); n += 1
print(f"normalized {n} pet photos to 600x450")

# --- 2) product photos ---
PRODUCTS = [
    # toys
    {"id": "t1", "cat": "toys", "brand": "KONG", "name": "Classic Dog Toy", "price": 13, "rating": 4.8, "q": ["KONG dog toy", "dog toy"]},
    {"id": "t2", "cat": "toys", "brand": "Chuckit!", "name": "Ultra Ball, 2-pack", "price": 9, "rating": 4.7, "q": "dog tennis ball"},
    {"id": "t3", "cat": "toys", "brand": "Nylabone", "name": "DuraChew Bone", "price": 8, "rating": 4.5, "q": ["dog chewing bone", "dog bone"]},
    {"id": "t4", "cat": "toys", "brand": "Cat Dancer", "name": "Wand Toy", "price": 4, "rating": 4.6, "q": ["cat toy", "cat playing"]},
    {"id": "t5", "cat": "toys", "brand": "Outward Hound", "name": "Hide-A-Squirrel Puzzle", "price": 15, "rating": 4.6, "q": "dog plush toy"},
    # food
    {"id": "f1", "cat": "food", "brand": "Blue Buffalo", "name": "Life Protection, 5 lb", "price": 17, "rating": 4.7, "q": ["dry dog food", "pet food"]},
    {"id": "f2", "cat": "food", "brand": "Purina ONE", "name": "Natural Cat Food, 3.5 lb", "price": 14, "rating": 4.6, "q": ["cat food", "pet food bowl"]},
    {"id": "f3", "cat": "food", "brand": "Fancy Feast", "name": "Wet Cat Food, 12-pack", "price": 9, "rating": 4.8, "q": ["canned pet food", "pet food can"]},
    {"id": "f4", "cat": "food", "brand": "Greenies", "name": "Dental Treats, 12 oz", "price": 15, "rating": 4.8, "q": ["dog treats", "dog snack"]},
    {"id": "f5", "cat": "food", "brand": "Milk-Bone", "name": "Original Biscuits, 24 oz", "price": 6, "rating": 4.7, "q": ["dog biscuit", "dog food", "cookie"]},
    # accessories
    {"id": "a1", "cat": "accessories", "brand": "Frisco", "name": "Orthopedic Pet Bed", "price": 28, "rating": 4.6, "q": ["dog bed", "dog sleeping basket"]},
    {"id": "a2", "cat": "accessories", "brand": "PetSafe", "name": "Easy Walk Harness", "price": 19, "rating": 4.4, "q": ["dog harness", "dog with harness"]},
    {"id": "a3", "cat": "accessories", "brand": "Blue-9", "name": "Reflective Leash, 6 ft", "price": 15, "rating": 4.5, "q": ["dog collar", "leash"]},
    {"id": "a4", "cat": "accessories", "brand": "Frisco", "name": "Slow Feeder Bowl", "price": 12, "rating": 4.5, "q": ["dog bowl"]},
    {"id": "a5", "cat": "accessories", "brand": "Frisco", "name": "Cat Tree & Scratcher", "price": 34, "rating": 4.6, "q": ["cat tree", "scratching post"]},
]

def get_json(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 and i < tries - 1:
                time.sleep(5 * (i + 1)); continue
            raise
    return {}

def search_image(query):
    url = ("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": query,
        "srnamespace": "6", "srlimit": "8", "format": "json"}))
    hits = get_json(url).get("query", {}).get("search", [])
    for h in hits:
        t = h["title"]
        if t.lower().endswith((".jpg", ".jpeg", ".png")):
            iu = ("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query", "titles": t, "prop": "imageinfo",
                "iiprop": "url|size", "iiurlwidth": "500", "format": "json"}))
            pages = get_json(iu).get("query", {}).get("pages", {})
            ii = list(pages.values())[0].get("imageinfo", [{}])[0]
            if ii.get("thumburl") and ii.get("width", 0) >= 300 and ii.get("height", 0) >= 300:
                return ii["thumburl"], ii.get("descriptionurl", "")
    return None, None

results = []
for p in PRODUCTS:
    out = os.path.join(PROD, p["id"] + ".jpg")
    if os.path.exists(out):
        p["img"] = "products/" + p["id"] + ".jpg"; results.append(p)
        print("have", p["id"]); continue
    try:
        thumb = desc = None
        for q in (p["q"] if isinstance(p["q"], list) else [p["q"]]):
            thumb, desc = search_image(q)
            time.sleep(2)
            if thumb:
                break
        if not thumb:
            print("NO IMAGE for", p["id"], p["q"]); p["img"] = None; results.append(p); continue
        req = urllib.request.Request(thumb, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
            f.write(r.read())
        crop_to(out, out, 1.0, (400, 400))
        p["img"] = "products/" + p["id"] + ".jpg"
        p["src"] = desc
        print("ok", p["id"], p["brand"])
    except Exception as e:
        print("FAIL", p["id"], e); p["img"] = None
    results.append(p)

json.dump(results, open(os.path.join(DEMO, "products.json"), "w"), ensure_ascii=False, indent=1)
print("products.json written,", sum(1 for p in results if p.get("img")), "with photos")
