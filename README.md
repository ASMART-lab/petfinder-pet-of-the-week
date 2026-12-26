# Pet of the Week — AI-powered fundraising for shelter pets

Kaggle «AI Fur Good» hackathon project ($50k, PetFinder.my data).

**Live demo:** https://asmart-lab.github.io/petfinder-pet-of-the-week/
**Kaggle notebook:** https://www.kaggle.com/code/andreynztcore/petfinder-pet-of-the-week

## What it is

Millions of shelter pets wait months for adoption while a lucky few get all the
attention. «Pet of the Week» is a fundraising showcase that uses a machine
learning model (trained on PetFinder.my adoption data) to find the pets most
likely to be *overlooked* and puts one of them in the spotlight every week —
then converts that attention into money for shelters through four simulated
monetization flows:

- one-tap **donations** to a pet's shelter fund,
- a **guardian subscription** ($5/mo until adoption),
- **rewarded sponsor ads** ($0.10 credited to the pet per completed view),
- a **gift marketplace** (toys/food/accessories shipped to the shelter with a
  photo report on delivery).

## Model

- `train_model.py` — numpy-only multinomial logistic regression on tabular
  features, group split by `RescuerID`, validated **QWK 0.28** (within-1
  accuracy 71%). Same pipeline as the published Kaggle notebook (`kernel/`).
- The trained weights are exported to `docs/model.json`; the demo runs
  inference fully client-side in vanilla JS (`docs/app.js`) — no backend.

## Demo

Static site in `docs/` (also published via GitHub Pages from `/docs`):

- `index.html` + `app.js` — UI: hero pick, pet grid, filters, favorites,
  donation modal, marketplace, rewarded ads (all state in `localStorage`);
- `pets.json` — 80 real PetFinder.my pets with features + photos
  (Wikimedia Commons, see `docs/photos/credits.json`);
- `products.json` + `docs/products/` — marketplace items;
- `model.json` — exported weights.

Run locally: `sh serve.sh` → http://localhost:8080

## Repo layout

- `train_model.py`, `baseline*.py` — modeling
- `kernel/`, `make_notebook.py` — Kaggle notebook source + generator
- `docs/` — demo site (GitHub Pages)
- `prepare_assets.py`, `fetch_photos.py` — asset pipeline
- `writeup.md` — competition writeup draft

Data: PetFinder.my «Adoption Prediction» (CC0), via dataset
`datuman/petfinder-adoption-tabular-only-tables`. Not committed (see
`.gitignore`).
