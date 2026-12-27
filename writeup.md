# Pet of the Week — AI spotlight that fundraises for overlooked pets

## The problem

On PetFinder.my, thousands of pets wait months for adoption while a lucky few
are chosen within days. Shelters can't manually promote every long-stayer —
so the pets who need visibility most get it least. Meanwhile, people who would
gladly chip in $5 for a specific animal have no simple way to do it.

## The idea

**Pet of the Week** flips the usual ranking. Instead of "most adoptable first",
our model ranks pets by *boost score* — the predicted probability that a pet
will wait more than a month (AdoptionSpeed classes 3–4). The highest-scoring
pet is put in a weekly spotlight with one-tap simulated donations and a
$5/month **guardian subscription**: steady funding for the shelter, weekly
photo updates for the guardian, auto-cancel on adoption.

## Who pays and how money reaches shelters

- **Donors** pay one-off amounts ($3–25) or subscribe as guardians ($5/mo).
- **Sponsors** (pet-food and pet-goods brands) pay per completed rewarded-ad
  view on a pet's page — $0.10 goes straight to that pet's shelter balance.
- **Gift marketplace:** donors buy a concrete item (toy $4, food pack $8,
  blanket $12) for a specific pet; a partner pet shop ships it to the shelter
  and the donor gets a **photo report** on hand-over.
- In production the checkout hooks into a payment provider (Stripe/Billplz
  for Malaysia); funds are routed to the pet's shelter/rescuer account, minus
  payment fees (~3%). A small platform fee (5%) can cover operations later.
- In this demo all payments and ads are **simulated** — no real charges;
  counters live in the browser (localStorage).

## Data & model

- **Data:** PetFinder.my Adoption Prediction starter data (14,993 pets,
  CC0 tabular mirror used in the notebook; no scraping of the live site —
  that's against the rules).
- **Model:** multinomial logistic regression in pure numpy (1500 epochs,
  momentum, L2). Features: numeric (age, fee, photo/video counts) + engineered
  (description length/words, has-name) + one-hot categoricals (breed, colors,
  health flags, state). Deliberately small: the whole model is a 45 KB JSON.
- **Honest validation:** group split by `RescuerID` — no rescuer appears in
  both train and validation, because listings from one rescuer leak style.
  Results: **VAL QWK 0.28** vs baselines 0.00 (majority) and ≈0.00 (random),
  accuracy 43%, **within-1 accuracy 71%** — the ordinal structure is learned
  well, which is what ranking by boost score needs.
- Reproducible end-to-end in the public Kaggle Notebook (link below).

## The app

Static site, mobile-first UI: hero "Pet of the Week" banner, filterable
gallery of other long-stay pets (dogs/cats chips, favorites), donate modal
with amount picker, guardian subscription, live "raised this week" counter.
**Inference runs client-side in JavaScript** from the exported `model.json` —
verified to match the Python model to the 3rd decimal. Pet photos in the demo
are freely licensed images from Wikimedia Commons (credits file included),
since the dataset ships no photos.

## Budget Deployment Award: what it costs a shelter to run this

We built Pet of the Week specifically so that a shelter with **zero budget,
zero DevOps and zero GPU** can deploy it today: fork the repo, enable GitHub
Pages, done. Our claim to the Budget Deployment Award in one table:

| Cost item | Typical AI pet app | Pet of the Week |
| --- | --- | --- |
| Model hosting (GPU / inference API) | $50–500 / month | **$0** — inference runs client-side in the adopter's browser (45 KB `model.json`, verified to match the Python model to the 3rd decimal) |
| Backend / app servers | $20–100 / month | **$0** — static site on GitHub Pages, no server code at all |
| Database | $10–50 / month | **$0** — the model and the ranked pet list ship as static JSON with the page |
| ML pipeline / retraining | engineer time + cloud credits | **$0** — one Kaggle Notebook, retrain = re-run on free Kaggle compute |
| **Fixed monthly burn for the shelter** | **$100–650 / month before a single donation** | **$0 / month** — the only cost is the ~3% payment fee, and only when money actually moves |

In other words: our operating cost is not "low", it is **zero by
architecture**. Every dollar a donor gives goes to the shelter instead of
keeping an inference server alive — which is exactly what the Budget
Deployment Award is meant to reward.

## Operating economics (per 1,000 users)

- Hosting: GitHub Pages — **$0**
- Inference: in the user's browser — **$0**
- Payment fees only when money actually moves (~3% of donations, paid out of
  the donation flow)
- Total: **~$0 / month fixed** vs expected revenue at 1–3% donate conversion
  × $5 average = **$50–150 / 1,000 users**, plus sponsor ad views
  (~$10–30 CPM on rewarded video) and marketplace margin on gifts.
  The unit economics work from day one.

## Impact

- Long-stay pets (the 3–4 class tail, ~60% of listings) get algorithmically
  guaranteed visibility instead of competing for human attention.
- Guardianship turns one-off pity donations into recurring shelter revenue —
  the metric shelters can actually plan with.
- The same ranking can power email digests ("pets near you who keep being
  skipped") and shelter dashboards at zero extra inference cost.

## Limitations & next steps

- Linear model on tabular features; image embeddings (PetFinder provided
  photos) and text embeddings would likely lift QWK, at the cost of a heavier
  bundle — a size/quality tradeoff we can revisit with quantization.
- No real shelter onboarding or payment KYC in the demo.
- Fairness check worth doing: boost score by breed/state to make sure the
  spotlight doesn't systematically favor certain groups.

## Screenshots

![Hero — Pet of the Week picked by AI, with boost score](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-hero.jpg)

![Live counters (raised, guardians, gifts, model QWK) and the gallery of long-stay pets](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-stats-gallery.jpg)

![Donate modal with amount picker and simulated checkout](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-donate.jpg)

![The same donate modal in landscape — the photo adapts to the description, nothing scrolls](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-donate-landscape.jpg)

![Guardian subscription — $5/month recurring support until adoption](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-guardian.jpg)

![Simulated rewarded sponsor ad — 5 seconds, $0.10 to the pet's balance](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-sponsor-ad.jpg)

![Reward credited — sponsor added $0.10 to the pet's balance](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-ad-reward.jpg)

![Gift marketplace — real products shipped to the shelter with a photo report](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-marketplace.jpg)

## Links

- Live demo: https://asmart-lab.github.io/petfinder-pet-of-the-week/
- Code: https://github.com/ASMART-lab/petfinder-pet-of-the-week
- Notebook: https://www.kaggle.com/code/andreynztcore/petfinder-pet-of-the-week
- Video: https://youtu.be/VkrfatwJeQg
