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
  payment fees (~3%). An optional platform fee (max 5%, off by default) can
  cover operations later — it would only ever come out of the donation flow,
  never billed to the shelter, so the $0/month claim holds with or without it.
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

## What it costs a shelter to run this

We built Pet of the Week specifically so that a shelter with **zero budget,
zero DevOps and zero GPU** can deploy it today: fork the repo, enable GitHub
Pages, done.

| Cost item | Typical AI pet app | Pet of the Week |
| --- | --- | --- |
| Model hosting (GPU / inference API) | $50–500 / month | **$0** — inference runs client-side in the adopter's browser (45 KB `model.json`, verified to match the Python model to the 3rd decimal) |
| Backend / app servers | $20–100 / month | **$0** — static site on GitHub Pages, no server code at all |
| Database | $10–50 / month | **$0** — the model and the ranked pet list ship as static JSON with the page |
| ML pipeline / retraining | engineer time + cloud credits | **$0** — one Kaggle Notebook, retrain = re-run on free Kaggle compute |
| **Fixed monthly burn for the shelter** | **$100–650 / month before a single donation** | **$0 / month** — the only cost is the ~3% payment fee, and only when money actually moves |

In other words: our operating cost is not "low", it is **zero by
architecture**. Every dollar a donor gives goes to the shelter instead of
keeping an inference server alive.

## Operating economics (per 1,000 users)

- Hosting: GitHub Pages — **$0**
- Inference: in the user's browser — **$0**
- Payment fees only when money actually moves (~3% of donations, paid out of
  the donation flow)
- Total: **~$0 / month fixed**. Revenue hypothesis (to be validated in a
  pilot): at a donate conversion of 0.5–2% (published charity-flow
  benchmarks) × $5 average gift = **$25–100 / 1,000 users**, plus sponsor ad
  views (~$10–30 CPM on rewarded video) and marketplace margin on gifts.
  Even at the low end the unit economics work from day one, because the
  fixed cost is zero.

## Impact

- Long-stay pets (the 3–4 class tail, ~60% of listings) get algorithmically
  guaranteed visibility instead of competing for human attention.
- Guardianship turns one-off pity donations into recurring shelter revenue —
  the metric shelters can actually plan with.
- Every pet becomes a **guardian circle** — supporters of the same animal
  meet, chat and coordinate; the pet is the social glue that brings people
  together (see Community below).
- The same ranking already powers an email digest ("pets near you who keep
  being skipped") and an embeddable shelter widget at zero extra inference
  cost — see Distribution below.

## Where the spotlight actually goes

We audited who the weekly spotlight picks, using the exported model on all
14,993 training listings (boost score = P(AdoptionSpeed 3–4), reproduced by
`spotlight_analysis.py` in the repo):

![Who gets the weekly spotlight — mean boost score by true adoption outcome, and spotlight share vs population share](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/chart-spotlight.svg)

- Long-stayers (31+ days) score **1.2–1.4× higher** mean boost than same-day
  pets — the model separates them on tabular features alone.
- Pets that truly waited 31+ days are ~50% of all listings but take **85% of
  the weekly spotlight** (share of slots in the top-100 by boost score) — a
  1.7× attention lift over a popularity-style feed. The two numbers measure
  different things on purpose: the mean-boost ratio compares average scores,
  while the 85% is a share of the top slots, which is non-linear by design —
  exactly the inversion the project exists for.

## Distribution: widget + weekly digest

The spotlight only helps if people see it, so the same zero-cost stack ships
it to where adopters already are:

- **Embeddable widget** (`widget.js`, ~4 KB): any shelter or partner site adds
  one `<script>` line and gets a self-contained "Pet of the Week" card
  (shadow DOM, no cookies, no tracking). It fetches the same two static JSON
  files, runs the boost model **in the visitor's browser**, and links to the
  pet's donation page. A shelter can pin its own pet via `data-pet`.
  Demo: [widget-demo.html](https://asmart-lab.github.io/petfinder-pet-of-the-week/widget-demo.html).
  Zero-budget acquisition channel: the weekly digest itself carries the
  widget snippet, so every shelter on the mailing list can copy it from the
  email — no marketing spend needed.
- **Weekly email digest** (`digest.py`): renders a ready-to-send
  table-based HTML email — "Pets near you who keep being skipped" — with the
  top-5 long-stayers, boost scores and donate links. Runs as a cron job on a
  free tier (GitHub Actions) and sends via any email API's free tier, so it
  still costs the shelter **$0/month**.
  Sample: [digest-sample.html](https://asmart-lab.github.io/petfinder-pet-of-the-week/digest-sample.html).

## Community: the pet as social glue

One pet rarely has one supporter — it has a crowd. Pet of the Week turns that
crowd into a **guardian circle**: everyone who donates, subscribes or sponsors
a pet joins its circle and can meet the others — chat on the pet's wall,
coordinate shelter visits, split gift purchases, share updates. The pet
becomes the connecting link: people arrive for the animal and stay for each
other. Circles are designed to outlive the adoption — when the pet finds a
home, the friends it brought together stay and pick the next long-stayer.

The demo implements the full circle client-side: per-pet member list, comment
wall with simulated replies, join-on-subscribe. In production the wall runs on
a free-tier realtime backend (Firebase/Supabase), so even the social layer
keeps the shelter's bill at **$0/month**.

## Fairness audit

We checked whether the spotlight systematically favors certain groups
(`spotlight_analysis.py`, results in `fairness-audit.json`):

- **By breed:** Mixed Breed pets are 39.5% of listings but 68% of the
  spotlight — the model counteracts the usual purebred bias rather than
  amplifying it. Popular "fashionable" breeds (Persian, Shih Tzu, Poodle,
  Golden Retriever, 0.3–0.36 mean boost) get almost zero spotlight picks.
- **By state:** Kuala Lumpur gets spotlight share proportional to its
  listings (25.7% → 28%), but Selangor is underrepresented (58.1% → 28%)
  and small states (Pahang, Terengganu, Sabah, Kelantan) get zero picks in a
  pure top-100. **Next step:** a weekly rotation with per-state quotas so
  geography caps attention, not determines it.

## Limitations & next steps

- Linear model on tabular features; image embeddings (PetFinder provided
  photos) and text embeddings would likely lift QWK, at the cost of a heavier
  bundle — a size/quality tradeoff we can revisit with quantization.
- No real shelter onboarding or payment KYC in the demo. In production,
  payouts would go only to shelter accounts verified by the payment
  provider's standard merchant KYC, and every donation links to a specific
  pet's page with photo reports, so donors can trace where the money went.
- Fairness: add per-state rotation quotas (see audit above) and repeat the
  audit after every retrain — it is a one-command script, so it can run in CI.

## Screenshots

![Search and filters — find a pet who needs you, dogs/cats chips](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-search.jpg)

![Hero — Pet of the Week picked by AI, boost score 83% with the predicted outcome](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-hero.jpg)

![Gallery — other long-stay pets, each with its boost score and "likely to be overlooked" flag](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-gallery.jpg)

![Donate modal — amount picker, live balance, simulated checkout](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-donate.jpg)

![Donation credited — the pet's shelter fund updates instantly](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-donate-thanks.jpg)

![Gift marketplace — real products (toys, food) that ship to the shelter](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-marketplace.jpg)

![Gift order — ships to the shelter, donor gets a photo report on hand-over](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-order.jpg)

![Simulated rewarded sponsor ad — watching donates $0.10, paid by the sponsor](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-sponsor-ad.jpg)

![Reward credited — sponsor added $0.10 to the pet's balance](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-ad-reward.jpg)

![Guardian subscription — $5/month recurring support until adoption](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-guardian.jpg)

![Guardian circle — the pet's supporters meet on its wall](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-guardian-circle.jpg)

![Guardian circle chat — say hi, the circle answers](https://asmart-lab.github.io/petfinder-pet-of-the-week/shots/shot-guardian-chat.jpg)

## Links

- Live demo: https://asmart-lab.github.io/petfinder-pet-of-the-week/
- Code: https://github.com/ASMART-lab/petfinder-pet-of-the-week
- Notebook: https://www.kaggle.com/code/andreynztcore/petfinder-pet-of-the-week
- Video: https://www.youtube.com/watch?v=h36PRdkYIgA
