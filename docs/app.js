/* Pet of the Week — client-side inference from model.json + demo monetization flows */
"use strict";

/* ---------- inline SVG icons (minimal line style, drawn for this project) ---------- */
const IC = {
  heart: (f) => `<svg viewBox="0 0 24 24" width="18" height="18" fill="${f ? "currentColor" : "none"}"
    stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <path d="M12 20.5C6.5 16.5 3 13.3 3 9.4 3 6.6 5.2 4.5 8 4.5c1.6 0 3.1.8 4 2 .9-1.2 2.4-2 4-2 2.8 0 5 2.1 5 4.9 0 3.9-3.5 7.1-9 11.1z"/></svg>`,
  bolt: `<svg viewBox="0 0 24 24" width="13" height="13" fill="currentColor" style="vertical-align:-1px">
    <path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z"/></svg>`,
  play: `<svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor" style="vertical-align:-2px">
    <path d="M7 4.8v14.4c0 .9 1 1.5 1.8 1L20 13a1.2 1.2 0 0 0 0-2L8.8 3.9c-.8-.6-1.8 0-1.8.9z"/></svg>`,
  gift: `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor"
    stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-2px">
    <rect x="3.5" y="8" width="17" height="4" rx="1"/><path d="M5 12v8a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-8"/>
    <path d="M12 8v13"/><path d="M12 8c-2.5 0-4.5-1.2-4.5-3S9.5 2.5 10.7 3.4C12 4.4 12 8 12 8zm0 0c2.5 0 4.5-1.2 4.5-3S14.5 2.5 13.3 3.4C12 4.4 12 8 12 8z"/></svg>`,
  star: `<svg viewBox="0 0 24 24" width="12" height="12" fill="#f5a623" style="vertical-align:-1px">
    <path d="m12 2 2.9 6.3 6.9.7-5.2 4.6 1.5 6.8L12 16.9 5.9 20.4l1.5-6.8L2.2 9l6.9-.7L12 2z"/></svg>`,
  paw: `<svg viewBox="0 0 24 24" width="34" height="34" fill="#fff" opacity=".9">
    <ellipse cx="7" cy="8" rx="2" ry="2.6"/><ellipse cx="17" cy="8" rx="2" ry="2.6"/>
    <ellipse cx="4" cy="12.5" rx="1.7" ry="2.3"/><ellipse cx="20" cy="12.5" rx="1.7" ry="2.3"/>
    <path d="M12 11c-3 0-5.5 2.6-5.5 5.2 0 1.8 1.4 2.8 3 2.8 1 0 1.7-.5 2.5-.5s1.5.5 2.5.5c1.6 0 3-1 3-2.8C17.5 13.6 15 11 12 11z"/></svg>`,
  back: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor"
    stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-3px">
    <path d="M15 5l-7 7 7 7"/></svg>`,
  send: `<svg viewBox="0 0 24 24" width="17" height="17" fill="currentColor">
    <path d="M3.4 20.2 21.8 12 3.4 3.8l2.6 6.7L15 12l-9 1.5-2.6 6.7z"/></svg>`,
};

const AVATAR_BG = ["#3d5a80", "#5a3d80", "#3d8062", "#805a3d", "#803d5a", "#5a803d"];
const CLASS_LABELS = [
  "adopted same day", "adopted within a week", "adopted within a month",
  "adopted within 3 months", "still waiting after 3 months"];

let MODEL = null, PETS = [], PRODUCTS = [];
let filter = "all", mktFilter = "all";
let favs = new Set(JSON.parse(localStorage.getItem("pow_favs") || "[]"));
let state = {
  raised: +(localStorage.getItem("pow_raised") || 0),
  guardians: +(localStorage.getItem("pow_guardians") || 0),
  gifts: +(localStorage.getItem("pow_gifts") || 0),
};
let balances = JSON.parse(localStorage.getItem("pow_balances") || "{}");

/* ---------- inference (mirrors train_model.py preprocessing) ---------- */
function featurize(pet) {
  const m = MODEL;
  const numVals = [];
  for (const c of m.num_cols) {
    let v;
    if (c === "desc_len") v = pet.desc_len;
    else if (c === "has_name") v = pet.has_name;
    else if (c === "desc_words") v = pet.desc_words;
    else v = pet.f[c] ?? 0;
    numVals.push(v);
  }
  const x = numVals.map((v, i) => (v - m.num_mean[i]) / m.num_std[i]);
  for (const c of m.cat_cols) {
    const levels = m.cat_levels[c];
    const v = pet.f[c] ?? 0;
    for (const lv of levels) x.push(v === lv ? 1 : 0);
  }
  return x;
}

function predict(pet) {
  const x = featurize(pet);
  const W = MODEL.W, b = MODEL.b;
  const z = b.slice();
  for (let j = 0; j < z.length; j++) {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += x[i] * W[i][j];
    z[j] += s;
  }
  const mx = Math.max(...z);
  const e = z.map(v => Math.exp(v - mx));
  const sum = e.reduce((a, v) => a + v, 0);
  return e.map(v => v / sum);
}

/* boost score = probability of waiting >1 month (classes 3+4), 0..1 */
const boostScore = probs => probs[3] + probs[4];

/* ---------- UI helpers ---------- */
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function photoImg(pet, cls, style = "") {
  const bg = AVATAR_BG[pet.PetID.charCodeAt(0) % AVATAR_BG.length];
  const fallback = `this.outerHTML='<div class=&quot;${cls}&quot; style=&quot;${style}background:${bg};display:flex;align-items:center;justify-content:center&quot;>${IC.paw.replace(/"/g, "&quot;")}</div>'`;
  return `<img class="${cls}" style="${style}" src="${pet.photo}" alt="${esc(pet.Name)}"
           loading="lazy" onerror="${fallback}">`;
}

function ageLabel(m) {
  if (m < 12) return `${m} mo`;
  const y = Math.floor(m / 12), r = m % 12;
  return r ? `${y} y ${r} mo` : `${y} y`;
}

function renderStats() {
  $("raised").textContent = "$" + (+state.raised.toFixed(2));
  $("guardians").textContent = state.guardians;
  if ($("gifts")) $("gifts").textContent = state.gifts;
}

function petBalance(petId) { return balances[petId] || 0; }
function credit(petId, amount) {
  balances[petId] = +((balances[petId] || 0) + amount).toFixed(2);
  localStorage.setItem("pow_balances", JSON.stringify(balances));
  state.raised = +(state.raised + amount).toFixed(2);
  localStorage.setItem("pow_raised", state.raised);
  renderStats();
}

function balanceBadge(petId) {
  return petBalance(petId)
    ? `<span class="balance">balance $${petBalance(petId).toFixed(2)}</span>` : "";
}

/* ---------- main views ---------- */
function renderHero(pet, probs) {
  const boost = boostScore(probs);
  const predClass = probs.indexOf(Math.max(...probs));
  $("hero").innerHTML = `
    <div class="txt">
      <div class="kick">Pet of the week · picked by AI</div>
      <h1>${esc(pet.Name)} ${pet.Quantity > 1 ? `×${pet.Quantity}` : ""} needs the spotlight</h1>
      <div class="sub2">${esc(pet.Breed)} · ${pet.Gender} · ${ageLabel(pet.Age)} · ${esc(pet.State)}</div>
      <div class="boostbar"><i style="width:${Math.round(boost * 100)}%"></i></div>
      <div class="why">AI boost score <b>${Math.round(boost * 100)}%</b> — most likely outcome:
        «${CLASS_LABELS[predClass]}».</div>
      <div class="btnrow">
        <button class="btn dark" onclick="openDonate('${pet.PetID}')">Donate</button>
        <button class="btn ghost" onclick="openGuardian('${pet.PetID}')">Guardian · $5/mo</button>
        <button class="btn ghost" onclick="openCircle('${pet.PetID}')">Guardian circle</button>
      </div>
    </div>
    ${photoImg(pet, "ph")}`;
}

function renderGrid() {
  const pets = PETS.slice(1).filter(p => filter === "all" || p.Type === filter).slice(0, 24);
  $("grid").innerHTML = pets.map(p => `
    <div class="pet" onclick="openDonate('${p.PetID}')">
      <div class="imgw">
        ${photoImg(p, "", "width:100%;display:block")}
        <button class="heart ${favs.has(p.PetID) ? "on" : ""}"
                onclick="toggleFav(event,'${p.PetID}')">${IC.heart(favs.has(p.PetID))}</button>
      </div>
      <div class="body">
        <span class="tagchip ${p.Type === 1 ? "dog" : "cat"}">${p.TypeName}</span>
        <h3>${esc(p.Name)}</h3>
        <div class="sub">${esc(p.Breed)} · ${ageLabel(p.Age)} · ${esc(p.State)}</div>
        <div class="score">${IC.bolt} boost ${Math.round(p.boost * 100)}% — likely to be overlooked</div>
        <button class="btn grad open">Open</button>
      </div>
    </div>`).join("");
}

window.setFilter = function (f, el) {
  filter = f;
  document.querySelectorAll(".chip").forEach(c => c.classList.remove("sel"));
  el.classList.add("sel");
  renderGrid();
};

window.toggleFav = function (ev, petId) {
  ev.stopPropagation();
  if (favs.has(petId)) favs.delete(petId); else favs.add(petId);
  localStorage.setItem("pow_favs", JSON.stringify([...favs]));
  renderGrid();
};

/* ---------- donate (simulated) ---------- */
let selAmount = 5;

window.openDonate = function (petId, notice = "") {
  const pet = PETS.find(p => p.PetID === petId);
  selAmount = 5;
  $("modal").classList.add("wide");
  $("modal").innerHTML = `
    <div class="mleft">
      ${photoImg(pet, "mimg")}
      <p class="desc">${esc(pet.Description || "A lovely pet waiting for a home.")}</p>
    </div>
    <div class="mright">
      ${notice ? `<div class="adok">${notice}</div>` : ""}
      <h3>Donate to help ${esc(pet.Name)} ${balanceBadge(petId)}</h3>
      <div class="sub">${esc(pet.Breed)} · ${pet.Gender} · ${ageLabel(pet.Age)}</div>
      <div class="amounts">
        ${[3, 5, 10, 25].map(a =>
          `<button class="${a === selAmount ? "sel" : ""}" onclick="pickAmount(this,${a})">$${a}</button>`).join("")}
      </div>
      <button class="btn grad wfull" onclick="pay('${pet.PetID}')">Pay $<span id="payAmt">5</span> (simulated)</button>
      <button class="btn grad wfull" style="background:linear-gradient(135deg,#ff8a3d,#ffb347)"
              onclick="openMarket('${pet.PetID}')">${IC.gift} Treat ${esc(pet.Name)} — gift marketplace</button>
      <button class="btn ghost light wfull"
              onclick="openCircle('${pet.PetID}')">Guardian circle — meet ${esc(pet.Name)}'s supporters</button>
      <button class="btn ghost light wfull"
              onclick="watchAd('${pet.PetID}')">${IC.play} Watch a sponsor ad · +$0.10 to ${esc(pet.Name)}</button>
      <button class="btn ghost light wfull" onclick="closeModal()">Cancel</button>
      <p class="note">Demo checkout — no real payment is processed. In production this hooks into
      a payment provider (e.g. Stripe/Billplz) with funds routed to the pet's shelter or rescuer.</p>
    </div>`;
  $("modalBg").classList.add("open");
};

window.pickAmount = function (el, a) {
  selAmount = a;
  document.querySelectorAll(".amounts button").forEach(b => b.classList.remove("sel"));
  el.classList.add("sel");
  $("payAmt").textContent = a;
};

window.pay = function (petId) {
  credit(petId, selAmount);
  openDonate(petId, `Thank you! $${selAmount} added to ${petName(petId)}'s shelter fund (simulated).`);
};

const petName = id => (PETS.find(p => p.PetID === id) || {}).Name || "the pet";

/* ---------- sponsor ads (simulated rewarded ad) ---------- */
const SPONSORS = ["HappyPaws Pet Food", "TailWag Toys", "Purrfect Care", "GoodBoy Treats"];
let adTimer = null;

window.watchAd = function (petId) {
  const pet = PETS.find(p => p.PetID === petId);
  const sponsor = SPONSORS[pet.PetID.charCodeAt(1) % SPONSORS.length];
  $("modal").classList.remove("wide");
  $("modal").innerHTML = `
    <div class="adbox">
      <div class="sp">Sponsored message</div>
      <div class="brand">${sponsor}</div>
      <div style="font-size:.85rem;color:#d9d4f5">Proud to sponsor ${esc(pet.Name)} this week.
      Watching this ad donates <b>$0.10</b> to the shelter — paid by the sponsor.</div>
      <div class="adbar"><i id="adfill"></i></div>
      <div style="margin-top:8px;font-size:.8rem" id="adcount">5 s</div>
    </div>
    <p class="note">Simulated rewarded ad. In production: ad-network SDK (rewarded video),
    sponsor billed per completed view, funds credited to the pet's balance at the shelter.</p>`;
  $("modalBg").classList.add("open");
  let left = 5;
  clearInterval(adTimer);
  adTimer = setInterval(() => {
    left -= 0.2;
    const f = $("adfill"), c = $("adcount");
    if (!f || !c) { clearInterval(adTimer); return; }
    f.style.width = Math.min(100, (5 - left) / 5 * 100) + "%";
    c.textContent = Math.max(0, left).toFixed(0) + " s";
    if (left <= 0) {
      clearInterval(adTimer);
      credit(petId, 0.10);
      openDonate(petId,
        `${sponsor} added <b>$0.10</b> to ${esc(pet.Name)}'s balance — now $${petBalance(petId).toFixed(2)} (simulated).`);
    }
  }, 200);
};

/* ---------- gift marketplace (simulated) ---------- */
const MKT_CATS = [["all", "All"], ["toys", "Toys"], ["food", "Food"], ["accessories", "Accessories"]];

window.openMarket = function (petId) {
  mktFilter = "all";
  renderMarket(petId);
  $("modalBg").classList.add("open");
};

window.setMktFilter = function (f, petId, el) {
  mktFilter = f;
  document.querySelectorAll("#mktChips .chip").forEach(c => c.classList.remove("sel"));
  el.classList.add("sel");
  renderMarketGrid(petId);
};

function renderMarket(petId) {
  const pet = PETS.find(p => p.PetID === petId);
  $("modal").classList.remove("wide");
  $("modal").innerHTML = `
    <h3>${IC.gift} Treat ${esc(pet.Name)} ${balanceBadge(petId)}</h3>
    <div class="sub">Gift marketplace — ships to the shelter, photo report on delivery</div>
    <div class="chips" id="mktChips" style="margin:12px 0">
      ${MKT_CATS.map(([v, l], i) =>
        `<button class="chip ${i === 0 ? "sel" : ""}" onclick="setMktFilter('${v}','${petId}',this)">${l}</button>`).join("")}
    </div>
    <div class="mkt" id="mktGrid"></div>
    <button class="btn ghost light wfull" onclick="openDonate('${petId}')">${IC.back} Back to ${esc(pet.Name)}</button>
    <p class="note">Simulated marketplace. Real US-market products shown for illustration;
    photos from Wikimedia Commons. In production: partner pet-shop fulfillment,
    delivery tracking to the shelter, photo confirmation from shelter staff.</p>`;
  renderMarketGrid(petId);
}

function renderMarketGrid(petId) {
  const items = PRODUCTS.filter(p => mktFilter === "all" || p.cat === mktFilter);
  $("mktGrid").innerHTML = items.map(p => `
    <div class="prod">
      ${p.img ? `<img src="${p.img}" alt="${esc(p.name)}" loading="lazy">` : ""}
      <div class="pbody">
        <div class="pbrand">${esc(p.brand)}</div>
        <div class="pname">${esc(p.name)}</div>
        <div class="prow"><b>$${p.price}</b><span class="prate">${IC.star} ${p.rating}</span></div>
        <button class="btn grad pbuy" onclick="buyGift('${petId}','${p.id}')">Buy</button>
      </div>
    </div>`).join("");
}

window.buyGift = function (petId, prodId) {
  const pet = PETS.find(p => p.PetID === petId);
  const pr = PRODUCTS.find(p => p.id === prodId);
  $("modal").classList.remove("wide");
  $("modal").innerHTML = `
    ${pr.img ? `<img class="mimg" src="${pr.img}" alt="${esc(pr.name)}">` : ""}
    <h3>Order for ${esc(pet.Name)}</h3>
    <div class="sub">${esc(pr.brand)} · ${esc(pr.name)} · <b>$${pr.price}</b></div>
    <p class="desc">The item ships to the shelter in ${esc(pet.State)}. When the staff hands it to
    ${esc(pet.Name)}, you receive a <b>photo report</b>.</p>
    <button class="btn grad wfull" style="background:linear-gradient(135deg,#ff8a3d,#ffb347)"
            onclick="confirmGift('${petId}','${pr.id}')">Confirm order · $${pr.price} (simulated)</button>
    <button class="btn ghost light wfull" onclick="openMarket('${petId}')">${IC.back} Back to marketplace</button>`;
};

window.confirmGift = function (petId, prodId) {
  const pr = PRODUCTS.find(p => p.id === prodId);
  state.gifts += 1;
  localStorage.setItem("pow_gifts", state.gifts);
  credit(petId, pr.price);
  openDonate(petId,
    `${esc(pr.brand)} ${esc(pr.name)} ($${pr.price}) is on its way to ${esc(petName(petId))}! ` +
    `You'll get a photo report on delivery (simulated).`);
};

/* ---------- guardian (simulated) ---------- */
window.openGuardian = function (petId) {
  const pet = PETS.find(p => p.PetID === petId);
  $("modal").classList.remove("wide");
  $("modal").innerHTML = `
    ${photoImg(pet, "mimg")}
    <h3>Guardian subscription</h3>
    <p class="desc">Support ${esc(pet.Name)} with <b>$5/month</b> until adoption.
    You'll get weekly photo updates, and the shelter gets steady funding.</p>
    <button class="btn grad wfull" onclick="subscribe('${pet.PetID}')">Subscribe · $5/mo (simulated)</button>
    <button class="btn ghost light wfull" onclick="closeModal()">Cancel</button>
    <p class="note">Simulated recurring payment. In production: card tokenization via a payment
    provider, auto-cancel on adoption, monthly report to the guardian.</p>`;
  $("modalBg").classList.add("open");
};

window.subscribe = function (petId) {
  state.guardians += 1;
  localStorage.setItem("pow_guardians", state.guardians);
  joinCircle(petId);
  renderStats();
  openCircle(petId, `You're a guardian of ${esc(petName(petId))} now — $5/mo (simulated). ` +
    `Welcome to the circle!`);
};

/* ---------- guardian circle: the pet as social glue (simulated) ----------
   Every pet has a circle of guardians/sponsors who can meet each other,
   chat and coordinate. Demo: circle members and the first messages are
   seeded deterministically per pet; user messages live in localStorage;
   a simulated circle-mate replies after you post. In production this is a
   free-tier realtime backend (Firebase/Supabase) — still $0/month. */
const CIRCLE_NAMES = ["Mei Ling", "Arun", "Sarah", "Raj", "Aisha", "Daniel",
  "Priya", "Wei", "Fatima", "Kumar", "Jess", "Hafiz"];
const CIRCLE_SEEDS = [
  n => `Following ${n} since last month — the weekly photo updates make my day`,
  n => `Does anyone know if ${n} gets along with cats? Asking for a friend`,
  n => `Just set up my $5/mo for ${n}. Who else is in?`,
  n => `The shelter says ${n} finally warmed up to the volunteers. Progress!`,
  n => `I'm visiting the shelter this weekend — can bring treats for ${n}`,
  n => `Shared ${n}'s page with my coworkers, two of them joined the circle today`,
];
const CIRCLE_REPLIES = [
  n => `Welcome to ${n}'s circle! 🐾`,
  () => `Great to see the circle growing!`,
  n => `${n} says hi (well, the shelter staff does 😄)`,
  () => `We should organize a group visit to the shelter sometime`,
  () => `Every new guardian here means real food on a real bowl. Thank you!`,
];

let wall = JSON.parse(localStorage.getItem("pow_wall") || "{}");
let circles = JSON.parse(localStorage.getItem("pow_circles") || "{}");
let replyTimer = null;

function petHash(petId) {
  let h = 0;
  for (const ch of String(petId)) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return h;
}

function circleMembers(petId) {
  const h = petHash(petId);
  const n = 2 + (h % 4);
  const members = [];
  for (let i = 0; i < n; i++)
    members.push(CIRCLE_NAMES[(h + i * 5) % CIRCLE_NAMES.length]);
  return members;
}

function seedMessages(pet) {
  const h = petHash(pet.PetID);
  const members = circleMembers(pet.PetID);
  return [0, 1].map(i => ({
    who: members[(h + i) % members.length],
    text: CIRCLE_SEEDS[(h + i * 3) % CIRCLE_SEEDS.length](pet.Name),
  }));
}

function avatarHtml(name) {
  const bg = AVATAR_BG[name.length % AVATAR_BG.length];
  const initials = name.split(" ").map(w => w[0]).join("").slice(0, 2).toUpperCase();
  return `<span class="avatar" style="background:${bg}">${initials}</span>`;
}

function joinCircle(petId) {
  circles[petId] = true;
  localStorage.setItem("pow_circles", JSON.stringify(circles));
}

window.openCircle = function (petId, notice = "") {
  const pet = PETS.find(p => p.PetID === petId);
  const members = circleMembers(petId);
  const joined = !!circles[petId];
  const msgs = seedMessages(pet).concat(wall[petId] || []);
  $("modal").classList.remove("wide");
  $("modal").innerHTML = `
    ${notice ? `<div class="adok">${notice}</div>` : ""}
    <h3>${esc(pet.Name)}'s guardian circle</h3>
    <div class="sub">${members.length + (joined ? 1 : 0)} guardians · one shared cause — and new friends</div>
    <div class="avstack">
      ${members.map(avatarHtml).join("")}
      ${joined ? avatarHtml("You") : ""}
      <span class="avmore">${joined ? "you're in!" : "join them"}</span>
    </div>
    <div class="wall" id="wall">
      ${msgs.map(m => `
        <div class="msg ${m.who === "You" ? "mine" : ""}">
          ${avatarHtml(m.who)}
          <div class="bubble"><span class="who">${esc(m.who)}</span>${esc(m.text)}</div>
        </div>`).join("")}
    </div>
    <div class="chatform">
      <input id="chatIn" maxlength="200" placeholder="Say hi to the circle…"
             aria-label="Message to the guardian circle"
             oninput="$('sendBtn').disabled=!this.value.trim()"
             onkeydown="if(event.key==='Enter')postMsg('${petId}')">
      <button class="sendbtn" id="sendBtn" disabled aria-label="Send message"
              onclick="postMsg('${petId}')">${IC.send}</button>
    </div>
    ${joined ? "" : `<button class="btn ghost light wfull" onclick="joinFromCircle('${petId}')">
      Join the circle as a guardian · $5/mo (simulated)</button>`}
    <button class="btn ghost light wfull" onclick="openDonate('${petId}')">${IC.back} Back to ${esc(pet.Name)}</button>
    <p class="note">Simulated community — messages stay in your browser. In production:
    free-tier realtime backend (Firebase/Supabase), moderation, and circles that
    outlive the adoption — people stay friends after ${esc(pet.Name)} finds a home.</p>`;
  $("modalBg").classList.add("open");
  const w = $("wall");
  if (w) w.scrollTop = w.scrollHeight;
};

window.joinFromCircle = function (petId) { openGuardian(petId); };

window.postMsg = function (petId) {
  const input = $("chatIn");
  const text = (input.value || "").trim();
  if (!text) return;
  wall[petId] = wall[petId] || [];
  wall[petId].push({ who: "You", text });
  localStorage.setItem("pow_wall", JSON.stringify(wall));
  openCircle(petId);
  clearTimeout(replyTimer);
  replyTimer = setTimeout(() => {
    const pet = PETS.find(p => p.PetID === petId);
    const members = circleMembers(petId);
    const who = members[(wall[petId].length + petHash(petId)) % members.length];
    const tpl = CIRCLE_REPLIES[(wall[petId].length + petHash(petId)) % CIRCLE_REPLIES.length];
    wall[petId].push({ who, text: tpl(pet.Name) });
    localStorage.setItem("pow_wall", JSON.stringify(wall));
    if ($("wall")) openCircle(petId);
  }, 2200);
};

window.closeModal = () => { clearInterval(adTimer); $("modalBg").classList.remove("open"); };

/* ---------- boot ---------- */
(async function () {
  [MODEL, PETS, PRODUCTS] = await Promise.all([
    fetch("model.json").then(r => r.json()),
    fetch("pets.json").then(r => r.json()),
    fetch("products.json").then(r => r.json()),
  ]);
  $("qwk").textContent = MODEL.meta.val_qwk;
  for (const p of PETS) {
    const probs = predict(p);
    p.boost = boostScore(probs);
  }
  PETS.sort((a, b) => b.boost - a.boost);
  const hero = PETS[0];
  renderHero(hero, predict(hero));
  renderGrid();
  renderStats();
  $("modalBg").addEventListener("click", e => {
    if (e.target.id === "modalBg") closeModal();
  });
})();
