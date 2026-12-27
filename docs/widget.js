/* Pet of the Week — embeddable widget for shelter websites.
 *
 * Usage (one line on any shelter page):
 *   <script src="https://asmart-lab.github.io/petfinder-pet-of-the-week/widget.js"
 *           data-pet="877753199"        <!-- optional: pin a specific PetID -->
 *           defer></script>
 *
 * The widget loads model.json (45 KB) + pets.json, runs the boost-score
 * inference client-side, and renders a self-contained card with a donate
 * link. No cookies, no tracking, no server calls beyond two static GETs.
 */
(function () {
  var script = document.currentScript ||
    document.querySelector('script[src*="widget.js"]');
  var base = script.src.replace(/\/widget\.js.*$/, '');
  var pinPet = script.getAttribute('data-pet');

  function softmax(logits) {
    var m = Math.max.apply(null, logits);
    var e = logits.map(function (z) { return Math.exp(z - m); });
    var s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  }

  function features(pet, model) {
    var x = model.num_cols.map(function (c, i) {
      var v = pet[c] != null ? pet[c] : (pet.f && pet.f[c] != null ? pet.f[c] : 0);
      return (v - model.num_mean[i]) / model.num_std[i];
    });
    model.cat_cols.forEach(function (c) {
      var levels = model.cat_levels[c];
      var v = pet.f && pet.f[c] != null ? pet.f[c] : 0;
      levels.forEach(function (lv) { x.push(v === lv ? 1 : 0); });
    });
    return x;
  }

  function boostScore(pet, model) {
    var x = features(pet, model);
    var logits = model.b.map(function (bi, j) {
      var z = bi;
      for (var i = 0; i < x.length; i++) z += x[i] * model.W[i][j];
      return z;
    });
    var p = softmax(logits);
    return p[3] + p[4];
  }

  Promise.all([
    fetch(base + '/model.json').then(function (r) { return r.json(); }),
    fetch(base + '/pets.json').then(function (r) { return r.json(); })
  ]).then(function (res) {
    var model = res[0], pets = res[1];
    pets.forEach(function (p) { p._boost = boostScore(p, model); });
    var pet = pinPet
      ? pets.filter(function (p) { return p.PetID === pinPet; })[0]
      : pets.slice().sort(function (a, b) { return b._boost - a._boost; })[0];
    if (!pet) return;

    var host = document.createElement('div');
    script.parentNode.insertBefore(host, script.nextSibling);
    var root = host.attachShadow ? host.attachShadow({ mode: 'open' }) : host;
    var pct = Math.round(pet._boost * 100);
    var desc = (pet.Description || '').slice(0, 140);
    root.innerHTML =
      '<style>' +
      '.card{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:320px;' +
      'border:1px solid #e3e3e3;border-radius:12px;overflow:hidden;background:#fff;' +
      'box-shadow:0 2px 8px rgba(0,0,0,.08)}' +
      'img{width:100%;height:180px;object-fit:cover;display:block}' +
      '.body{padding:12px 14px}' +
      '.tag{font-size:11px;text-transform:uppercase;letter-spacing:.08em;' +
      'color:#2d6a4f;font-weight:700}' +
      'h3{margin:4px 0 2px;font-size:18px;color:#1a1a2e}' +
      '.meta{font-size:12px;color:#777;margin-bottom:8px}' +
      'p{font-size:13px;color:#444;margin:0 0 10px;line-height:1.35}' +
      '.bar{height:6px;background:#eee;border-radius:3px;margin-bottom:10px}' +
      '.bar i{display:block;height:100%;background:#e07a5f;border-radius:3px}' +
      'a{display:block;text-align:center;background:#2d6a4f;color:#fff;' +
      'text-decoration:none;padding:10px;border-radius:8px;font-weight:600;' +
      'font-size:14px}' +
      '.lbl{font-size:11px;color:#888;margin-bottom:4px}' +
      '</style>' +
      '<div class="card">' +
      '<img src="' + base + '/' + pet.photo + '" alt="' + pet.Name + '">' +
      '<div class="body">' +
      '<div class="tag">Pet of the Week</div>' +
      '<h3>' + pet.Name + '</h3>' +
      '<div class="meta">' + pet.Breed + ' · ' + pet.TypeName + ' · ' +
      pet.State + '</div>' +
      '<p>' + desc + (desc.length >= 140 ? '…' : '') + '</p>' +
      '<div class="lbl">Chance of waiting over a month: <b>' + pct + '%</b></div>' +
      '<div class="bar"><i style="width:' + pct + '%"></i></div>' +
      '<a href="' + base + '/?pet=' + pet.PetID + '" target="_blank" ' +
      'rel="noopener">Donate to ' + pet.Name + '</a>' +
      '</div></div>';
  }).catch(function (e) {
    if (window.console) console.warn('PetOfTheWeek widget:', e);
  });
})();
