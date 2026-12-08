(function () {
  'use strict';

  /* ---------- pure math ---------- */
  var EPS = 1e-6;

  function expit(x) { return 1 / (1 + Math.exp(-x)); }
  function logit(p) {
    var q = Math.min(1 - EPS, Math.max(EPS, p));
    return Math.log(q / (1 - q));
  }

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeExample(shift) {
    var rnd = mulberry32(31337);
    function normal() {
      var u = 1 - rnd(), v = rnd();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }
    var lines = ['predicted,outcome'];
    for (var i = 0; i < 600; i++) {
      var lp = -1.8 + 1.1 * normal();
      var y = rnd() < expit(lp) ? 1 : 0;
      lines.push(expit(lp + shift).toFixed(4) + ',' + y);
    }
    return lines.join('\n');
  }

  function parseInput(text) {
    var lines = String(text).split(/\r?\n/);
    var p = [], y = [], bad = null;
    for (var i = 0; i < lines.length; i++) {
      var s = lines[i].trim();
      if (!s) continue;
      var f = s.split(/[,\t; ]+/).filter(function (x) { return x !== ''; });
      if (f.length < 2) continue;
      var a = Number(f[0]), b = Number(f[1]);
      if (!isFinite(a) || !isFinite(b)) continue; // header or junk
      if (a < 0 || a > 1) { bad = bad || { line: i + 1, why: 'predicted probability ' + f[0] + ' is outside [0, 1]' }; continue; }
      if (b !== 0 && b !== 1) { bad = bad || { line: i + 1, why: 'outcome ' + f[1] + ' is not 0 or 1' }; continue; }
      p.push(a); y.push(b);
    }
    if (bad) return { error: 'Line ' + bad.line + ': ' + bad.why + '.' };
    if (p.length < 50) return { error: 'Need at least 50 valid rows; found ' + p.length + '.' };
    var ev = 0; for (var j = 0; j < y.length; j++) ev += y[j];
    if (ev === 0 || ev === y.length) return { error: 'Both outcome classes (0 and 1) must be present.' };
    return { p: p, y: y };
  }

  function citl(p, y) {
    var n = p.length, ybar = 0, lp = new Array(n), i;
    for (i = 0; i < n; i++) { ybar += y[i]; lp[i] = logit(p[i]); }
    ybar /= n;
    function f(a) { var s = 0; for (var k = 0; k < n; k++) s += expit(lp[k] + a); return s / n - ybar; }
    var lo = -15, hi = 15;
    while (hi - lo > 1e-10) {
      var mid = (lo + hi) / 2;
      if (f(mid) > 0) hi = mid; else lo = mid;
    }
    return (lo + hi) / 2;
  }

  function slopeFit(p, y) {
    var n = p.length, lp = new Array(n), i;
    for (i = 0; i < n; i++) lp[i] = logit(p[i]);
    var b0 = 0, b1 = 0;
    for (var it = 0; it < 50; it++) {
      var g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
      for (i = 0; i < n; i++) {
        var mu = expit(b0 + b1 * lp[i]), w = mu * (1 - mu), r = y[i] - mu;
        g0 += r; g1 += r * lp[i];
        h00 += w; h01 += w * lp[i]; h11 += w * lp[i] * lp[i];
      }
      var det = h00 * h11 - h01 * h01;
      if (!(Math.abs(det) > 1e-300)) break;
      var d0 = (h11 * g0 - h01 * g1) / det, d1 = (h00 * g1 - h01 * g0) / det;
      b0 += d0; b1 += d1;
      if (Math.max(Math.abs(d0), Math.abs(d1)) < 1e-10) break;
    }
    return { intercept: b0, slope: b1 };
  }

  function auroc(p, y) {
    var n = p.length, idx = new Array(n), i;
    for (i = 0; i < n; i++) idx[i] = i;
    idx.sort(function (a, b) { return p[a] - p[b]; });
    var ranks = new Array(n);
    i = 0;
    while (i < n) {
      var j = i;
      while (j + 1 < n && p[idx[j + 1]] === p[idx[i]]) j++;
      var avg = (i + j) / 2 + 1;
      for (var k = i; k <= j; k++) ranks[idx[k]] = avg;
      i = j + 1;
    }
    var n1 = 0, sr = 0;
    for (i = 0; i < n; i++) if (y[i] === 1) { n1++; sr += ranks[i]; }
    var n0 = n - n1;
    return (sr - n1 * (n1 + 1) / 2) / (n1 * n0);
  }

  function wilson(k, n) {
    var z = 1.96, ph = k / n, z2 = z * z;
    var den = 1 + z2 / n;
    var c = (ph + z2 / (2 * n)) / den;
    var h = z * Math.sqrt(ph * (1 - ph) / n + z2 / (4 * n * n)) / den;
    return [Math.max(0, c - h), Math.min(1, c + h)];
  }

  function groups(p, y) {
    var n = p.length, idx = new Array(n), i;
    for (i = 0; i < n; i++) idx[i] = i;
    idx.sort(function (a, b) { return p[a] - p[b]; });
    var out = [];
    for (var g = 0; g < 10; g++) {
      var s = Math.floor(g * n / 10), e = Math.floor((g + 1) * n / 10);
      if (e <= s) continue;
      var sp = 0, sy = 0;
      for (i = s; i < e; i++) { sp += p[idx[i]]; sy += y[idx[i]]; }
      var m = e - s, ci = wilson(sy, m);
      out.push({ x: sp / m, y: sy / m, lo: ci[0], hi: ci[1], n: m });
    }
    return out;
  }

  function compute(p, y) {
    var n = p.length, ev = 0, pm = 0, br = 0, i;
    for (i = 0; i < n; i++) { ev += y[i]; pm += p[i]; br += (p[i] - y[i]) * (p[i] - y[i]); }
    var ybar = ev / n; pm /= n;
    var sf = slopeFit(p, y);
    return {
      n: n, events: ev, ybar: ybar, pbar: pm, oe: ybar / pm,
      citl: citl(p, y), slope: sf.slope, brier: br / n,
      auc: auroc(p, y), groups: groups(p, y)
    };
  }

  function pct(x) { return (x * 100).toFixed(1) + '%'; }

  function verdict(m) {
    var disc = m.auc >= 0.8 ? 'strongly' : m.auc >= 0.7 ? 'reasonably well' : 'only weakly';
    var s = 'Your model ranks cases ' + disc + ' (AUROC ' + m.auc.toFixed(2) + ')';
    var well = Math.abs(m.citl) < 0.1;
    if (well) {
      s += ' and is well calibrated in the large: on average it predicts ' + pct(m.pbar) + ' where ' + pct(m.ybar) + ' happened (O/E ' + m.oe.toFixed(2) + ').';
    } else {
      s += ' but ' + (m.citl < 0 ? 'over-predicts' : 'under-predicts') + ' risk: on average it predicts ' + pct(m.pbar) + ' where ' + pct(m.ybar) + ' happened (O/E ' + m.oe.toFixed(2) + ').';
    }
    var slopeOk = m.slope >= 0.9 && m.slope <= 1.1;
    var sw = m.slope < 0.9 ? 'too extreme' : m.slope > 1.1 ? 'too modest' : 'about right';
    s += ' Its predictions are ' + (slopeOk ? 'about right' : (m.slope < 0.9 ? 'a little too extreme' : 'a little too modest')) + ' (slope ' + m.slope.toFixed(2) + ').';
    if (m.slope < 0.7 || m.slope > 1.3) s = s.replace('a little ', '');
    void sw;
    if (!well && slopeOk) s += ' An intercept-only update would fix most of this.';
    else if (!slopeOk) s += ' A full logistic recalibration (intercept and slope) would help, ideally on more than a few hundred local events.';
    else s += ' No recalibration looks necessary.';
    return s;
  }

  function status(v, tol, target) {
    var d = Math.abs(v - target);
    return d < tol ? 'g' : d < 2 * tol ? 'a' : 'r';
  }
  function statusSlope(v) { return status(v, 0.1, 1); }
  function statusOE(v) { return status(v, 0.1, 1); }
  function statusCitl(v) { return status(v, 0.1, 0); }

  /* test hook */
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { expit: expit, logit: logit, makeExample: makeExample, parseInput: parseInput, compute: compute, verdict: verdict };
  }

  /* ---------- UI ---------- */
  if (typeof document === 'undefined') return;
  var mount = document.getElementById('calcheck');
  if (!mount) return;

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  var intro = el('p', 'cc-intro', 'Paste two columns: predicted probability and outcome (0/1). Comma, tab or space separated. A header row is fine. Nothing leaves your browser.');
  var ta = el('textarea', 'cc-input');
  ta.rows = 8;
  ta.spellcheck = false;
  ta.setAttribute('aria-label', 'Predicted probability and outcome data');
  ta.placeholder = 'predicted,outcome\n0.12,0\n0.45,1\n...';
  var bar = el('div', 'cc-bar');
  function btn(label, fn) {
    var b = el('button', 'cc-btn', label);
    b.type = 'button';
    b.addEventListener('click', fn);
    bar.appendChild(b);
    return b;
  }
  btn('Run check', run);
  btn('Load example (well calibrated)', function () { ta.value = makeExample(0); run(); });
  btn('Load example (over-predicting)', function () { ta.value = makeExample(0.7); run(); });
  var fileLabel = el('label', 'cc-file');
  var fileInput = document.createElement('input');
  fileInput.type = 'file';
  fileInput.accept = '.csv,.txt';
  fileInput.className = 'cc-file-input';
  fileInput.addEventListener('change', function () {
    var f = fileInput.files && fileInput.files[0];
    if (!f) return;
    var r = new FileReader();
    r.onload = function () { ta.value = String(r.result); run(); };
    r.readAsText(f);
  });
  fileLabel.appendChild(el('span', 'cc-file-text', 'Load file (.csv/.txt)'));
  fileLabel.appendChild(fileInput);
  bar.appendChild(fileLabel);

  var out = el('div', 'cc-out');
  out.setAttribute('aria-live', 'polite');
  var foot = el('p', 'cc-foot', "Metrics follow Van Calster et al. (2019), 'Calibration: the Achilles heel of predictive analytics'. Wilson 95% intervals per decile.");

  mount.classList.add('cc-root');
  mount.appendChild(intro); mount.appendChild(ta); mount.appendChild(bar);
  mount.appendChild(out); mount.appendChild(foot);

  function tile(label, value, sub, st) {
    var t = el('div', 'cc-tile');
    var l = el('div', 'cc-tile-label', label);
    if (st) { var d = el('span', 'cc-dot cc-dot-' + st); d.title = st === 'g' ? 'Within tolerance' : st === 'a' ? 'Borderline' : 'Outside tolerance'; l.appendChild(d); }
    t.appendChild(l);
    t.appendChild(el('div', 'cc-tile-val', value));
    if (sub) t.appendChild(el('div', 'cc-tile-sub', sub));
    return t;
  }

  function plot(gs) {
    var W = 360, H = 300, L = 48, R = 14, T = 12, B = 44;
    var mx = 0, i;
    for (i = 0; i < gs.length; i++) mx = Math.max(mx, gs[i].x, gs[i].y);
    var max = Math.min(1, Math.max(0.1, Math.ceil(mx * 10 - 1e-9) / 10));
    function X(v) { return L + (v / max) * (W - L - R); }
    function Y(v) { return H - B - (Math.min(v, max) / max) * (H - B - T); }
    var s = '<svg class="cc-svg" viewBox="0 0 360 300" role="img" aria-label="Calibration plot: observed rate against predicted risk by decile">';
    var steps = Math.round(max * 10), stepN = steps > 6 ? 2 : 1;
    for (i = 0; i <= steps; i += stepN) {
      var v = i / 10;
      s += '<line class="cc-grid" x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '"/>';
      s += '<text class="cc-tick" x="' + (L - 6) + '" y="' + (Y(v) + 3).toFixed(1) + '" text-anchor="end">' + Math.round(v * 100) + '%</text>';
      s += '<text class="cc-tick" x="' + X(v).toFixed(1) + '" y="' + (H - B + 14) + '" text-anchor="middle">' + Math.round(v * 100) + '%</text>';
    }
    s += '<line class="cc-axis" x1="' + L + '" x2="' + (W - R) + '" y1="' + (H - B) + '" y2="' + (H - B) + '"/>';
    s += '<line class="cc-axis" x1="' + L + '" x2="' + L + '" y1="' + T + '" y2="' + (H - B) + '"/>';
    s += '<line class="cc-diag" x1="' + X(0) + '" y1="' + Y(0) + '" x2="' + X(max) + '" y2="' + Y(max) + '"/>';
    var pts = [];
    for (i = 0; i < gs.length; i++) pts.push(X(gs[i].x).toFixed(1) + ',' + Y(gs[i].y).toFixed(1));
    s += '<polyline class="cc-line" points="' + pts.join(' ') + '"/>';
    for (i = 0; i < gs.length; i++) {
      var g = gs[i], cx = X(g.x).toFixed(1);
      s += '<line class="cc-ci" x1="' + cx + '" x2="' + cx + '" y1="' + Y(g.lo).toFixed(1) + '" y2="' + Y(g.hi).toFixed(1) + '"/>';
      s += '<circle class="cc-pt" cx="' + cx + '" cy="' + Y(g.y).toFixed(1) + '" r="3.5"><title>Predicted ' + pct(g.x) + ', observed ' + pct(g.y) + ' (n=' + g.n + ')</title></circle>';
    }
    s += '<text class="cc-lab" x="' + ((L + W - R) / 2) + '" y="' + (H - 6) + '" text-anchor="middle">Predicted risk</text>';
    s += '<text class="cc-lab" transform="translate(12 ' + ((T + H - B) / 2) + ') rotate(-90)" text-anchor="middle">Observed rate</text>';
    s += '</svg>';
    return s;
  }

  function run() {
    out.textContent = '';
    var r = parseInput(ta.value);
    if (r.error) { out.appendChild(el('p', 'cc-error', r.error)); return; }
    var m = compute(r.p, r.y);
    var wrap = el('div', 'cc-results');
    var left = el('div', 'cc-plot');
    left.innerHTML = plot(m.groups);
    var right = el('div', 'cc-side');
    var tiles = el('div', 'cc-tiles');
    tiles.appendChild(tile('AUROC', m.auc.toFixed(3), 'discrimination'));
    tiles.appendChild(tile('CITL', m.citl.toFixed(3), 'target 0', statusCitl(m.citl)));
    tiles.appendChild(tile('Slope', m.slope.toFixed(3), 'target 1', statusSlope(m.slope)));
    tiles.appendChild(tile('O/E', m.oe.toFixed(2), 'target 1', statusOE(m.oe)));
    tiles.appendChild(tile('Brier', m.brier.toFixed(3), 'lower is better'));
    tiles.appendChild(tile('n / events', m.n + ' / ' + m.events, 'rate ' + pct(m.ybar)));
    right.appendChild(tiles);
    right.appendChild(el('p', 'cc-verdict', verdict(m)));
    wrap.appendChild(left); wrap.appendChild(right);
    out.appendChild(wrap);
  }
})();
