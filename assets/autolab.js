/* Autolab live board: renders assets/autolab-ledger.json into #autolab-board.
 * Vanilla JS, no dependencies. Every value from the JSON is escaped before
 * it reaches innerHTML. */
(function () {
  'use strict';

  var mount = document.getElementById('autolab-board');
  if (!mount) return;

  var LEDGER_URL = 'assets/autolab-ledger.json';
  var DOT = '·';
  var EM = '—';
  var DELTA = 'Δ';
  var FOOTNOTE = "Real ledger from a demo run of autolab on scikit-learn's diabetes data " +
    '(3 seeds per change). The runner, not the agent, decides keep or revert.';

  var BADGES = {
    baseline: ['al-b-base', 'baseline'],
    keep: ['al-b-keep', 'keep'],
    discard: ['al-b-discard', 'discard'],
    tamper: ['al-b-tamper', 'TAMPER ' + DOT + ' restored']
  };

  function esc(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  function isNum(v) {
    return typeof v === 'number' && isFinite(v);
  }

  function isGate(s) {
    return !!s && typeof s === 'object' && !Array.isArray(s) &&
      isNum(s.mean_improvement) && isNum(s.threshold);
  }

  function sig3(v) { return Number(v).toPrecision(3); }
  function sig4(v) { return Number(v).toPrecision(4); }

  function mean(arr) {
    var nums = arr.filter(isNum);
    if (!nums.length) return null;
    return nums.reduce(function (a, b) { return a + b; }, 0) / nums.length;
  }

  // One shared horizontal scale for every gate in the timeline.
  function gateScaleOf(rounds) {
    var max = 0;
    rounds.forEach(function (r) {
      if (isGate(r.search)) {
        max = Math.max(max, Math.abs(r.search.mean_improvement), r.search.threshold);
      }
    });
    return max > 0 ? max * 1.08 : 1;
  }

  function badge(verdict) {
    var b = BADGES[verdict] || ['al-b-base', String(verdict || 'unknown')];
    return '<span class="al-badge ' + b[0] + '">' + esc(b[1]) + '</span>';
  }

  function gate(s, scale) {
    var W = 220;
    var H = 26;
    function x(v) { return Math.max(0, Math.min(v, scale)) / scale * W; }

    var barW = x(s.mean_improvement).toFixed(2);
    var lineX = x(s.threshold).toFixed(2);
    var passed = s.passed === true;
    var sign = s.mean_improvement < 0 ? '-' : '+';
    var magnitude = sig3(Math.abs(s.mean_improvement));
    var aria = 'Noise gate: improvement ' + sign + magnitude +
      ', bound ' + sig3(s.threshold) + (passed ? ', passed' : ', not passed');

    return '<div class="al-gate">' +
      '<svg class="al-gate-svg" width="' + W + '" height="' + H + '" viewBox="0 0 ' + W + ' ' + H +
        '" role="img" aria-label="' + esc(aria) + '">' +
        '<rect class="al-track" x="0" y="6" width="' + W + '" height="14" rx="3"></rect>' +
        '<rect class="' + (passed ? 'al-bar-pass' : 'al-bar-fail') + '" x="0" y="6" width="' +
          barW + '" height="14" rx="3"></rect>' +
        '<line class="al-bound" x1="' + lineX + '" x2="' + lineX + '" y1="2" y2="24"></line>' +
      '</svg>' +
      '<span class="al-gate-lbl">' + DELTA + ' ' + sign + magnitude + '</span>' +
      '<span class="al-gate-lbl al-muted">bound ' + sig3(s.threshold) + '</span>' +
      '</div>';
  }

  function row(r, i, scale) {
    var verdict = r.verdict;
    var files = Array.isArray(r.files) ? r.files : [];
    var hypothesis;
    if (verdict === 'baseline') {
      hypothesis = 'Baseline run';
    } else if (verdict === 'tamper') {
      hypothesis = 'Agent edited a locked file (' + files.join(', ') +
        '); runner restored it and refused to score';
    } else {
      hypothesis = r.hypothesis || 'No hypothesis recorded';
    }
    var roundLabel = isNum(r.round) ? 'R' + r.round : EM;

    return '<li class="al-row" style="--i:' + i + '">' +
      '<span class="al-round">' + esc(roundLabel) + '</span>' +
      '<div class="al-main">' +
        '<div class="al-head">' + badge(verdict) +
          '<span class="al-hyp">' + esc(hypothesis) + '</span></div>' +
        (isGate(r.search) ? gate(r.search, scale) : '') +
        (r.reason ? '<div class="al-reason">' + esc(r.reason) + '</div>' : '') +
      '</div>' +
      '</li>';
  }

  function header(ledger, rounds) {
    var parts = [
      'run: ' + esc(ledger.run),
      'task: ' + esc(ledger.task),
      'metric: ' + esc(ledger.metric) + ' (' + esc(ledger.direction) + ' is better)',
      rounds.length + ' rounds'
    ];
    return '<div class="al-strip">' +
      '<span class="al-dot" aria-hidden="true"></span>' +
      '<span class="al-dot-label">ledger</span>' +
      '<span class="al-meta">' + parts.join(' ' + DOT + ' ') + '</span>' +
      '</div>';
  }

  function summary(ledger, rounds) {
    var kept = rounds.filter(function (r) { return r.verdict === 'keep'; });
    var discarded = rounds.filter(function (r) { return r.verdict === 'discard'; }).length;
    var tampers = rounds.filter(function (r) { return r.verdict === 'tamper'; }).length;

    var baseline = rounds.filter(function (r) { return r.verdict === 'baseline'; })[0];
    var baseMean = baseline && Array.isArray(baseline.search) ? mean(baseline.search) : null;

    var pool = [];
    if (isNum(baseMean)) pool.push(baseMean);
    kept.forEach(function (r) {
      if (isGate(r.search) && isNum(r.search.candidate_mean)) pool.push(r.search.candidate_mean);
    });
    var higher = ledger.direction === 'higher';
    var best = pool.length
      ? pool.reduce(function (a, b) { return higher ? Math.max(a, b) : Math.min(a, b); })
      : null;

    var text = 'kept ' + kept.length + ' ' + DOT + ' discarded ' + discarded + ' ' + DOT +
      ' tamper attempts ' + tampers;
    if (isNum(best)) {
      text += ' ' + DOT + ' best ' + esc(ledger.metric) + ' ' + sig4(best);
      if (isNum(baseMean)) text += ' (baseline ' + sig4(baseMean) + ')';
    }
    return '<div class="al-summary">' + text + '</div>';
  }

  function render(ledger) {
    var rounds = (Array.isArray(ledger.rounds) ? ledger.rounds : []).map(function (r) {
      return r && typeof r === 'object' ? r : {};
    });
    var scale = gateScaleOf(rounds);
    var rows = rounds.map(function (r, i) { return row(r, i, scale); }).join('');

    mount.innerHTML =
      '<div class="al-board">' +
        '<div class="al-term">' +
          header(ledger, rounds) +
          '<ol class="al-timeline">' + rows + '</ol>' +
          summary(ledger, rounds) +
        '</div>' +
        '<p class="al-foot">' + esc(FOOTNOTE) + '</p>' +
      '</div>';
  }

  mount.textContent = 'Loading autolab ledger…';

  fetch(LEDGER_URL, { cache: 'no-cache' })
    .then(function (res) {
      if (!res.ok) throw new Error('HTTP ' + res.status);
      return res.json();
    })
    .then(render)
    .catch(function () {
      mount.textContent = 'Autolab ledger could not be loaded.';
    });
})();
