(function () {
  'use strict';

  var DATA_URL = 'assets/paper-chunks.json';
  var K1 = 1.2;
  var B = 0.75;
  var SYN_WEIGHT = 0.5;
  var TOP_N = 3;
  var NO_MATCH = 'No passage matched. Try words like calibration, AUROC, recalibration, incidence, limitations.';
  var PLACEHOLDER = 'Ask the paper… e.g. how many patients to recalibrate?';
  var NOTE = 'Keyword search (BM25) over passages from the paper and its public README. It quotes the paper; it does not generate answers.';
  var CHIPS = [
    'How many local patients to recalibrate?',
    'Does discrimination transfer?',
    'Why is calibration off?',
    'What are the limitations?'
  ];
  var STOP = new Set('the a an of to in and or is are was were for on by with it its as at be that this from does do how what why many much'.split(' '));
  var SYN = {
    recalibrate: ['recalibration', 'update', 'updating'],
    patients: ['patient', 'local'],
    transfer: ['transfers', 'transferred', 'travels', 'external'],
    calibration: ['calibrated', 'citl', 'slope', 'o/e', 'miscalibration'],
    discrimination: ['auroc', 'ranks'],
    limitations: ['limitation', 'limited'],
    off: ['miscalibration', 'over-predicted', 'under-predicted']
  };

  function synFor(key) {
    return Object.prototype.hasOwnProperty.call(SYN, key) ? SYN[key] : [];
  }

  // Lowercase alphanumeric tokens, length >= 2, stopwords dropped.
  function rawTokens(s) {
    return String(s).toLowerCase().split(/[^a-z0-9]+/).filter(function (t) {
      return t.length >= 2 && !STOP.has(t);
    });
  }

  // Light stemmer: strip a trailing "s" from tokens longer than 3 characters.
  function stem(t) {
    return t.length > 3 && t.charAt(t.length - 1) === 's' ? t.slice(0, -1) : t;
  }

  // Passages with markdown pipe tables -> plain text.
  function cleanText(s) {
    return String(s)
      .replace(/:?-{3,}:?/g, ' ')
      .replace(/^[\s|]+|[\s|]+$/g, '')
      .replace(/\s*\|\s*/g, ' · ')
      .replace(/(?:\s*·\s*){2,}/g, ' · ')
      .replace(/^\s*·\s*|\s*·\s*$/g, '')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function buildIndex(chunks) {
    var docs = chunks.map(function (c) {
      var display = cleanText(c.text || '');
      var section = String(c.section || '');
      var terms = rawTokens(section + ' ' + display).map(stem);
      var tf = new Map();
      terms.forEach(function (t) { tf.set(t, (tf.get(t) || 0) + 1); });
      return { section: section, display: display, tf: tf, len: terms.length };
    });
    var df = new Map();
    docs.forEach(function (d) {
      d.tf.forEach(function (_, t) { df.set(t, (df.get(t) || 0) + 1); });
    });
    var total = docs.reduce(function (s, d) { return s + d.len; }, 0);
    var avgdl = (total / (docs.length || 1)) || 1;
    return { docs: docs, df: df, N: docs.length, avgdl: avgdl };
  }

  // Returns stemmed query terms with weights (original 1, synonym 0.5),
  // plus the raw/stemmed surface forms used for highlighting.
  function expandQuery(q) {
    var weights = new Map();
    var hl = new Set();
    function add(raw, w) {
      var s = stem(raw);
      hl.add(raw);
      hl.add(s);
      if ((weights.get(s) || 0) < w) weights.set(s, w);
    }
    rawTokens(q).forEach(function (t) {
      add(t, 1);
      var syns = synFor(t).concat(synFor(stem(t)));
      syns.forEach(function (phrase) {
        rawTokens(phrase).forEach(function (r) { add(r, SYN_WEIGHT); });
      });
    });
    return { weights: weights, hl: hl };
  }

  function search(index, q) {
    var ex = expandQuery(q);
    var scored = index.docs.map(function (d, i) {
      var s = 0;
      ex.weights.forEach(function (w, t) {
        var f = d.tf.get(t);
        if (!f) return;
        var n = index.df.get(t);
        var idf = Math.log(1 + (index.N - n + 0.5) / (n + 0.5));
        s += w * idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * d.len / index.avgdl));
      });
      return { doc: d, score: s, i: i };
    });
    var ranked = scored.filter(function (r) { return r.score > 0; })
      .sort(function (a, b) { return b.score - a.score || a.i - b.i; });
    return { hl: ex.hl, ranked: ranked };
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function escapeRe(s) {
    return s.replace(/[.*+?^${}()|[\]\\\/]/g, '\\$&');
  }

  // Whole-word, case-insensitive <mark>. Text is escaped per segment so that
  // entity names such as "&lt;" can never be matched by a query term.
  function highlight(text, terms) {
    var list = Array.from(terms).filter(Boolean)
      .sort(function (a, b) { return b.length - a.length; })
      .map(escapeRe);
    if (!list.length) return escapeHtml(text);
    var re = new RegExp('\\b(?:' + list.join('|') + ')\\b', 'gi');
    var out = '';
    var last = 0;
    var m;
    while ((m = re.exec(text))) {
      out += escapeHtml(text.slice(last, m.index)) + '<mark>' + escapeHtml(m[0]) + '</mark>';
      last = m.index + m[0].length;
    }
    return out + escapeHtml(text.slice(last));
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      cleanText: cleanText,
      rawTokens: rawTokens,
      stem: stem,
      buildIndex: buildIndex,
      expandQuery: expandQuery,
      search: search,
      highlight: highlight
    };
  }

  if (typeof document === 'undefined') return;

  var loading = null;
  var indexCache = null;

  function load() {
    if (indexCache) return Promise.resolve(indexCache);
    if (!loading) {
      loading = fetch(DATA_URL)
        .then(function (r) {
          if (!r.ok) throw new Error('HTTP ' + r.status);
          return r.json();
        })
        .then(function (chunks) {
          if (!Array.isArray(chunks)) throw new Error('bad data');
          indexCache = buildIndex(chunks);
          return indexCache;
        })
        .catch(function (err) {
          loading = null;
          throw err;
        });
    }
    return loading;
  }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function showMessage(box, text) {
    box.textContent = '';
    box.appendChild(el('p', 'ap-msg', text));
  }

  function renderResults(box, result, query) {
    box.textContent = '';
    if (!query) return;
    if (!result.ranked.length) {
      showMessage(box, NO_MATCH);
      return;
    }
    var best = result.ranked[0].score;
    result.ranked.slice(0, TOP_N).forEach(function (r) {
      var card = el('div', 'ap-card');
      card.appendChild(el('div', 'ap-section', r.doc.section));
      var p = el('p', 'ap-text');
      p.innerHTML = highlight(r.doc.display, result.hl);
      card.appendChild(p);
      var pct = Math.max(4, Math.round(r.score / best * 100));
      var bar = el('div', 'ap-bar');
      bar.setAttribute('role', 'img');
      bar.setAttribute('aria-label', 'Relevance ' + pct + '%');
      var fill = el('span');
      fill.style.width = pct + '%';
      bar.appendChild(fill);
      card.appendChild(bar);
      box.appendChild(card);
    });
  }

  function mount(root) {
    root.classList.add('ap-root');

    var form = el('form', 'ap-form');
    form.setAttribute('role', 'search');
    var input = el('input', 'ap-input');
    input.type = 'search';
    input.placeholder = PLACEHOLDER;
    input.setAttribute('aria-label', 'Ask the paper');
    var btn = el('button', 'ap-btn', 'Search');
    btn.type = 'submit';
    form.appendChild(input);
    form.appendChild(btn);

    var chips = el('div', 'ap-chips');
    CHIPS.forEach(function (text) {
      var c = el('button', 'ap-chip', text);
      c.type = 'button';
      chips.appendChild(c);
    });

    var results = el('div', 'ap-results');
    results.setAttribute('aria-live', 'polite');
    var note = el('p', 'ap-note', NOTE);

    root.appendChild(form);
    root.appendChild(chips);
    root.appendChild(results);
    root.appendChild(note);

    var seq = 0;
    function run(q) {
      q = String(q || '').trim();
      var my = ++seq;
      if (!q) {
        results.textContent = '';
        return;
      }
      if (!indexCache) showMessage(results, 'Loading passages…');
      load().then(function (index) {
        if (my !== seq) return;
        renderResults(results, search(index, q), q);
      }, function () {
        if (my !== seq) return;
        showMessage(results, 'Could not load the passages.');
      });
    }

    input.addEventListener('focus', function () {
      load().catch(function () { /* reported on search */ });
    });
    form.addEventListener('submit', function (e) {
      e.preventDefault();
      run(input.value);
    });
    chips.addEventListener('click', function (e) {
      var chip = e.target.closest('.ap-chip');
      if (!chip) return;
      input.value = chip.textContent;
      run(chip.textContent);
    });
  }

  var root = document.getElementById('askpaper');
  if (root) mount(root);
})();
