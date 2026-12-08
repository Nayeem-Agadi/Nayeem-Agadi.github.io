/* Command palette: vanilla JS, no dependencies.
 * Open: Ctrl+K / Cmd+K, "/" outside form fields, or any [data-open-palette] element.
 * Close: Esc or click on the backdrop.
 */
(function () {
  'use strict';

  if (window.__cpPalette) return;
  window.__cpPalette = true;

  var NS = 'cp-';
  var GITHUB_URL = 'https://github.com/Nayeem-Agadi';
  var LINKEDIN_URL = 'https://www.linkedin.com/in/mohammed-nayeem-agadi';

  var backdrop = null;
  var panel = null;
  var input = null;
  var listbox = null;
  var optionNodes = [];
  var commands = [];   // gathered at open time
  var shown = [];      // ranked results: { cmd, positions }
  var active = -1;
  var isOpen = false;
  var lastFocus = null;
  var savedOverflow = '';

  function prefersReducedMotion() {
    return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  }

  function textOf(node) {
    return ((node && node.textContent) || '').replace(/\s+/g, ' ').trim();
  }

  function makeEl(tag, className, attrs) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (attrs) {
      for (var key in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, key)) node.setAttribute(key, attrs[key]);
      }
    }
    return node;
  }

  function isEditable(target) {
    if (!target || target.nodeType !== 1) return false;
    var tag = target.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable === true;
  }

  /* ---------- command gathering ---------- */

  function scrollToSection(section) {
    return function () {
      section.scrollIntoView({
        behavior: prefersReducedMotion() ? 'auto' : 'smooth',
        block: 'start'
      });
    };
  }

  function copyPageLink() {
    var url = location.href;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(url).catch(function () {});
      return;
    }
    // Fallback for older browsers without the async clipboard API.
    var ta = makeEl('textarea', null, { 'aria-hidden': 'true' });
    ta.value = url;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (err) { /* ignore */ }
    document.body.removeChild(ta);
  }

  function gatherCommands() {
    var cmds = [];
    var i;

    var sections = document.querySelectorAll('section[id]');
    for (i = 0; i < sections.length; i++) {
      var section = sections[i];
      var h2 = section.querySelector('h2');
      var sectionName = textOf(h2) || section.id;
      cmds.push({ label: 'Go to ' + sectionName, tag: 'section', run: scrollToSection(section) });
    }

    var labs = document.querySelectorAll('[data-lab]');
    for (i = 0; i < labs.length; i++) {
      (function (node) {
        var h3 = node.querySelector('h3');
        var labName = textOf(h3) || textOf(node) || node.getAttribute('data-lab');
        cmds.push({
          label: 'Open lab: ' + labName,
          tag: 'lab',
          run: function () { node.click(); }
        });
      })(labs[i]);
    }

    var notes = document.querySelectorAll('a[data-note]');
    for (i = 0; i < notes.length; i++) {
      (function (link) {
        var noteName = textOf(link) || link.getAttribute('href');
        cmds.push({
          label: 'Read note: ' + noteName,
          tag: 'note',
          run: function () { location.href = link.href; }
        });
      })(notes[i]);
    }

    cmds.push({
      label: 'Toggle light / dark theme',
      tag: 'action',
      run: function () {
        if (typeof window.toggleTheme === 'function') window.toggleTheme();
      }
    });
    cmds.push({
      label: 'Open GitHub',
      tag: 'action',
      run: function () { window.open(GITHUB_URL, '_blank', 'noopener'); }
    });
    cmds.push({
      label: 'Open LinkedIn',
      tag: 'action',
      run: function () { window.open(LINKEDIN_URL, '_blank', 'noopener'); }
    });
    cmds.push({
      label: 'Copy page link',
      tag: 'action',
      run: copyPageLink
    });

    return cmds;
  }

  /* ---------- fuzzy matching ---------- */

  function rangeOf(start, length) {
    var out = [];
    for (var k = 0; k < length; k++) out.push(start + k);
    return out;
  }

  // Returns null when the query is not a subsequence of the label.
  // contiguous: 0 when the query appears verbatim, 1 when only as a subsequence.
  function matchLabel(query, label) {
    var q = query.toLowerCase();
    var t = label.toLowerCase();

    var idx = t.indexOf(q);
    if (idx !== -1) {
      return { contiguous: 0, index: idx, positions: rangeOf(idx, q.length) };
    }

    var positions = [];
    var from = 0;
    for (var i = 0; i < q.length; i++) {
      var j = t.indexOf(q.charAt(i), from);
      if (j === -1) return null;
      positions.push(j);
      from = j + 1;
    }
    return { contiguous: 1, index: positions[0], positions: positions };
  }

  function rankCommands(query) {
    var results = [];
    var i;
    if (!query) {
      for (i = 0; i < commands.length; i++) {
        results.push({ cmd: commands[i], positions: [], order: i, contiguous: 0, index: 0 });
      }
      return results;
    }
    for (i = 0; i < commands.length; i++) {
      var m = matchLabel(query, commands[i].label);
      if (m) {
        results.push({
          cmd: commands[i],
          positions: m.positions,
          order: i,
          contiguous: m.contiguous,
          index: m.index
        });
      }
    }
    results.sort(function (a, b) {
      return (a.contiguous - b.contiguous) || (a.index - b.index) || (a.order - b.order);
    });
    return results;
  }

  /* ---------- rendering ---------- */

  function renderHighlighted(container, label, positions) {
    var marked = {};
    for (var p = 0; p < positions.length; p++) marked[positions[p]] = true;

    var buffer = '';
    var bufferMarked = false;

    function flush() {
      if (!buffer) return;
      if (bufferMarked) {
        var mk = makeEl('mark');
        mk.textContent = buffer;
        container.appendChild(mk);
      } else {
        container.appendChild(document.createTextNode(buffer));
      }
      buffer = '';
    }

    for (var i = 0; i < label.length; i++) {
      var on = !!marked[i];
      if (on !== bufferMarked) {
        flush();
        bufferMarked = on;
      }
      buffer += label.charAt(i);
    }
    flush();
  }

  function setActive(index) {
    if (!shown.length) {
      active = -1;
      return;
    }
    active = (index + shown.length) % shown.length;
    for (var i = 0; i < optionNodes.length; i++) {
      var on = i === active;
      optionNodes[i].setAttribute('aria-selected', on ? 'true' : 'false');
      optionNodes[i].classList.toggle(NS + 'active', on);
    }
    input.setAttribute('aria-activedescendant', optionNodes[active].id);
    optionNodes[active].scrollIntoView({ block: 'nearest' });
  }

  function render() {
    var query = input.value.trim();
    shown = rankCommands(query);
    optionNodes = [];
    listbox.textContent = '';

    if (!shown.length) {
      var empty = makeEl('li', NS + 'empty', { role: 'presentation' });
      empty.textContent = 'No matching commands';
      listbox.appendChild(empty);
      input.removeAttribute('aria-activedescendant');
      active = -1;
      return;
    }

    for (var i = 0; i < shown.length; i++) {
      (function (index) {
        var row = shown[index];
        var li = makeEl('li', NS + 'item', {
          role: 'option',
          id: NS + 'opt-' + index,
          'aria-selected': 'false'
        });
        var labelEl = makeEl('span', NS + 'label');
        renderHighlighted(labelEl, row.cmd.label, row.positions);
        var tagEl = makeEl('span', NS + 'tag');
        tagEl.textContent = row.cmd.tag;
        li.appendChild(labelEl);
        li.appendChild(tagEl);
        li.addEventListener('mouseenter', function () { setActive(index); });
        li.addEventListener('click', function (e) {
          e.preventDefault();
          runAt(index);
        });
        listbox.appendChild(li);
        optionNodes.push(li);
      })(i);
    }
    setActive(0);
  }

  /* ---------- open / close / run ---------- */

  function open() {
    var dlg = document.querySelector("dialog[open]"); if (dlg) dlg.close();
    if (isOpen || !backdrop) return;
    lastFocus = document.activeElement;
    commands = gatherCommands();
    isOpen = true;
    savedOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    input.value = '';
    backdrop.hidden = false;
    render();
    input.focus();
  }

  function close() {
    if (!isOpen) return;
    isOpen = false;
    backdrop.hidden = true;
    document.body.style.overflow = savedOverflow;
    var back = lastFocus;
    lastFocus = null;
    if (back && typeof back.focus === 'function' && document.contains(back)) {
      back.focus({ preventScroll: true });
    }
  }

  function runAt(index) {
    var row = shown[index];
    if (!row) return;
    close();
    try {
      row.cmd.run();
    } catch (err) {
      if (window.console) console.error('[palette]', err);
    }
  }

  function step(delta) {
    if (shown.length) setActive(active + delta);
  }

  /* ---------- DOM construction ---------- */

  function build() {
    backdrop = makeEl('div', NS + 'backdrop');
    backdrop.hidden = true;

    panel = makeEl('div', NS + 'panel', {
      role: 'dialog',
      'aria-modal': 'true',
      'aria-label': 'Command palette'
    });

    input = makeEl('input', NS + 'input', {
      type: 'text',
      placeholder: 'Type a command…',
      role: 'combobox',
      'aria-expanded': 'true',
      'aria-autocomplete': 'list',
      'aria-controls': NS + 'listbox',
      'aria-label': 'Command',
      autocomplete: 'off',
      autocapitalize: 'off',
      spellcheck: 'false'
    });

    listbox = makeEl('ul', NS + 'list', {
      role: 'listbox',
      id: NS + 'listbox',
      'aria-label': 'Commands'
    });

    var foot = makeEl('div', NS + 'foot');
    foot.textContent = '↑↓ navigate · ↵ run · esc close';

    input.addEventListener('input', render);

    panel.appendChild(input);
    panel.appendChild(listbox);
    panel.appendChild(foot);
    backdrop.appendChild(panel);
    document.body.appendChild(backdrop);

    backdrop.addEventListener('click', function (e) {
      if (e.target === backdrop) close();
    });
  }

  /* ---------- global listeners ---------- */

  function onKeyDown(e) {
    if (isOpen) {
      if (e.isComposing) return;
      switch (e.key) {
        case 'Escape':
        case 'Esc':
          e.preventDefault();
          close();
          return;
        case 'ArrowDown':
          e.preventDefault();
          step(1);
          return;
        case 'ArrowUp':
          e.preventDefault();
          step(-1);
          return;
        case 'Enter':
          e.preventDefault();
          if (active >= 0) runAt(active);
          return;
        case 'Tab':
          e.preventDefault();
          input.focus();
          return;
        default:
          break;
      }
      if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === 'k' || e.key === 'K')) {
        e.preventDefault();
        close();
      }
      return; // other keys fall through to the input
    }

    var mod = e.ctrlKey || e.metaKey;
    if (mod && !e.altKey && !e.shiftKey && (e.key === 'k' || e.key === 'K')) {
      e.preventDefault();
      open();
      return;
    }
    if (e.key === '/' && !mod && !e.altKey && !isEditable(e.target)) {
      e.preventDefault();
      open();
    }
  }

  function onDocumentClick(e) {
    var target = e.target;
    if (!target || target.nodeType !== 1) return;
    var trigger = target.closest ? target.closest('[data-open-palette]') : null;
    if (trigger) {
      e.preventDefault();
      open();
    }
  }

  // Keep keyboard focus inside the dialog while it is open (aria-modal).
  function onFocusIn(e) {
    if (isOpen && backdrop && !backdrop.contains(e.target)) {
      input.focus({ preventScroll: true });
    }
  }

  function init() {
    build();
    document.addEventListener('keydown', onKeyDown, true);
    document.addEventListener('click', onDocumentClick);
    document.addEventListener('focusin', onFocusIn);
  }

  window.openPalette = open;

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
