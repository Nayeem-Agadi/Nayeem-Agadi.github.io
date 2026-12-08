(() => {
  const dlg = document.getElementById("lab");
  if (!dlg) return;
  const root = document.getElementById("labroot"), title = document.getElementById("labtitle"),
    foot = document.getElementById("labfoot"), path = document.getElementById("labpath");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const h = (html) => { root.innerHTML = html; return root; };
  const $ = (q) => root.querySelector(q);
  let timers = [];
  const later = (f, ms) => timers.push(setTimeout(f, reduce ? 0 : ms));

  /* ---------- 1. AKI: model arena (Table 2 of the paper) ---------- */
  const AKI = {
    models: ["Creatinine only", "Logistic regression", "Gradient boosting"],
    auroc: { AB: [[0.767, 0.752, 0.780], [0.778, 0.764, 0.791], [0.797, 0.783, 0.810]], BA: [[0.723, 0.710, 0.736], [0.768, 0.757, 0.780], [0.777, 0.766, 0.789]] },
    citl: { trained: { AB: [-0.521, -0.608, -0.399], BA: [0.441, 0.419, 0.431] }, recal: { AB: [-0.023, -0.065, 0.020], BA: [-0.141, -0.103, -0.163] } },
    slope: { trained: { AB: [0.674, 0.744, 0.881], BA: [1.279, 3.185, 1.095] }, recal: { AB: [0.883, 0.898, 0.956], BA: [1.126, 1.097, 1.081] } },
  };
  function aki() {
    path.textContent = "~/aki-icu-transport/arena";
    title.textContent = "Model arena: what survives the move to a new hospital?";
    h(`<div class="seg" id="dir"><button data-v="AB" class="on">Train A &rarr; test B</button><button data-v="BA">Train B &rarr; test A</button></div>
      <div class="seg" id="state"><button data-v="trained" class="on">As trained</button><button data-v="recal">Recalibrated on 500</button></div>
      <div class="arena">
        <div><h4>Discrimination <small>AUROC, 95% CI</small></h4><svg id="auc" viewBox="0 0 320 150"></svg><p class="cap">Doesn't change with recalibration: ranking travels.</p></div>
        <div><h4>Calibration-in-the-large <small>target 0</small></h4><svg id="citl" viewBox="0 0 320 150"></svg><p class="cap">Below 0: risk over-predicted. Above 0: under-predicted.</p></div>
        <div><h4>Calibration slope <small>target 1</small></h4><svg id="slope" viewBox="0 0 320 150"></svg><p class="cap">Below 1: predictions too extreme. Above 1: too timid.</p></div>
      </div>`);
    foot.innerHTML = `Real estimates from Table 2 of the manuscript. <a href="https://github.com/Nayeem-Agadi/aki-icu-transport">Code and models &rarr;</a>`;
    let dir = "AB", st = "trained";
    const col = ["var(--muted)", "#7b5cd6", "var(--accent)"];
    const plot = (svg, vals, lo, hi, target, ci) => {
      const x = (v) => 110 + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * 200;
      let g = ci ? "" : `<line x1="${x(target)}" y1="8" x2="${x(target)}" y2="128" class="tgt"/>`;
      vals.forEach((v, i) => {
        const y = 28 + i * 40, val = Array.isArray(v) ? v[0] : v;
        g += `<text x="0" y="${y + 4}" class="lab">${AKI.models[i].replace("Logistic regression","Logistic reg.").replace("Gradient boosting","Grad. boosting")}</text>`;
        if (ci) g += `<line x1="${x(v[1])}" y1="${y}" x2="${x(v[2])}" y2="${y}" stroke="${col[i]}" stroke-width="3" class="mv"/>`;
        else g += `<line x1="${x(target)}" y1="${y}" x2="${x(val)}" y2="${y}" stroke="${col[i]}" stroke-width="6" stroke-linecap="round" class="mv"/>`;
        g += `<circle cx="${x(val)}" cy="${y}" r="5" fill="${col[i]}" class="mv"/><text x="${Math.min(x(val) + 8, 290)}" y="${y - 8}" class="num">${val.toFixed(3)}${val > hi ? "&rarr;" : ""}</text>`;
      });
      g += `<text x="110" y="146" class="ax">${lo}</text><text x="310" y="146" class="ax" text-anchor="end">${hi}</text>`;
      svg.innerHTML = g;
    };
    const draw = () => {
      plot($("#auc"), AKI.auroc[dir], 0.7, 0.82, 0.8, true);
      plot($("#citl"), AKI.citl[st][dir], -0.7, 0.7, 0, false);
      plot($("#slope"), AKI.slope[st][dir], 0.5, 1.5, 1, false);
    };
    root.querySelectorAll(".seg").forEach((seg) => seg.addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      seg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      seg.id === "dir" ? (dir = b.dataset.v) : (st = b.dataset.v); draw();
    }));
    draw();
  }

  /* ---------- 2. Production planning: solver console + cost ledger (repo README) ---------- */
  const COST = [["Production", 1054.89, 1039.04], ["Changeovers", 11.52, 9.80], ["Inventory carrying", 7.09, 13.20], ["Backorder penalty", 49.73, 0.68], ["Service shortfall", 9.20, 2.13], ["Overtime", 2.72, 0.08]];
  const LEVERS = [["Changeover time and cost −40%", -4.35], ["+2 changeover slots per line per month", -0.70], ["Flex cell capacity +15%", -0.38], ["Overtime cap 15% → 25%", -0.02], ["Service target 95% → 98%", 2.03]];
  function milp() {
    path.textContent = "~/production-planning-optimiser/solve";
    title.textContent = "Solver console: 18 months, 30 SKUs, 3 lines";
    h(`<pre class="term" id="term"></pre>
      <div class="seg" id="plan"><button data-v="1" class="on">Lot-for-lot heuristic</button><button data-v="2">MILP optimum</button></div>
      <div id="ledger" class="ledger"></div>
      <h4>What-if levers <small>change in total cost vs optimised baseline</small></h4><div id="levers" class="ledger"></div>`);
    foot.innerHTML = `Figures from the project README. The order data are simulated by a documented, seeded generator. <a href="https://github.com/Nayeem-Agadi/production-planning-optimiser">Code &rarr;</a>`;
    const lines = [
      "$ make pipeline",
      "[clean]     1,250,000 order lines  →  audit reconciles row for row",
      "[forecast]  4 models per SKU, rolling-origin backtest",
      "            selected: WAPE 19.2%  MASE 0.61",
      "[milp]      capacitated lot-sizing, HiGHS (single-threaded, deterministic)",
      "            3,690 variables  (1,008 binary changeovers)",
      "            3,288 constraints",
      "            gap 0.1%  ·  solved in ~10 s",
      "[result]    service 99.51%  ·  peak utilisation 104%",
      "            total £1,064.93m  vs  £1,135.16m lot-for-lot  (−6.19%)",
    ];
    const term = $("#term"); let i = 0;
    const type = () => { if (i < lines.length) { term.textContent += (i ? "\n" : "") + lines[i++]; later(type, 260); } };
    type();
    let plan = 1;
    const max = Math.max(...COST.slice(1).map((c) => Math.max(c[1], c[2])));
    const ledger = () => {
      const tot = plan === 1 ? 1135.16 : 1064.93;
      $("#ledger").innerHTML = COST.map((c) => {
        const v = c[plan], w = c[0] === "Production" ? 100 : (v / max) * 100;
        return `<div class="row"><span>${c[0]}${c[0] === "Production" ? " <small>(off scale)</small>" : ""}</span><i><em style="width:${w}%" class="${c[0] === "Production" ? "big" : ""}"></em></i><b>£${v.toFixed(2)}m</b></div>`;
      }).join("") + `<div class="row tot"><span>Total</span><i></i><b>£${tot.toFixed(2)}m</b></div>`;
    };
    $("#plan").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      $("#plan").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); plan = +b.dataset.v; ledger();
    });
    ledger();
    $("#levers").innerHTML = LEVERS.map(([n, v]) => `<div class="row lev"><span>${n}</span><i class="div"><em style="${v < 0 ? "right:50%" : "left:50%"};width:${Math.abs(v) / 4.35 * 50}%" class="${v < 0 ? "good" : "bad"}"></em></i><b>${v < 0 ? "−" : "+"}£${Math.abs(v).toFixed(2)}m</b></div>`).join("");
  }

  /* ---------- 3. Emotion analysis: live aspect tagger (exact port of _detect_aspect) ---------- */
  const LEX = {
    product_quality: ["quality", "fabric", "material", "stitching", "durable", "soft", "fit", "size", "colour", "color", "design", "style", "comfortable", "worn", "looks", "feel", "texture", "finish"],
    delivery: ["delivery", "shipping", "arrived", "package", "dispatch", "delay", "late", "fast", "quick", "slow", "courier", "tracking", "parcel"],
    price: ["price", "value", "expensive", "cheap", "cost", "worth", "money", "afford", "bargain", "overpriced", "reasonable", "discount", "sale"],
    customer_service: ["service", "support", "help", "staff", "return", "refund", "exchange", "response", "complaint", "contact", "email", "customer care"],
    brand_image: ["brand", "reputation", "trust", "loyal", "recommend", "again", "always", "never", "disappointed", "impressed", "love", "hate"],
  };
  const AC = { product_quality: "#2e9e5b", delivery: "#d17b0f", price: "#7b5cd6", customer_service: "#c2410c", brand_image: "#0b6fa4" };
  function absa() {
    path.textContent = "~/emotion-analysis-modernised/absa";
    title.textContent = "Aspect tagger: what is this review actually about?";
    h(`<textarea id="rev" rows="3" spellcheck="false">Love the fabric and the fit, but delivery was so slow and the refund took weeks. Overpriced for the quality.</textarea>
      <div class="chips"><button data-t="Arrived late and the parcel was damaged. Courier tracking never updated.">delivery rant</button><button data-t="Great value in the sale, such a bargain! Would recommend this brand again.">happy shopper</button><button data-t="Staff ignored my complaint email and refused the exchange.">service fail</button></div>
      <div id="hl" class="hl"></div><div id="ab" class="ledger"></div><p class="verdict" id="asp"></p>`);
    foot.innerHTML = `Runs the repo's own aspect lexicon and scoring rule in your browser (substring match, one point per keyword). The DeBERTa-v3 emotion model runs in Python. <a href="https://github.com/Nayeem-Agadi/emotion-analysis-modernised">Code &rarr;</a>`;
    const esc = (t) => t.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
    const run = () => {
      const t = $("#rev").value, low = t.toLowerCase(), sc = {}, marks = [];
      for (const [a, kws] of Object.entries(LEX)) {
        sc[a] = 0;
        for (const k of kws) { let i = low.indexOf(k); if (i >= 0) { sc[a]++; while (i >= 0) { marks.push([i, i + k.length, a]); i = low.indexOf(k, i + 1); } } }
      }
      marks.sort((x, y) => x[0] - y[0] || y[1] - x[1]);
      let out = "", pos = 0;
      for (const [s, e, a] of marks) { if (s < pos) continue; out += esc(t.slice(pos, s)) + `<mark style="--c:${AC[a]}" title="${a}">${esc(t.slice(s, e))}</mark>`; pos = e; }
      $("#hl").innerHTML = out + esc(t.slice(pos));
      const mx = Math.max(1, ...Object.values(sc));
      $("#ab").innerHTML = Object.entries(sc).map(([a, v]) => `<div class="row"><span>${a}</span><i><em style="width:${v / mx * 100}%;background:${AC[a]}"></em></i><b>${v}</b></div>`).join("");
      const best = Object.keys(sc).reduce((a, b) => (sc[b] > sc[a] ? b : a));
      $("#asp").innerHTML = `_detect_aspect() &rarr; <b style="color:${sc[best] ? AC[best] : "inherit"}">${sc[best] ? best : "general"}</b>`;
    };
    $("#rev").addEventListener("input", run);
    root.querySelector(".chips").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { $("#rev").value = b.dataset.t; run(); } });
    run();
  }

  /* ---------- 4. autolab: noise gate playground (toy simulation of the accept rule) ---------- */
  const T95 = { 3: 2.920, 5: 2.132, 10: 1.833, 20: 1.729 };
  function gate() {
    path.textContent = "~/autolab/gate";
    title.textContent = "Noise gate: real improvement, or a lucky seed?";
    h(`<div class="ctl"><label>True gain of the agent's change <output id="gv"></output><input type="range" id="g" min="0" max="2" step="0.05" value="0.6"></label>
      <label>Seed-to-seed noise (SD) <output id="sv"></output><input type="range" id="sd" min="0.2" max="2" step="0.05" value="1"></label>
      <div class="seg" id="n"><span>Seeds</span><button data-v="3">3</button><button data-v="5" class="on">5</button><button data-v="10">10</button><button data-v="20">20</button></div></div>
      <svg id="dots" viewBox="0 0 520 120"></svg>
      <div class="verdicts"><div><small>Naive rule: keep if the first run improved</small><b id="naive"></b></div><div><small>autolab: keep if mean gain beats the one-sided 95% t bound</small><b id="smart"></b></div></div>
      <div class="sim"><button id="reroll">&#8635; re-roll seeds</button><button id="mc">simulate 1,000 changes that do nothing</button><span id="mcout"></span></div>`);
    foot.innerHTML = `A toy simulation of autolab's accept rule, not real run data. The same problem is studied in recent work on accept rules for autonomous ML research, which finds that keep-if-better loops accept about half of changes that truly do nothing.`;
    let n = 5, seed = 7;
    const rng = (s) => () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
    const normal = (r) => { let u = 0, v = 0; while (!u) u = r(); v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    const decide = (d) => { const m = d.reduce((a, b) => a + b, 0) / d.length, s = Math.sqrt(d.reduce((a, b) => a + (b - m) ** 2, 0) / (d.length - 1)), bd = T95[d.length] * s / Math.sqrt(d.length); return { m, bd, keep: m > bd }; };
    const run = () => {
      const g = +$("#g").value, sd = +$("#sd").value; $("#gv").textContent = g.toFixed(2); $("#sv").textContent = sd.toFixed(2);
      const r = rng(seed), d = Array.from({ length: n }, () => g + sd * normal(r)), { m, bd, keep } = decide(d);
      const x = (v) => 260 + Math.max(-250, Math.min(250, v * 60));
      let s = `<line x1="260" y1="10" x2="260" y2="100" class="tgt"/><text x="264" y="114" class="ax">0 = no change</text>`;
      s += `<rect x="260" y="40" width="${Math.max(0, x(bd) - 260)}" height="30" class="band"/><text x="${x(bd) + 4}" y="36" class="ax">noise bound ${bd.toFixed(2)}</text>`;
      d.forEach((v, i) => (s += `<circle cx="${x(v)}" cy="${55 + ((i % 5) - 2) * 6}" r="5" class="seed${i === 0 ? " first" : ""}" style="animation-delay:${i * 60}ms"/>`));
      s += `<line x1="${x(m)}" y1="22" x2="${x(m)}" y2="88" class="mean"/><text x="${x(m) + 4}" y="96" class="num">mean ${m.toFixed(2)}</text>`;
      $("#dots").innerHTML = s;
      $("#naive").textContent = d[0] > 0 ? "KEEP" : "REVERT"; $("#naive").className = d[0] > 0 ? "k" : "r";
      $("#smart").textContent = keep ? "KEEP" : "REVERT"; $("#smart").className = keep ? "k" : "r";
    };
    ["#g", "#sd"].forEach((q) => $(q).addEventListener("input", run));
    $("#n").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; $("#n").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); n = +b.dataset.v; run(); });
    $("#reroll").addEventListener("click", () => { seed = (seed * 48271) % 2147483647; run(); });
    $("#mc").addEventListener("click", () => {
      const r = rng(seed + 99), sd = +$("#sd").value; let a = 0, b = 0;
      for (let k = 0; k < 1000; k++) { const d = Array.from({ length: n }, () => sd * normal(r)); if (d[0] > 0) a++; if (decide(d).keep) b++; }
      $("#mcout").innerHTML = `false keeps: naive <b class="r">${(a / 10).toFixed(1)}%</b> &middot; autolab <b class="k">${(b / 10).toFixed(1)}%</b>`;
    });
    run();
  }

  const LABS = { aki, milp, absa, gate };
  document.querySelectorAll("[data-lab]").forEach((c) => c.addEventListener("click", () => {
    timers.forEach(clearTimeout); timers = [];
    LABS[c.dataset.lab](); dlg.showModal();
  }));
  dlg.querySelector(".x").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
})();
