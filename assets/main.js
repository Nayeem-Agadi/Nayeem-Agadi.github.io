(() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  /* 1. Neural network behind the name: signals flow layer to layer; the cursor excites nearby neurons. */
  const cv = document.getElementById("net");
  if (cv) {
    const ctx = cv.getContext("2d");
    const layers = [4, 6, 6, 3];
    let nodes = [], edges = [], pulses = [], W = 0, H = 0, mouse = { x: -999, y: -999 }, visible = true;
    const build = () => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
      W = r.width; H = r.height; cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      nodes = []; edges = [];
      const x0 = W * (W > 640 ? 0.66 : 0.5), x1 = W - 16;
      layers.forEach((n, li) => {
        for (let i = 0; i < n; i++) nodes.push({ l: li, x: x0 + (x1 - x0) * li / (layers.length - 1), y: H * (i + 1) / (n + 1), a: 0 });
      });
      nodes.forEach((a, i) => nodes.forEach((b, j) => { if (b.l === a.l + 1) edges.push([i, j]); }));
    };
    const spawn = () => {
      const e = edges[(Math.random() * edges.length) | 0];
      if (nodes[e[0]].l === 0) pulses.push({ e, t: 0, v: 0.006 + Math.random() * 0.01 });
    };
    const draw = () => {
      ctx.clearRect(0, 0, W, H);
      const acc = css("--accent"), line = css("--line");
      ctx.lineWidth = 1; ctx.strokeStyle = line;
      edges.forEach(([i, j]) => { ctx.beginPath(); ctx.moveTo(nodes[i].x, nodes[i].y); ctx.lineTo(nodes[j].x, nodes[j].y); ctx.stroke(); });
      if (!reduce && Math.random() < 0.18) spawn();
      pulses = pulses.filter((p) => {
        p.t += p.v;
        const a = nodes[p.e[0]], b = nodes[p.e[1]];
        if (p.t >= 1) {
          b.a = 1;
          if (b.l < layers.length - 1) { const nx = edges.filter((e) => e[0] === p.e[1]); if (Math.random() < 0.6) pulses.push({ e: nx[(Math.random() * nx.length) | 0], t: 0, v: p.v }); }
          return false;
        }
        ctx.fillStyle = acc; ctx.beginPath(); ctx.arc(a.x + (b.x - a.x) * p.t, a.y + (b.y - a.y) * p.t, 2.2, 0, 7); ctx.fill();
        return true;
      });
      nodes.forEach((n) => {
        const d = Math.hypot(n.x - mouse.x, n.y - mouse.y);
        if (d < 70) n.a = Math.max(n.a, 1 - d / 70);
        ctx.globalAlpha = 0.25 + 0.75 * n.a; ctx.fillStyle = acc;
        ctx.beginPath(); ctx.arc(n.x, n.y, 4 + 3 * n.a, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
        n.a *= 0.94;
      });
      if (visible && !reduce) requestAnimationFrame(draw);
    };
    addEventListener("resize", build);
    cv.parentElement.addEventListener("mousemove", (e) => { const r = cv.getBoundingClientRect(); mouse = { x: e.clientX - r.left, y: e.clientY - r.top }; });
    cv.parentElement.addEventListener("mouseleave", () => (mouse = { x: -999, y: -999 }));
    new IntersectionObserver(([en]) => { const was = visible; visible = en.isIntersecting; if (visible && !was && !reduce) requestAnimationFrame(draw); }).observe(cv);
    build(); draw();
  }

  /* 2. Agent loop: a token travels propose -> run -> score -> keep/revert. */
  const svg = document.querySelector(".loop svg");
  if (svg) {
    const steps = [...svg.querySelectorAll(".step")], token = svg.querySelector("#token"), note = document.getElementById("loopnote");
    const paths = [...svg.querySelectorAll(".edge")];
    const notes = [
      "An LLM agent proposes one change to the model.",
      "The change is trained and run on every seed.",
      "A locked evaluator scores it against the current best.",
      "Kept only if the gain beats the noise; otherwise reverted.",
    ];
    let i = 0;
    const go = () => {
      steps.forEach((s, k) => s.classList.toggle("on", k === i));
      note.textContent = notes[i];
      const p = paths[i], L = p.getTotalLength(), t0 = performance.now(), dur = reduce ? 0 : 1300;
      const tick = (now) => {
        const f = dur ? Math.min(1, (now - t0) / dur) : 1, pt = p.getPointAtLength(L * f);
        token.setAttribute("cx", pt.x); token.setAttribute("cy", pt.y);
        if (f < 1) requestAnimationFrame(tick); else setTimeout(() => { i = (i + 1) % 4; go(); }, reduce ? 2500 : 900);
      };
      requestAnimationFrame(tick);
    };
    go();
  }

  /* 3. Recalibration playground: real numbers from Table 3 of the paper. */
  const s = document.getElementById("nslider");
  if (s) {
    const N = [200, 500, 1000, 2000];
    const D = [[8.5, 25.0, 39.0, 54.0], [38.5, 69.0, 86.5, 93.5], [12.5, 30.5, 51.5, 65.0], [36.5, 71.0, 90.0, 99.0]];
    const upd = () => {
      const k = +s.value;
      document.getElementById("nval").textContent = N[k].toLocaleString() + " patients";
      D.forEach((row, r) => {
        document.getElementById("b" + r).style.width = row[k] + "%";
        document.getElementById("v" + r).textContent = row[k].toFixed(1).replace(".0", "") + "%";
      });
    };
    s.addEventListener("input", upd); upd();
  }

  /* 4. Sections fade in as they scroll into view. */
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.12 });
  document.querySelectorAll(".reveal").forEach((el) => (reduce ? el.classList.add("in") : io.observe(el)));
})();
