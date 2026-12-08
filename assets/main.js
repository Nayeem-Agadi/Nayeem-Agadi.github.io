(() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  /* 1. A real 4-6-6-3 network training live: forward pass, softmax, backprop, SGD update. */
  const cv = document.getElementById("net");
  if (cv) {
    const ctx = cv.getContext("2d"), L = [4, 6, 6, 3], NL = L.length;
    const rnd = (() => { let s = 20261207; return () => ((s = (s * 16807) % 2147483647) / 2147483647); })();
    const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(6.283 * rnd());
    /* Task: classify points in a 2D plane into 3 regions (inner disc, upper, lower). Inputs are x, y, x^2, y^2. */
    const label = (u, v) => (u * u + v * v < 0.3 ? 0 : v > 0.5 * u ? 1 : 2);
    const feat = (u, v) => [u, v, 2 * u * u - 1, 2 * v * v - 1];
    const sample = () => { const u = rnd() * 2 - 1, v = rnd() * 2 - 1; return { x: feat(u, v), y: label(u, v), u, v }; };
    /* theme-aware palettes: deeper hues on light, brighter on dark */
    const LIGHT = [[11, 111, 164], [209, 123, 15], [46, 158, 91]], DARK = [[96, 186, 240], [255, 170, 70], [90, 214, 140]];
    const isDark = () => { const m = (css("--bg").match(/\w\w/g) || ["ff"]).slice(0, 3).map((h) => parseInt(h, 16)); return (m[0] + m[1] + m[2]) / 3 < 128; };
    let CLS = LIGHT, DK = false;
    const setPal = () => { DK = isDark(); CLS = DK ? DARK : LIGHT; };
    setPal();
    const rgba = (k, a) => `rgba(${CLS[k][0]},${CLS[k][1]},${CLS[k][2]},${a})`;
    const GX = 34, GY = 24, map = document.createElement("canvas"); map.width = GX; map.height = GY;
    const mctx = map.getContext("2d"), seen = [];
    const paintMap = () => {
      const img = mctx.createImageData(GX, GY);
      for (let gy = 0; gy < GY; gy++) for (let gx = 0; gx < GX; gx++) {
        const u = (gx + 0.5) / GX * 2 - 1, v = 1 - (gy + 0.5) / GY * 2, p = forward(feat(u, v))[NL - 1];
        const k = p.indexOf(Math.max(...p)), o = 4 * (gy * GX + gx);
        img.data[o] = CLS[k][0]; img.data[o + 1] = CLS[k][1]; img.data[o + 2] = CLS[k][2]; img.data[o + 3] = Math.round(255 * ((DK ? 0.14 : 0.1) + (DK ? 0.42 : 0.32) * (p[k] - 1 / 3) * 1.5));
      }
      mctx.putImageData(img, 0, 0);
    };
    let Wt, Bs, epoch, hist, acc;
    const init = () => {
      Wt = []; Bs = [];
      for (let l = 0; l < NL - 1; l++) { Wt.push(Array.from({ length: L[l + 1] }, () => Array.from({ length: L[l] }, () => gauss() * Math.sqrt(1 / L[l])))); Bs.push(Array(L[l + 1]).fill(0)); }
      epoch = 0; hist = []; acc = 0;
      if (typeof paintMap === "function" && Wt.length) try { paintMap(); } catch (e) {}
    };
    const forward = (x) => {
      const A = [x];
      for (let l = 0; l < NL - 1; l++) {
        const z = Wt[l].map((r, j) => r.reduce((s, w, i) => s + w * A[l][i], Bs[l][j]));
        if (l < NL - 2) A.push(z.map(Math.tanh));
        else { const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), S = e.reduce((a, b) => a + b); A.push(e.map((v) => v / S)); }
      }
      return A;
    };
    const backward = (A, y) => {
      const G = []; let d = A[NL - 1].map((p, k) => p - (k === y ? 1 : 0));
      for (let l = NL - 2; l >= 0; l--) {
        G[l] = Wt[l].map((r, j) => r.map((_, i) => d[j] * A[l][i]));
        if (l > 0) d = A[l].map((a, i) => Wt[l].reduce((s, r, j) => s + r[i] * d[j], 0) * (1 - a * a));
      }
      return G;
    };
    const step = (lr) => {
      let loss = 0, ok = 0;
      for (let k = 0; k < 64; k++) {
        const { x, y } = sample(), A = forward(x); loss -= Math.log(A[NL - 1][y] + 1e-9); if (A[NL - 1].indexOf(Math.max(...A[NL - 1])) === y) ok++;
        let d = A[NL - 1].map((p, c) => p - (c === y ? 1 : 0));
        for (let l = NL - 2; l >= 0; l--) {
          const prev = A[l], nd = l > 0 ? prev.map((a, i) => Wt[l].reduce((s, r, j) => s + r[i] * d[j], 0) * (1 - a * a)) : null;
          Wt[l].forEach((r, j) => { r.forEach((_, i) => (r[i] -= lr * d[j] * prev[i])); Bs[l][j] -= lr * d[j]; });
          d = nd;
        }
      }
      return { loss: loss / 64, acc: ok / 64 };
    };
    init(); paintMap();
    let W = 0, R = { x: 0, y: 0, w: 1, h: 1 }, H = 0, P = [], mouse = { x: -999, y: -999 }, visible = true, paused = false, cur = null, grads = null, tStart = performance.now(), lossEMA = null;
    const D = reduce ? 3200 : 2400;
    const layout = () => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
      W = r.width; H = r.height; cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const wide = W > 640, x0 = wide ? W * 0.64 : 64, x1 = W - (wide ? 70 : 78), top = 40, bot = H - (wide ? 62 : 52);
      P = L.map((n, l) => Array.from({ length: n }, (_, i) => ({ x: x0 + (x1 - x0) * l / (NL - 1), y: top + (bot - top) * (i + 1) / (n + 1) })));
      R = { x: x0 - 34, y: top - 6, w: x1 - x0 + 68, h: bot - top + 12 };
    };
    const newCycle = () => {
      const s = sample(); cur = { ...s, A: forward(s.x) };
      seen.push(s); if (seen.length > 60) seen.shift();
      grads = backward(cur.A, cur.y);
      tStart = performance.now();
    };
    const finishCycle = () => {
      const r = step(0.15); epoch++;
      lossEMA = lossEMA == null ? r.loss : 0.8 * lossEMA + 0.2 * r.loss; acc = acc ? 0.8 * acc + 0.2 * r.acc : r.acc;
      hist.push(lossEMA); if (hist.length > 70) hist.shift();
      if (epoch > 120) { init(); seen.length = 0; }
      paintMap(); newCycle();
    };
    newCycle();
    const col = (v, a) => (v >= 0 ? rgba(0, a) : rgba(1, a));
    const toR = (u, v) => ({ x: R.x + (u + 1) / 2 * R.w, y: R.y + (1 - v) / 2 * R.h });
    const mono = "10px ui-monospace,Menlo,monospace";
    const draw = (now) => {
      ctx.clearRect(0, 0, W, H); setPal();
      let t = (now - tStart) / D; if (t >= 1) { finishCycle(); t = 0; }
      const fwd = Math.min(1, t / 0.5) * (NL - 1), bwd = t > 0.68 ? Math.min(1, (t - 0.68) / 0.3) * (NL - 1) : -1;
      const A = cur.A, muted = css("--muted"), fg = css("--fg");
      /* the network's own decision map, learned live, drawn behind it */
      ctx.save(); ctx.imageSmoothingEnabled = true; ctx.globalAlpha = 0.9;
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(R.x, R.y, R.w, R.h, 12) : ctx.rect(R.x, R.y, R.w, R.h); ctx.clip();
      ctx.drawImage(map, R.x, R.y, R.w, R.h);
      ctx.globalAlpha = 1;
      seen.forEach((q, i) => { const c = toR(q.u, q.v); ctx.fillStyle = rgba(q.y, 0.25 + 0.5 * i / seen.length); ctx.beginPath(); ctx.arc(c.x, c.y, 2.2, 0, 7); ctx.fill(); });
      const cp = toR(cur.u, cur.v), pulse = 6 + 4 * Math.sin(t * Math.PI);
      ctx.strokeStyle = rgba(cur.y, 0.9); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(cp.x, cp.y, pulse, 0, 7); ctx.stroke();
      ctx.fillStyle = rgba(cur.y, 1); ctx.beginPath(); ctx.arc(cp.x, cp.y, 3, 0, 7); ctx.fill();
      ctx.restore();
      ctx.strokeStyle = css("--line"); ctx.lineWidth = 1; ctx.beginPath(); ctx.roundRect ? ctx.roundRect(R.x, R.y, R.w, R.h, 12) : ctx.rect(R.x, R.y, R.w, R.h); ctx.stroke();
      /* the current point feeds the input layer */
      if (t < 0.15) { const a = Math.min(1, t / 0.15); P[0].forEach((n) => { ctx.strokeStyle = rgba(cur.y, 0.5 * (1 - a)); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(cp.x, cp.y); ctx.lineTo(cp.x + (n.x - cp.x) * a, cp.y + (n.y - cp.y) * a); ctx.stroke(); }); }
      let mx = 0; Wt.forEach((m) => m.forEach((r) => r.forEach((w) => (mx = Math.max(mx, Math.abs(w))))));
      for (let l = 0; l < NL - 1; l++) {
        Wt[l].forEach((r, j) => r.forEach((w, i) => {
          const a = P[l][i], b = P[l + 1][j], sig = Math.abs(w * A[l][i]);
          ctx.lineWidth = 0.4 + 1.6 * Math.abs(w) / mx; ctx.strokeStyle = col(w, (DK ? 0.2 : 0.12) + (DK ? 0.4 : 0.25) * Math.abs(w) / mx);
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
          const p = Math.max(0, Math.min(1, fwd - l));
          if (p > 0 && p < 1 && sig > 0.08) { ctx.shadowColor = col(w * A[l][i], 0.9); ctx.shadowBlur = 8; ctx.fillStyle = col(w * A[l][i], 0.95); ctx.beginPath(); ctx.arc(a.x + (b.x - a.x) * p, a.y + (b.y - a.y) * p, 1.5 + 2.5 * Math.min(1, sig), 0, 7); ctx.fill(); ctx.shadowBlur = 0; }
          const q = bwd < 0 ? -1 : (NL - 1) - bwd - l;
          if (q > -1 && q < 0.999) {
            const pp = 1 - Math.max(0, Math.min(1, q + 1)), g = Math.abs(grads[l] ? grads[l][j][i] : 0);
            if (g > 0.01 && pp > 0) { ctx.strokeStyle = `rgba(194,65,12,${Math.min(0.85, 0.25 + 2 * g)})`; ctx.lineWidth = 1 + 3 * Math.min(1, g * 3); ctx.beginPath(); ctx.moveTo(b.x, b.y); ctx.lineTo(b.x + (a.x - b.x) * pp, b.y + (a.y - b.y) * pp); ctx.stroke(); }
          }
        }));
      }
      P.forEach((layer, l) => layer.forEach((n, i) => {
        const on = fwd >= l - 0.02, v = A[l][i], d = Math.hypot(n.x - mouse.x, n.y - mouse.y), hov = d < 40 ? 1 - d / 40 : 0;
        const r = 5 + (on ? 3 * Math.min(1, Math.abs(v)) : 0) + 3 * hov;
        ctx.fillStyle = css("--bg"); ctx.strokeStyle = on ? (l === NL - 1 ? rgba(i, 0.95) : col(v, 0.95)) : muted; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 7); ctx.fill(); ctx.stroke();
        if (on) { ctx.fillStyle = l === NL - 1 ? rgba(i, Math.min(1, 0.15 + v)) : col(v, Math.min(1, 0.15 + Math.abs(v))); ctx.beginPath(); ctx.arc(n.x, n.y, r - 2, 0, 7); ctx.fill(); }
        if (l === 0 && on) { ctx.font = mono; ctx.fillStyle = muted; ctx.textAlign = "right"; ctx.fillText(["x", "y", "x²", "y²"][i] + " " + v.toFixed(2), n.x - 12, n.y + 3); }
      }));
      if (fwd >= NL - 1.02) {
        const pr = A[NL - 1], pk = pr.indexOf(Math.max(...pr)), grow = Math.min(1, (t - 0.5) / 0.12);
        P[NL - 1].forEach((n, k) => {
          ctx.fillStyle = k === cur.y ? rgba(k, 0.9) : css("--line"); ctx.fillRect(n.x + 12, n.y - 4, 44 * pr[k] * grow, 8);
          ctx.font = mono; ctx.fillStyle = k === pk ? fg : muted; ctx.textAlign = "left"; ctx.fillText((pr[k] * 100).toFixed(0) + "%" + (k === cur.y ? " ✓" : ""), n.x + 14 + 44 * pr[k] * grow, n.y + 3);
        });
      }
      {
        ctx.font = mono; ctx.textAlign = "left"; ctx.fillStyle = muted;
        const x0 = P[0][0].x - 40, phase = t < 0.5 ? "forward pass  →" : t < 0.68 ? "softmax  ·  cross-entropy" : "←  backprop  ·  SGD step";
        ctx.fillText("live · 4-6-6-3 MLP learning to split the plane", x0, 14);
        ctx.fillStyle = t < 0.68 ? css("--accent") : "#c2410c"; ctx.fillText(phase, x0, 27);
        ctx.fillStyle = muted; ctx.fillText(`step ${String(epoch).padStart(3, "0")}  loss ${(lossEMA ?? 1.1).toFixed(3)}  acc ${(acc * 100).toFixed(0)}%`, x0, H - 10);
        if (hist.length > 1 && W > 500) {
          const sx = W - 130, sy = H - 34, sw = 112, sh = 22, hm = Math.max(...hist, 0.01);
          ctx.strokeStyle = css("--accent"); ctx.lineWidth = 1.2; ctx.beginPath();
          hist.forEach((v, i) => { const X = sx + sw * i / 69, Y = sy + sh - sh * v / hm; i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }); ctx.stroke();
          ctx.fillStyle = muted; ctx.fillText("loss", sx - 26, sy + 8);
        }
      }
      if (visible && !paused) requestAnimationFrame(draw);
    };
    addEventListener("resize", layout);
    cv.parentElement.addEventListener("mousemove", (e) => { const r = cv.getBoundingClientRect(); mouse = { x: e.clientX - r.left, y: e.clientY - r.top }; });
    cv.parentElement.addEventListener("mouseleave", () => (mouse = { x: -999, y: -999 }));
    new IntersectionObserver(([en]) => { const was = visible; visible = en.isIntersecting; if (visible && !was && !paused) requestAnimationFrame(draw); }).observe(cv);
    const btn = document.getElementById("netpause");
    if (btn) btn.addEventListener("click", () => { paused = !paused; btn.textContent = paused ? "▶ play" : "❚❚ pause"; btn.setAttribute("aria-pressed", paused); if (!paused) { tStart = performance.now(); requestAnimationFrame(draw); } });
    layout(); requestAnimationFrame(draw);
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
