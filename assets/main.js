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
    const mctx = map.getContext("2d"), seen = [], prevMap = document.createElement("canvas"); prevMap.width = GX; prevMap.height = GY;
    const pctx = prevMap.getContext("2d");
    const paintMap = () => {
      pctx.clearRect(0, 0, GX, GY); pctx.drawImage(map, 0, 0);
      const img = mctx.createImageData(GX, GY);
      for (let gy = 0; gy < GY; gy++) for (let gx = 0; gx < GX; gx++) {
        const u = (gx + 0.5) / GX * 2 - 1, v = 1 - (gy + 0.5) / GY * 2, p = forward(feat(u, v))[NL - 1];
        const k = p.indexOf(Math.max(...p)), o = 4 * (gy * GX + gx);
        img.data[o] = CLS[k][0]; img.data[o + 1] = CLS[k][1]; img.data[o + 2] = CLS[k][2]; img.data[o + 3] = Math.round(255 * ((DK ? 0.14 : 0.1) + (DK ? 0.42 : 0.32) * (p[k] - 1 / 3) * 1.5));
      }
      mctx.putImageData(img, 0, 0);
    };
    let Wt, Bs, epoch, hist, raw, acc;
    const init = () => {
      Wt = []; Bs = [];
      for (let l = 0; l < NL - 1; l++) { Wt.push(Array.from({ length: L[l + 1] }, () => Array.from({ length: L[l] }, () => gauss() * Math.sqrt(1 / L[l])))); Bs.push(Array(L[l + 1]).fill(0)); }
      epoch = 0; hist = []; raw = []; acc = 0;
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
    let batch = [], dW = null;
    const step = (lr) => {
      let loss = 0, ok = 0; batch = [];
      const W0 = Wt.map((m) => m.map((r) => r.slice()));
      for (let k = 0; k < 64; k++) {
        const smp = sample(), { x, y } = smp, A = forward(x); batch.push(smp); loss -= Math.log(A[NL - 1][y] + 1e-9); if (A[NL - 1].indexOf(Math.max(...A[NL - 1])) === y) ok++;
        let d = A[NL - 1].map((p, c) => p - (c === y ? 1 : 0));
        for (let l = NL - 2; l >= 0; l--) {
          const prev = A[l], nd = l > 0 ? prev.map((a, i) => Wt[l].reduce((s, r, j) => s + r[i] * d[j], 0) * (1 - a * a)) : null;
          Wt[l].forEach((r, j) => { r.forEach((_, i) => (r[i] -= lr * d[j] * prev[i])); Bs[l][j] -= lr * d[j]; });
          d = nd;
        }
      }
      let m = 1e-9; dW = Wt.map((M, l) => M.map((r, j) => r.map((w, i) => { const d = Math.abs(w - W0[l][j][i]); m = Math.max(m, d); return d; })));
      dW = dW.map((M) => M.map((r) => r.map((d) => d / m)));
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
      hist.push(lossEMA); if (hist.length > 70) hist.shift(); raw.push(r.loss); if (raw.length > 70) raw.shift();
      if (epoch > 120) { init(); seen.length = 0; }
      paintMap(); newCycle();
    };
    newCycle();
    const col = (v, a) => (v >= 0 ? rgba(0, a) : rgba(1, a));
    const toR = (u, v) => ({ x: R.x + (u + 1) / 2 * R.w, y: R.y + (1 - v) / 2 * R.h });
    const mono = "10px ui-monospace,Menlo,monospace";
    const ease = (x) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
    const RED = () => (DK ? [255, 112, 72] : [194, 65, 12]);
    const red = (a) => { const c = RED(); return `rgba(${c[0]},${c[1]},${c[2]},${a})`; };
    const rr = (x, y, w, h, k) => { ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, w, h, k) : ctx.rect(x, y, w, h); };
    /* a glowing packet with a fading tail, travelling a -> b at progress p */
    const comet = (a, b, p, rgb, size, tail) => {
      const hx = a.x + (b.x - a.x) * p, hy = a.y + (b.y - a.y) * p, q = Math.max(0, p - tail), tx = a.x + (b.x - a.x) * q, ty = a.y + (b.y - a.y) * q;
      const g = ctx.createLinearGradient(tx, ty, hx, hy); g.addColorStop(0, rgb(0)); g.addColorStop(1, rgb(0.85));
      ctx.strokeStyle = g; ctx.lineWidth = size * 1.1; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(hx, hy); ctx.stroke();
      ctx.shadowColor = rgb(1); ctx.shadowBlur = 10; ctx.fillStyle = rgb(1); ctx.beginPath(); ctx.arc(hx, hy, size, 0, 7); ctx.fill(); ctx.shadowBlur = 0;
    };
    const draw = (now) => {
      ctx.clearRect(0, 0, W, H); setPal();
      let t = (now - tStart) / D; if (t >= 1) { finishCycle(); t = 0; }
      const fwd = (NL - 1) * ease((t - 0.06) / 0.44), bwd = t > 0.68 ? (NL - 1) * ease((t - 0.68) / 0.28) : -1;
      const A = cur.A, muted = css("--muted"), fg = css("--fg"), bg = css("--bg"), T = now / 1000;
      const fresh = Math.max(0, 1 - t / 0.22);            /* just after an SGD step */
      /* nodes breathe a little so the net never looks frozen */
      const Q = P.map((layer, l) => layer.map((n, i) => ({ x: n.x, y: n.y + (reduce ? 0 : 1.6 * Math.sin(T * 1.3 + l * 1.7 + i * 0.9)) })));
      /* 1. decision map, cross-fading from the previous step */
      ctx.save(); rr(R.x, R.y, R.w, R.h, 12); ctx.clip(); ctx.imageSmoothingEnabled = true;
      const fade = ease(Math.min(1, t / 0.3));
      ctx.globalAlpha = 0.9 * (1 - fade); ctx.drawImage(prevMap, R.x, R.y, R.w, R.h);
      ctx.globalAlpha = 0.9 * fade; ctx.drawImage(map, R.x, R.y, R.w, R.h); ctx.globalAlpha = 1;
      /* the mini-batch that was just used for the update sparkles and fades */
      if (fresh > 0) batch.forEach((q, i) => { const c = toR(q.u, q.v); ctx.fillStyle = rgba(q.y, 0.7 * fresh); ctx.beginPath(); ctx.arc(c.x, c.y, 1.2 + 2.2 * fresh * ((i % 3) / 2 + 0.5), 0, 7); ctx.fill(); });
      seen.forEach((q, i) => { const c = toR(q.u, q.v); ctx.fillStyle = rgba(q.y, 0.2 + 0.55 * i / seen.length); ctx.beginPath(); ctx.arc(c.x, c.y, 2.2, 0, 7); ctx.fill(); });
      const cp = toR(cur.u, cur.v);
      for (let k = 0; k < 3; k++) { const ph = (t * 1.5 + k / 3) % 1; ctx.strokeStyle = rgba(cur.y, 0.7 * (1 - ph)); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.arc(cp.x, cp.y, 4 + 16 * ph, 0, 7); ctx.stroke(); }
      ctx.shadowColor = rgba(cur.y, 1); ctx.shadowBlur = 10; ctx.fillStyle = rgba(cur.y, 1); ctx.beginPath(); ctx.arc(cp.x, cp.y, 3.5, 0, 7); ctx.fill(); ctx.shadowBlur = 0;
      ctx.restore();
      ctx.strokeStyle = css("--line"); ctx.lineWidth = 1; rr(R.x, R.y, R.w, R.h, 12); ctx.stroke();
      /* 2. the point is read into the input layer */
      if (t < 0.16) { const p = ease(t / 0.16); Q[0].forEach((n) => comet(cp, n, p, (a) => rgba(cur.y, a), 2, 0.35)); }
      /* 3. edges: width = |w|, colour = sign; freshly updated weights flash */
      let mx = 0; Wt.forEach((m) => m.forEach((r) => r.forEach((w) => (mx = Math.max(mx, Math.abs(w))))));
      for (let l = 0; l < NL - 1; l++) Wt[l].forEach((r, j) => r.forEach((w, i) => {
        const a = Q[l][i], b = Q[l + 1][j], u = Math.abs(w) / mx, fl = dW && fresh > 0 ? dW[l][j][i] * fresh : 0;
        ctx.lineWidth = 0.4 + 1.8 * u + 1.5 * fl; ctx.strokeStyle = col(w, (DK ? 0.18 : 0.1) + (DK ? 0.42 : 0.28) * u + 0.5 * fl);
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }));
      /* 4. forward signal: comets sized by |w * activation| */
      for (let l = 0; l < NL - 1; l++) {
        const p = fwd - l; if (p <= 0 || p >= 1.15) continue;
        Wt[l].forEach((r, j) => r.forEach((w, i) => {
          const sig = Math.abs(w * A[l][i]); if (sig < 0.06) return;
          comet(Q[l][i], Q[l + 1][j], Math.min(1, p), (a) => col(w * A[l][i], a), 1.2 + 2.4 * Math.min(1, sig), 0.3);
        }));
      }
      /* 5. backprop: red comets flowing right-to-left, sized by |gradient| */
      if (bwd >= 0) for (let l = NL - 2; l >= 0; l--) {
        const p = bwd - (NL - 2 - l); if (p <= 0 || p >= 1.15) continue;
        Wt[l].forEach((r, j) => r.forEach((_, i) => {
          const g = Math.abs(grads[l] ? grads[l][j][i] : 0); if (g < 0.015) return;
          comet(Q[l + 1][j], Q[l][i], Math.min(1, p), (a) => red(a * Math.min(1, 0.35 + 2 * g)), 1 + 2.6 * Math.min(1, g * 3), 0.35);
        }));
      }
      /* 6. nodes: halo when the wave arrives, fill = activation */
      Q.forEach((layer, l) => layer.forEach((n, i) => {
        const on = fwd >= l - 0.02, v = A[l][i], d = Math.hypot(n.x - mouse.x, n.y - mouse.y), hov = d < 40 ? 1 - d / 40 : 0;
        const hit = Math.max(0, 1 - Math.abs(fwd - l) * 2.2) * (on ? 1 : 0), bh = bwd >= 0 ? Math.max(0, 1 - Math.abs(bwd - (NL - 1 - l)) * 2.2) : 0;
        const r = 5 + (on ? 3 * Math.min(1, Math.abs(v)) : 0) + 3 * hov + 2 * hit;
        const c = l === NL - 1 ? (a) => rgba(i, a) : (a) => col(v, a);
        if (hit > 0.05 || bh > 0.05) { const halo = ctx.createRadialGradient(n.x, n.y, r, n.x, n.y, r + 14); const hc = bh > hit ? red : c; halo.addColorStop(0, hc(0.45 * Math.max(hit, bh))); halo.addColorStop(1, hc(0)); ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(n.x, n.y, r + 14, 0, 7); ctx.fill(); }
        ctx.fillStyle = bg; ctx.strokeStyle = on ? c(0.95) : muted; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 7); ctx.fill(); ctx.stroke();
        if (on) { ctx.fillStyle = c(Math.min(1, 0.15 + (l === NL - 1 ? v : Math.abs(v)))); ctx.beginPath(); ctx.arc(n.x, n.y, r - 2, 0, 7); ctx.fill(); }
        if (l === 0 && on) { ctx.font = mono; ctx.fillStyle = muted; ctx.textAlign = "right"; ctx.fillText(["x", "y", "x²", "y²"][i] + " " + v.toFixed(2), n.x - 12, n.y + 3); }
      }));
      /* 7. softmax bars */
      if (fwd >= NL - 1.02) {
        const pr = A[NL - 1], pk = pr.indexOf(Math.max(...pr)), grow = ease((t - 0.5) / 0.14);
        Q[NL - 1].forEach((n, k) => {
          ctx.fillStyle = k === cur.y ? rgba(k, 0.9) : css("--line"); rr(n.x + 12, n.y - 4, Math.max(1, 44 * pr[k] * grow), 8, 3); ctx.fill();
          ctx.font = mono; ctx.fillStyle = k === pk ? fg : muted; ctx.textAlign = "left"; ctx.fillText((pr[k] * 100).toFixed(0) + "%" + (k === cur.y ? " ✓" : ""), n.x + 14 + 44 * pr[k] * grow, n.y + 3);
        });
      }
      /* 8. HUD + loss curve */
      ctx.font = mono; ctx.textAlign = "left"; ctx.fillStyle = muted;
      const x0 = P[0][0].x - 40, phase = t < 0.5 ? "forward pass  →" : t < 0.68 ? "softmax  ·  cross-entropy" : "←  backprop  ·  SGD step";
      ctx.fillText("live · 4-6-6-3 MLP learning to split the plane", x0, 14);
      ctx.fillStyle = t < 0.68 ? css("--accent") : red(1); ctx.fillText(phase, x0, 27);
      ctx.fillStyle = muted;
      const hud = `step ${String(epoch).padStart(3, "0")}  loss ${(lossEMA ?? 1.1).toFixed(3)}  acc ${(acc * 100).toFixed(0)}%`;
      ctx.fillText(hud, x0, H - 10);
      const sx = x0 + ctx.measureText(hud).width + 14, sw = Math.min(160, W - 10 - sx), sh = 22, sy = H - 30;
      if (sw > 30 && raw.length > 1) {
        /* raw mini-batch loss (noisy, like a real training curve) with its moving average */
        const all = raw.concat(hist), lo = Math.min(...all), hi = Math.max(...all), span = Math.max(hi - lo, 0.05);
        const X = (i) => sx + sw * i / Math.max(raw.length - 1, 12), Y = (v) => sy + 2 + (sh - 4) * (1 - (v - lo) / span);
        const g = ctx.createLinearGradient(0, sy, 0, sy + sh); g.addColorStop(0, col(1, 0.22)); g.addColorStop(1, col(1, 0));
        ctx.beginPath(); raw.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.lineTo(X(raw.length - 1), sy + sh); ctx.lineTo(X(0), sy + sh); ctx.closePath(); ctx.fillStyle = g; ctx.fill();
        ctx.strokeStyle = css("--accent"); ctx.lineWidth = 1.1; ctx.lineJoin = "round"; ctx.beginPath(); raw.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.stroke();
        ctx.strokeStyle = red(0.75); ctx.lineWidth = 1; ctx.setLineDash([3, 2]); ctx.beginPath(); hist.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.stroke(); ctx.setLineDash([]);
        const lx = X(raw.length - 1), ly = Y(raw[raw.length - 1]); ctx.fillStyle = css("--accent"); ctx.beginPath(); ctx.arc(lx, ly, 2 + fresh * 1.5, 0, 7); ctx.fill();
        ctx.strokeStyle = css("--line"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(sx, sy + sh + 0.5); ctx.lineTo(sx + sw, sy + sh + 0.5); ctx.stroke();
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
