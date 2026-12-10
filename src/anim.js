// Scale canvas to screen width while keeping mobile memory under browser caps.
(() => {
  const st = document.getElementById('stage'), dpr = window.devicePixelRatio || 1;
  const need = (st ? st.getBoundingClientRect().width : 860) * dpr / 1200;
  const cap = (navigator.deviceMemory || 4) >= 8 ? 3 : 2;
  window.POSTER_SCALE = Math.min(cap, Math.max(2, Math.ceil(need)));
  const fail = () => {
    if (!st || st.classList.contains('ready')) return;
    const fb = st.dataset.fallback;
    if (fb) st.innerHTML = '<img src="' + fb + '" alt="The life of a token poster" style="width:100%;height:100%;display:block">';
    else { const l = document.getElementById('loading'); if (l) l.textContent = 'The animation could not start in this browser.'; }
  };
  window.addEventListener('error', fail);
  setTimeout(fail, 20000);
})();

// Reveal the off-screen poster in reading order while a marker rides the residual stream.
window.ANIM = function (P) {
  const { out, ink, txt, hog, W, H, S, geo } = P;
  const full = document.createElement('canvas'); full.width = W * S; full.height = H * S;
  const f = full.getContext('2d');
  f.drawImage(out.canvas, 0, 0);
  f.globalCompositeOperation = 'multiply'; f.drawImage(ink, 0, 0);
  f.globalCompositeOperation = 'source-over'; f.drawImage(txt, 0, 0);
  const paper = document.createElement('canvas'); paper.width = W * S; paper.height = H * S; paper.getContext('2d').drawImage(out.canvas, 0, 0);
  ink.width = ink.height = 0; txt.width = txt.height = 0;

  const stage = document.getElementById('stage');
  const hogC = document.getElementById('hog'), mk = document.getElementById('marker');
  for (const c of [hogC, mk]) { c.width = W * S; c.height = H * S; }
  const hx = hogC.getContext('2d'), mx = mk.getContext('2d');
  const replayBtn = document.getElementById('replay');
  const skipBtn = document.getElementById('skip');

  const copy = (x0, y0, x1, y1, alpha = 1) => {
    if (x1 <= x0 || y1 <= y0) return;
    out.save(); out.setTransform(1, 0, 0, 1, 0, 0); out.globalAlpha = alpha;
    out.drawImage(full, x0 * S, y0 * S, (x1 - x0) * S, (y1 - y0) * S, x0 * S, y0 * S, (x1 - x0) * S, (y1 - y0) * S);
    out.restore();
  };
  const ease = t => t < 0 ? 0 : t > 1 ? 1 : t * t * (3 - 2 * t);
  const HOG = { x0: 280, y0: 1505, x1: 445, y1: 1665, cx: 360, cy: 1580 };

  const T_HEAD = 0.9, T_TOK = 1.8, T_EMB = 1.4, T_TOP = 0.6, T_BLOCK = 0.75, T_DELTA = 2.6, T_LOW = 1.1, T_HOG = 0.9, T_FOOT = 0.6;
  const t0 = T_HEAD, t1 = t0 + T_TOK, t2 = t1 + T_EMB, t3 = t2 + T_TOP, t4 = t3 + 12 * T_BLOCK, t5 = t4 + T_DELTA, t6 = t5 + T_LOW, t7 = t6 + T_HOG, t8 = t7 + T_FOOT;
  const yTop = geo.Y0 - 50;
  function sweepY(t) {
    if (t < t2) return yTop;
    if (t < t3) return yTop + (geo.Y0 - yTop) * ease((t - t2) / T_TOP);
    if (t < t4) { const k = (t - t3) / T_BLOCK, b = Math.floor(k), u = k - b; return geo.Y0 + (b + ease(Math.min(1, u * 1.25))) * geo.LH; }
    if (t < t5) return geo.Y_END + (1500 - geo.Y_END) * ease((t - t4) / T_DELTA);
    if (t < t6) return 1500 + (1712 - 1500) * ease((t - t5) / T_LOW);
    return 1712;
  }

  let start = null, lastY = yTop, lastTok = 40, lastEmb = 680, raf = 0, headDone = false, done = false;
  function reset() {
    cancelAnimationFrame(raf);
    out.save(); out.setTransform(1, 0, 0, 1, 0, 0); out.globalAlpha = 1; out.drawImage(paper, 0, 0); out.restore();
    hx.clearRect(0, 0, hogC.width, hogC.height); mx.clearRect(0, 0, mk.width, mk.height);
    start = null; lastY = yTop; lastTok = 40; lastEmb = 680; headDone = false; done = false;
    if (replayBtn) replayBtn.hidden = true;
    if (skipBtn) skipBtn.hidden = false;
  }
  function finish() {
    cancelAnimationFrame(raf);
    done = true;
    out.save(); out.setTransform(1, 0, 0, 1, 0, 0); out.globalAlpha = 1; out.drawImage(full, 0, 0);
    out.globalCompositeOperation = 'multiply'; out.drawImage(hog, 0, 0); out.restore();
    hx.clearRect(0, 0, hogC.width, hogC.height); mx.clearRect(0, 0, mk.width, mk.height);
    if (replayBtn) replayBtn.hidden = false;
    if (skipBtn) skipBtn.hidden = true;
  }
  window.FINISH_POSTER_ANIM = () => { if (!done) finish(); };

  function frame(now) {
    if (start === null) start = now;
    const t = (now - start) / 1000;
    if (!headDone) { if (t < t0) copy(0, 0, W, 222, 0.12); else { copy(0, 0, W, 222); headDone = true; } }
    if (t >= t0) { const x = 40 + (680 - 40) * ease((t - t0) / T_TOK); copy(lastTok, 222, x, yTop); lastTok = Math.max(lastTok, x); }
    if (t >= t1) { const x = 680 + (W - 680) * ease((t - t1) / T_EMB); copy(lastEmb, 222, x, yTop); lastEmb = Math.max(lastEmb, x); }
    const y = sweepY(t);
    if (y > lastY) {
      copy(0, lastY, W, y);
      if (y > HOG.y0) { out.save(); out.setTransform(1, 0, 0, 1, 0, 0); out.drawImage(paper, HOG.x0 * S, HOG.y0 * S, (HOG.x1 - HOG.x0) * S, (HOG.y1 - HOG.y0) * S, HOG.x0 * S, HOG.y0 * S, (HOG.x1 - HOG.x0) * S, (HOG.y1 - HOG.y0) * S); out.restore(); }
      lastY = y;
    }
    mx.clearRect(0, 0, mk.width, mk.height);
    if (t >= t2 && t < t4 + 0.4) {
      const my = Math.min(y, geo.Y_END), a = t < t4 ? 1 : 1 - (t - t4) / 0.4;
      const g = mx.createRadialGradient(geo.meX * S, my * S, 0, geo.meX * S, my * S, 28 * S);
      g.addColorStop(0, `rgba(196,122,44,${0.85 * a})`); g.addColorStop(0.35, `rgba(196,122,44,${0.35 * a})`); g.addColorStop(1, 'rgba(196,122,44,0)');
      mx.fillStyle = g; mx.beginPath(); mx.arc(geo.meX * S, my * S, 28 * S, 0, 6.3); mx.fill();
      mx.fillStyle = `rgba(27,36,32,${a})`; mx.beginPath(); mx.arc(geo.meX * S, my * S, 3.2 * S, 0, 6.3); mx.fill();
      if (t >= t3 && t < t4) { const blk = Math.min(12, Math.floor((t - t3) / T_BLOCK) + 1); mx.font = `600 ${15 * S}px "IBM Plex Mono", monospace`; mx.fillStyle = `rgba(30,86,73,${a})`; mx.textAlign = 'right'; mx.fillText('block ' + blk, (geo.meX - 46) * S, (my - 10) * S); }
    }
    if (t >= t6 && t < t7) {
      const u = (t - t6) / T_HOG, sc = 0.4 + 0.6 * (1 - Math.pow(1 - u, 3)) + 0.08 * Math.sin(u * Math.PI), rot = (1 - ease(u)) * -2.2, dx = (1 - ease(u)) * -120;
      hx.clearRect(0, 0, hogC.width, hogC.height); hx.save(); hx.translate((HOG.cx + dx) * S, HOG.cy * S); hx.rotate(rot); hx.scale(sc, sc); hx.globalAlpha = Math.min(1, u * 3);
      hx.drawImage(hog, HOG.x0 * S, HOG.y0 * S, (HOG.x1 - HOG.x0) * S, (HOG.y1 - HOG.y0) * S, (HOG.x0 - HOG.cx) * S, (HOG.y0 - HOG.cy) * S, (HOG.x1 - HOG.x0) * S, (HOG.y1 - HOG.y0) * S); hx.restore();
    }
    if (t >= t7) { copy(0, 1712, W, H, Math.min(1, (t - t7) / T_FOOT)); }
    if (t >= t8) { finish(); return; }
    raf = requestAnimationFrame(frame);
  }
  if (replayBtn) replayBtn.addEventListener('click', () => { reset(); raf = requestAnimationFrame(frame); });
  if (skipBtn) skipBtn.addEventListener('click', finish);
  stage.classList.add('ready');
  const loading = document.getElementById('loading');
  if (loading) loading.hidden = true;
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches || /[?&]still\b/.test(location.search);
  reset();
  const at = /[?&]t=([\d.]+)/.exec(location.search);
  if (still) finish();
  else if (at) { const orig = requestAnimationFrame; window.requestAnimationFrame = () => 0; for (let ms = 0; ms <= +at[1] * 1000; ms += 16) frame(ms); window.requestAnimationFrame = orig; }
  else raf = requestAnimationFrame(frame);
};
