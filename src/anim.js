// Scale canvas to screen width while staying within mobile canvas memory caps.
(() => {
  const stage = document.getElementById('stage');
  const dpr = window.devicePixelRatio || 1;
  const neededScale = (stage ? stage.getBoundingClientRect().width : 860) * dpr / 1200;
  const maxScale = (navigator.deviceMemory || 4) >= 8 ? 3 : 2;
  window.POSTER_SCALE = Math.min(maxScale, Math.max(2, Math.ceil(neededScale)));

  const showFallback = () => {
    if (!stage || stage.classList.contains('ready')) return;
    const fallbackSrc = stage.dataset.fallback;
    if (fallbackSrc) {
      stage.innerHTML = `<img src="${fallbackSrc}" alt="The life of a token poster" style="width:100%;height:100%;display:block">`;
    } else {
      const loading = document.getElementById('loading');
      if (loading) loading.textContent = 'The animation could not start in this browser.';
    }
  };

  window.addEventListener('error', showFallback);
  setTimeout(showFallback, 20000);
})();

// Progressive reveal of Plate 1 in reading order, ending with the curled hedgehog rolling into place.
window.ANIM = function ({ out, ink, txt, hog, W, H, S, geo }) {
  const makeBuffer = () => {
    const canvas = document.createElement('canvas');
    canvas.width = W * S;
    canvas.height = H * S;
    return canvas;
  };

  // Pre-compose the complete poster (without the hedgehog) and keep a clean paper copy for resets.
  const fullPoster = makeBuffer();
  const fullCtx = fullPoster.getContext('2d');
  fullCtx.drawImage(out.canvas, 0, 0);
  fullCtx.globalCompositeOperation = 'multiply';
  fullCtx.drawImage(ink, 0, 0);
  fullCtx.globalCompositeOperation = 'source-over';
  fullCtx.drawImage(txt, 0, 0);

  const paperBg = makeBuffer();
  paperBg.getContext('2d').drawImage(out.canvas, 0, 0);

  // Release intermediate offscreen buffers right away for mobile memory safety.
  ink.width = ink.height = 0;
  txt.width = txt.height = 0;

  const stage = document.getElementById('stage');
  const hogCanvas = document.getElementById('hog');
  const markerCanvas = document.getElementById('marker');
  const replayBtn = document.getElementById('replay');
  const skipBtn = document.getElementById('skip');

  for (const canvas of [hogCanvas, markerCanvas]) {
    canvas.width = W * S;
    canvas.height = H * S;
  }
  const hogCtx = hogCanvas.getContext('2d');
  const markerCtx = markerCanvas.getContext('2d');

  // Bounding box and center of the curled hedgehog on Plate 1.
  const HOG = { x0: 202, y0: 1502, x1: 362, y1: 1664, cx: 282, cy: 1582, r: 62 };

  // Animation timeline (seconds).
  const DUR = {
    header: 0.85,
    tokens: 1.7,
    embedding: 1.35,
    entry: 0.55,
    block: 0.72,
    delta: 2.4,
    lower: 0.95,
    hedgehog: 1.15,
    footer: 0.55,
  };
  const T = {};
  T.tokens = DUR.header;
  T.embedding = T.tokens + DUR.tokens;
  T.entry = T.embedding + DUR.embedding;
  T.blocksEnd = T.entry + DUR.entry + 12 * DUR.block;
  T.deltaEnd = T.blocksEnd + DUR.delta;
  T.lowerEnd = T.deltaEnd + DUR.lower;
  T.hogEnd = T.lowerEnd + DUR.hedgehog;
  T.done = T.hogEnd + DUR.footer;

  const yStreamStart = geo.Y0 - 50;

  const clamp01 = v => (v < 0 ? 0 : v > 1 ? 1 : v);
  const smoothstep = t => {
    const u = clamp01(t);
    return u * u * (3 - 2 * u);
  };
  const easeOutCubic = t => 1 - Math.pow(1 - clamp01(t), 3);

  function copyRegion(x0, y0, x1, y1, alpha = 1) {
    if (x1 <= x0 || y1 <= y0) return;
    out.save();
    out.setTransform(1, 0, 0, 1, 0, 0);
    out.globalAlpha = alpha;
    out.drawImage(
      fullPoster,
      x0 * S, y0 * S, (x1 - x0) * S, (y1 - y0) * S,
      x0 * S, y0 * S, (x1 - x0) * S, (y1 - y0) * S
    );
    out.restore();
  }

  function sweepYAt(t) {
    if (t < T.embedding) return yStreamStart;
    if (t < T.entry + DUR.entry) {
      return yStreamStart + (geo.Y0 - yStreamStart) * smoothstep((t - T.entry) / DUR.entry);
    }
    if (t < T.blocksEnd) {
      const k = (t - (T.entry + DUR.entry)) / DUR.block;
      const block = Math.floor(k);
      const frac = k - block;
      return geo.Y0 + (block + smoothstep(Math.min(1, frac * 1.25))) * geo.LH;
    }
    if (t < T.deltaEnd) {
      return geo.Y_END + (1500 - geo.Y_END) * smoothstep((t - T.blocksEnd) / DUR.delta);
    }
    if (t < T.lowerEnd) {
      return 1500 + (1712 - 1500) * smoothstep((t - T.deltaEnd) / DUR.lower);
    }
    return 1712;
  }

  function drawStreamMarker(t, y) {
    markerCtx.clearRect(0, 0, markerCanvas.width, markerCanvas.height);
    if (t < T.embedding || t >= T.blocksEnd + 0.4) return;

    const my = Math.min(y, geo.Y_END);
    const alpha = t < T.blocksEnd ? 1 : clamp01(1 - (t - T.blocksEnd) / 0.4);
    const glow = markerCtx.createRadialGradient(geo.meX * S, my * S, 0, geo.meX * S, my * S, 28 * S);
    glow.addColorStop(0, `rgba(196,122,44,${0.85 * alpha})`);
    glow.addColorStop(0.35, `rgba(196,122,44,${0.35 * alpha})`);
    glow.addColorStop(1, 'rgba(196,122,44,0)');

    markerCtx.fillStyle = glow;
    markerCtx.beginPath();
    markerCtx.arc(geo.meX * S, my * S, 28 * S, 0, Math.PI * 2);
    markerCtx.fill();

    markerCtx.fillStyle = `rgba(27,36,32,${alpha})`;
    markerCtx.beginPath();
    markerCtx.arc(geo.meX * S, my * S, 3.2 * S, 0, Math.PI * 2);
    markerCtx.fill();

    if (t >= T.entry + DUR.entry && t < T.blocksEnd) {
      const blockNum = Math.min(12, Math.floor((t - (T.entry + DUR.entry)) / DUR.block) + 1);
      markerCtx.font = `600 ${15 * S}px "IBM Plex Mono", monospace`;
      markerCtx.fillStyle = `rgba(30,86,73,${alpha})`;
      markerCtx.textAlign = 'right';
      markerCtx.fillText(`block ${blockNum}`, (geo.meX - 46) * S, (my - 10) * S);
    }
  }

  // Roll the curled hedgehog smoothly down from the green ␣ball channel into its resting spot,
  // with natural rolling rotation and a gentle plush settle at the end.
  function drawHedgehogFrame(u) {
    hogCtx.clearRect(0, 0, hogCanvas.width, hogCanvas.height);
    const p = clamp01(u);

    // Phase 1 (0 -> 0.72): roll down-left along the green ribbon's exit arc into resting position.
    // Phase 2 (0.72 -> 1.0): soft damped wobble & tiny plush squash-stretch settle.
    const rollT = easeOutCubic(Math.min(1, p / 0.72));
    const settleT = p > 0.72 ? (p - 0.72) / 0.28 : 0;

    // Gentle arc from upper-right (the green ␣ball channel) into (HOG.cx, HOG.cy).
    const dx = (1 - rollT) * 96;
    const dy = (1 - rollT) * -58 - Math.sin(rollT * Math.PI) * 14;

    // Physically consistent counter-clockwise roll as it travels left, plus a cozy damped rock.
    const rollAngle = (1 - rollT) * 1.85;
    const rockAngle = settleT > 0 ? Math.sin(settleT * Math.PI * 2.2) * Math.exp(-3.5 * settleT) * 0.08 : 0;
    const angle = rollAngle + rockAngle;

    // Subtle squash-and-stretch on landing so the ball feels soft and light.
    const bounce = settleT > 0 ? Math.sin(settleT * Math.PI * 2) * Math.exp(-4.0 * settleT) * 0.045 : 0;
    const scaleX = (0.86 + 0.14 * rollT) * (1 + bounce);
    const scaleY = (0.86 + 0.14 * rollT) * (1 - bounce);
    const alpha = clamp01(p * 4.5);

    const w = HOG.x1 - HOG.x0;
    const h = HOG.y1 - HOG.y0;
    hogCtx.save();
    hogCtx.translate((HOG.cx + dx) * S, (HOG.cy + dy) * S);
    hogCtx.rotate(angle);
    hogCtx.scale(scaleX, scaleY);
    hogCtx.globalAlpha = alpha;
    hogCtx.drawImage(
      hog,
      HOG.x0 * S, HOG.y0 * S, w * S, h * S,
      (HOG.x0 - HOG.cx) * S, (HOG.y0 - HOG.cy) * S, w * S, h * S
    );
    hogCtx.restore();
  }

  let startTime = null;
  let lastY = yStreamStart;
  let lastTokX = 40;
  let lastEmbX = 680;
  let rafId = 0;
  let headerRevealed = false;
  let finished = false;

  function reset() {
    cancelAnimationFrame(rafId);
    out.save();
    out.setTransform(1, 0, 0, 1, 0, 0);
    out.globalAlpha = 1;
    out.drawImage(paperBg, 0, 0);
    out.restore();
    hogCtx.clearRect(0, 0, hogCanvas.width, hogCanvas.height);
    markerCtx.clearRect(0, 0, markerCanvas.width, markerCanvas.height);

    startTime = null;
    lastY = yStreamStart;
    lastTokX = 40;
    lastEmbX = 680;
    headerRevealed = false;
    finished = false;
    if (replayBtn) replayBtn.hidden = true;
    if (skipBtn) skipBtn.hidden = false;
  }

  function finish() {
    cancelAnimationFrame(rafId);
    finished = true;
    out.save();
    out.setTransform(1, 0, 0, 1, 0, 0);
    out.globalAlpha = 1;
    out.drawImage(fullPoster, 0, 0);
    out.globalCompositeOperation = 'multiply';
    out.drawImage(hog, 0, 0);
    out.restore();
    hogCtx.clearRect(0, 0, hogCanvas.width, hogCanvas.height);
    markerCtx.clearRect(0, 0, markerCanvas.width, markerCanvas.height);
    if (replayBtn) replayBtn.hidden = false;
    if (skipBtn) skipBtn.hidden = true;
  }

  window.FINISH_POSTER_ANIM = () => {
    if (!finished) finish();
  };

  function tick(now) {
    if (startTime === null) startTime = now;
    const t = (now - startTime) / 1000;

    if (!headerRevealed) {
      if (t < T.tokens) copyRegion(0, 0, W, 222, 0.14);
      else { copyRegion(0, 0, W, 222, 1); headerRevealed = true; }
    }
    if (t >= T.tokens) {
      const nextX = 40 + (680 - 40) * smoothstep((t - T.tokens) / DUR.tokens);
      copyRegion(lastTokX, 222, nextX, yStreamStart);
      lastTokX = Math.max(lastTokX, nextX);
    }
    if (t >= T.embedding) {
      const nextX = 680 + (W - 680) * smoothstep((t - T.embedding) / DUR.embedding);
      copyRegion(lastEmbX, 222, nextX, yStreamStart);
      lastEmbX = Math.max(lastEmbX, nextX);
    }

    const y = sweepYAt(t);
    if (y > lastY) {
      copyRegion(0, lastY, W, y);
      // Keep the hedgehog's resting area clean paper until it rolls in.
      if (y > HOG.y0) {
        out.save();
        out.setTransform(1, 0, 0, 1, 0, 0);
        out.drawImage(
          paperBg,
          HOG.x0 * S, HOG.y0 * S, (HOG.x1 - HOG.x0) * S, (HOG.y1 - HOG.y0) * S,
          HOG.x0 * S, HOG.y0 * S, (HOG.x1 - HOG.x0) * S, (HOG.y1 - HOG.y0) * S
        );
        out.restore();
      }
      lastY = y;
    }

    drawStreamMarker(t, y);

    if (t >= T.lowerEnd && t < T.done) {
      drawHedgehogFrame((t - T.lowerEnd) / DUR.hedgehog);
    }
    if (t >= T.hogEnd) {
      copyRegion(0, 1712, W, H, clamp01((t - T.hogEnd) / DUR.footer));
    }
    if (t >= T.done) {
      finish();
      return;
    }
    rafId = requestAnimationFrame(tick);
  }

  if (replayBtn) {
    replayBtn.addEventListener('click', () => {
      reset();
      rafId = requestAnimationFrame(tick);
    });
  }
  if (skipBtn) skipBtn.addEventListener('click', finish);

  stage.classList.add('ready');
  const loading = document.getElementById('loading');
  if (loading) loading.hidden = true;

  const prefersStill = window.matchMedia('(prefers-reduced-motion: reduce)').matches || /[?&]still\b/.test(location.search);
  reset();
  const seekAt = /[?&]t=([\d.]+)/.exec(location.search);
  if (prefersStill) {
    finish();
  } else if (seekAt) {
    const origRaf = window.requestAnimationFrame;
    window.requestAnimationFrame = () => 0;
    for (let ms = 0; ms <= Number(seekAt[1]) * 1000; ms += 16) tick(ms);
    window.requestAnimationFrame = origRaf;
  } else {
    rafId = requestAnimationFrame(tick);
  }
};
