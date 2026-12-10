// ================= PLATE II: where does "curled" go? (1200 x 1940) =================
const I = __INTERP__, SAE = __SAE__;
const pc = v => v >= 0.995 ? '100%' : v >= 0.1 ? Math.round(v * 100) + '%' : v >= 0.01 ? (v * 100).toFixed(0) + '%' : (v * 100).toFixed(1) + '%';

function header2() {
  text('Where does “curled” go?', 60, 128, { font: F.title, size: 70, weight: 800, color: C.ink });
  text('three experiments on one sentence, inside GPT-2 small', 64, 172, { font: F.title, size: 23, italic: true, color: C.graphite });
  pencil(ink, [[64, 198], [1136, 198]], { w: 1.1, color: C.graphite, alpha: 0.7 });
}

function prompts() {
  const card = (x, word, p, col, sub) => {
    const cx = x + 250, cy = 276, rx = 250, ry = 48;
    const b = blob(cx, cy, rx, ry, 64, 0.015);
    hatch(ink, polyPath(b), { color: col, alpha: 0.2, gap: 1.8, box: [x - 4, cy - ry - 4, x + 504, cy + ry + 4], layers: 1 });
    pencil(ink, b, { w: 1.05, alpha: 0.75, passes: 1 });
    text('The hedgehog ' + word + ' up into a …', x + 40, 272, { font: F.hand, size: 29, weight: 700, color: C.ink });
    text('␣ball ' + pct(p), x + 462, 272, { font: F.mono, size: 16, weight: 500, color: col, align: 'right' });
    text(sub, cx, 306, { font: F.mono, size: 11.5, weight: 500, color: C.sepia, align: 'center' });
  };
  card(64, 'curled', I.p_clean, C.madder, 'the real sentence');
  card(636, 'walked', I.p_corrupt, C.indigo, 'one word changed');
  wrap('Change one word and ␣ball falls from 64.2% to 0.47%. The model must carry “curled” over to ␣a somewhere inside. These three experiments trace where.', 64, 356, 1070, { size: 22, lh: 24, color: C.graphite });
}

// ---------- 1 · copy one spot back ----------
const GX = p => 118 + p * 78, GY = d => 520 + d * 42;
function patchMap() {
  pencil(ink, [[64, 424], [1136, 424]], { w: 0.8, color: C.quill, alpha: 0.7, passes: 1 });
  text('1 · copy one spot back', 64, 460, { font: F.mono, size: 12.5, color: C.sepia, weight: 500 });
  const T = I.tokens.length;
  for (let p = 0; p < T; p++) {
    const x = GX(p), poly = [[x - 13, GY(0) - 20], [x + 13, GY(0) - 20], [x + 13, GY(12) + 16], [x - 13, GY(12) + 16]];
    hatch(ink, polyPath(poly), { color: p === 3 ? C.ochre : C.quill, alpha: p === 3 ? 0.28 : 0.22, angle: -1.45, gap: 1.8, box: [x - 14, GY(0) - 22, x + 14, GY(12) + 18] });
    const tk = p === 3 ? '␣curled' : show(I.tokens[p]);
    text(tk, x, GY(0) - 30, { font: F.hand, size: p === 3 || p === 6 ? 21 : 19, weight: 700, align: 'center', color: p === 3 ? C.madder : C.ink });
  }
  text('␣walked in the other run', GX(3), GY(0) - 52, { font: F.mono, size: 10, align: 'center', color: C.indigo, weight: 500 });
  for (let d = 0; d <= 12; d++) text(d === 0 ? 'start' : d === 12 ? 'end' : 'after ' + d, 64, GY(d) + 4, { font: F.mono, size: 10.5, color: C.sepia, weight: 500 });
  for (let d = 0; d <= 12; d++) for (let p = 0; p < T; p++) {
    const v = Math.max(0, I.resid_grid[d][p]), x = GX(p), y = GY(d);
    if (v < 0.004) { ink.globalAlpha = 0.45; ink.fillStyle = C.quillDark; ink.beginPath(); ink.arc(x, y, 1.1, 0, 6.3); ink.fill(); ink.globalAlpha = 1; continue; }
    const r = 2.5 + 17 * Math.sqrt(v), b = blob(x, y, r, r, 28, 0.04);
    hatch(ink, polyPath(b), { color: C.madder, alpha: 0.35 + 0.5 * Math.min(1, v * 1.5), gap: 1.2, box: [x - r - 2, y - r - 2, x + r + 2, y + r + 2], layers: 2 });
    pencil(ink, b, { w: 0.8, color: C.madder, alpha: 0.8, passes: 1, wobble: 0.15 });
    if (v >= 0.05) text(pc(v), x + r + 4, y + 4, { font: F.mono, size: 10.5, weight: 500, color: C.ink, bg: true });
  }
  const pts = []; for (let t = 0; t <= 1.0001; t += 0.05) { const e = t * t * (3 - 2 * t); pts.push([GX(3) + 10 + (GX(6) - GX(3) - 22) * e, GY(3) + 8 + (GY(9) - GY(3) - 8) * t]); }
  pencil(ink, pts, { w: 1.3, color: C.ink, alpha: 0.55, passes: 1, wobble: 0.5 });
  const [ax, ay] = pts[pts.length - 1]; pencil(ink, [[ax - 8, ay - 6], [ax, ay], [ax - 1, ay - 10]], { w: 1.3, color: C.ink, alpha: 0.55, passes: 1 });
  text('“curled” moves over', GX(4) + 2, GY(5) + 2, { font: F.hand, size: 20, weight: 600, rot: 0.55, color: C.ink, bg: true });

  const x = 690, w = 450; let y = 478;
  const para = (title, body) => { text(title, x, y, { font: F.title, size: 18, weight: 600 }); y = wrap(body, x, y + 23, w, { size: 19.5, lh: 21, color: C.graphite }) + 16; };
  para('How it works', 'Run the “walked” sentence. Pick one token and one depth, copy its stream from the “curled” run, and measure how much of ␣ball returns. 100% means that spot alone carries the full effect.');
  para('Early: it stays in its own stream', 'Patching ␣curled at the start or after blocks 1 or 2 brings back 90% to 100%. After block 3 it brings back 41%, and after block 4 almost nothing.');
  para('Middle: split across streams', 'After block 4 the best single spot is ␣into at 9%. No single token holds it alone here; the signal spreads across ␣up, ␣into, and ␣a together.');
  para('Late: it gathers in ␣a', 'From block 6 onward it collects in ␣a: 6%, 12%, 33%, 57%, then 85% after block 10. By the end, ␣a holds all of it.');
  text('circle area = share of ␣ball recovered', x, y + 6, { font: F.mono, size: 11, color: C.sepia, weight: 500 });
}

// ---------- 2 · test single heads ----------
function headGrids() {
  const y0 = 1180, cell = 21;
  pencil(ink, [[64, 1088], [1136, 1088]], { w: 0.8, color: C.quill, alpha: 0.7, passes: 1 });
  text('2 · test one head at a time', 64, 1126, { font: F.mono, size: 12.5, color: C.sepia, weight: 500 });
  const grid = (x0, title, sub, val, special) => {
    text(title, x0, y0 - 24, { font: F.title, size: 17, weight: 600 });
    text(sub, x0, y0 - 7, { font: F.mono, size: 10, color: C.sepia });
    for (let h = 0; h < 12; h++) text(String(h + 1), x0 + 26 + h * cell + cell / 2, y0 + 14, { font: F.mono, size: 9, align: 'center', color: C.sepia });
    for (let l = 0; l < 12; l++) {
      text(String(l + 1), x0 + 14, y0 + 36 + l * cell, { font: F.mono, size: 9, align: 'right', color: C.sepia });
      for (let h = 0; h < 12; h++) {
        const cx = x0 + 26 + h * cell + cell / 2, cy = y0 + 32 + l * cell, v = val(l, h);
        ink.globalAlpha = 0.35; ink.fillStyle = C.quillDark; ink.beginPath(); ink.arc(cx, cy, 0.9, 0, 6.3); ink.fill(); ink.globalAlpha = 1;
        if (v > 0.003) { const r = Math.min(10, 1.2 + 9.5 * Math.sqrt(v)); const b = blob(cx, cy, r, r, 18, 0.05); hatch(ink, polyPath(b), { color: special(l, h) ? C.madder : C.indigo, alpha: 0.75, gap: 1, box: [cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1], layers: 2 }); pencil(ink, b, { w: 0.6, color: special(l, h) ? C.madder : C.indigo, alpha: 0.8, passes: 1, wobble: 0.1 }); }
      }
    }
    text('heads →', x0 + 26 + 12 * cell + 4, y0 + 14, { font: F.mono, size: 9, color: C.sepia });
    text('blocks ↓', x0 - 4, y0 + 32 + 12 * cell + 10, { font: F.mono, size: 9, color: C.sepia });
  };
  const sp = (l, h) => (l === 0 && h === 10) || (l === 3 && h === 9);
  grid(64, 'Copy one head back', 'in the ␣a stream, into the “walked” run', (l, h) => Math.max(0, I.head_patch[l][h]) * 30, () => false);
  grid(390, 'Zero one head out', 'output set to zero, in the real sentence', (l, h) => Math.max(0, I.p_clean - I.head_ablate[l][h]) / I.p_clean, sp);
  const at = (l, h) => [390 + 26 + h * cell + cell / 2, y0 + 32 + l * cell];
  const [ax, ay] = at(0, 10); pencil(ink, [[ax + 10, ay - 4], [700, 1160]], { w: 0.9, color: C.madder, alpha: 0.8, passes: 1 });
  const [bx, by] = at(3, 9); pencil(ink, [[bx + 8, by], [700, 1296]], { w: 0.9, color: C.madder, alpha: 0.8, passes: 1 });
  const x = 712, w = 428;
  text('Block 1, head 11', x, 1164, { font: F.title, size: 17, weight: 600, color: C.madder });
  wrap('Zeroed out, ␣ball drops from 64.2% to 0.7%. On “Once upon a”, the same change still leaves ␣time on top.', x, 1186, w, { size: 19, lh: 20.5, color: C.graphite });
  text('Block 4, head 10', x, 1300, { font: F.title, size: 17, weight: 600, color: C.madder });
  wrap('This head puts 74% of its attention on ␣curled, yet zeroing it only lowers ␣ball to 55%. Attention weight does not prove causal weight.', x, 1322, w, { size: 19, lh: 20.5, color: C.graphite });
  wrap('Left grid: no single head recovers more than 0.5%. Multiple heads share the move. Dots on the left are scaled up 30x to remain visible.', 64, 1488, 640, { size: 17.5, lh: 19, color: C.graphite });
}

// ---------- 3 · read the stream with a dictionary ----------
function features() {
  pencil(ink, [[64, 1564], [1136, 1564]], { w: 0.8, color: C.quill, alpha: 0.7, passes: 1 });
  text('3 · read the ␣a stream with a dictionary', 64, 1602, { font: F.mono, size: 12.5, color: C.sepia, weight: 500 });
  wrap('A sparse autoencoder maps the 768 numbers into a few active features out of 24,576. Shown below are the two strongest labeled features in ␣a at sampled depths.', 64, 1626, 1070, { size: 19, lh: 20.5, color: C.graphite });
  const keys = Object.keys(SAE).sort((a, b) => depthOf(a) - depthOf(b));
  const n = keys.length, x0 = 120, x1 = 1100, yL = 1768, size = 16, lh = 16;
  const lines = (str) => { txt.font = `400 ${size * 0.78}px ${F.title}`; let c = 1, line = ''; for (const w of str.split(' ')) { const t = line ? line + ' ' + w : w; if (txt.measureText(t).width > 150 && line) { c++; line = w; } else line = t; } return c; };
  pencil(ink, [[70, yL], [1140, yL]], { w: 2.2, color: C.madder, alpha: 0.6, passes: 2 });
  keys.forEach((k, i) => {
    const x = n > 1 ? x0 + (x1 - x0) * i / (n - 1) : (x0 + x1) / 2, d = depthOf(k), up = i % 2 === 0;
    ink.fillStyle = C.ink; ink.beginPath(); ink.arc(x, yL, 4, 0, 6.3); ink.fill();
    text('after block ' + d, x, yL + (up ? 17 : -9), { font: F.mono, size: 10, align: 'center', color: C.sepia, weight: 500 });
    const labels = SAE[k].positions['6'].filter(f => f.label).slice(0, 2).map(f => { let lb = f.label.trim().replace(/\.$/, ''); if (lb.length > 46) lb = lb.slice(0, lb.lastIndexOf(' ', 44)) + ' …'; return '“' + lb + '”'; });
    const h = labels.reduce((a, l) => a + lines(l) * lh + 5, 0);
    let y = up ? yL - 26 - h + lh * 0.8 : yL + 34;
    pencil(ink, [[x, yL + (up ? -6 : 6)], [x, up ? yL - 22 : yL + 22]], { w: 0.7, alpha: 0.5, passes: 1 });
    for (const l of labels) y = wrap(l, x - 75, y, 150, { size, lh, color: C.ink }) + 5;
  });
  text('Late features mention recipes, likely from phrases like “roll into a ball”. SAEs: Joseph Bloom. Labels: Neuronpedia.', 64, 1906, { font: F.mono, size: 10.5, color: C.sepia, weight: 500 });
}
function depthOf(k) { const l = +k.split('.')[1]; return k.includes('post') ? l + 1 : l; }
