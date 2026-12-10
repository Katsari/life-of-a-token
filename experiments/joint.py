# Joint patching on the minimal-pair suite: copy several streams at once from the "curled" run
# into the other-verb run, at each depth, and record the share of P(" ball") that comes back.
# Tests whether the low single-stream recovery in blocks 4 to 7 is because the information is
# split across streams. Patching every stream from the verb on must give 100% at every depth,
# since the earlier streams are identical in both runs; that row checks the method.
import json, os, time, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
os.chdir(os.path.dirname(os.path.abspath(__file__)))
torch.set_grad_enabled(False)
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval().to(dev)
BALL = tok.encode(" ball")[0]
# offsets from the end of the sentence: verb -4, up -3, into -2, a -1
COMBOS = {"into": [-2], "a": [-1], "into+a": [-2, -1], "up+into+a": [-3, -2, -1], "verb+up+into+a": [-4, -3, -2, -1]}
pairs = json.load(open("suite.json"))["pairs"]
names = list(COMBOS)
jobs = [(d, k) for d in range(13) for k in names]  # one batch row per (depth, combo)
mods = list(m.transformer.h) + [m.transformer.ln_f]
out, t0 = [], time.time()
for n, p in enumerate(pairs):
    a = tok(p["subject"] + " curled up into a", return_tensors="pt").input_ids.to(dev)
    b = tok(p["subject"] + " " + p["corrupt"] + " up into a", return_tensors="pt").input_ids.to(dev)
    assert a.shape == b.shape
    T = a.shape[1]
    cache = {}
    hs = [mod.register_forward_pre_hook(lambda _m, x, d=d: cache.__setitem__(d, x[0].clone())) for d, mod in enumerate(mods)]
    pc = m(a).logits[0, -1].softmax(-1)[BALL].item(); [h.remove() for h in hs]
    px = m(b).logits[0, -1].softmax(-1)[BALL].item()
    B = b.repeat(len(jobs), 1)
    def hook(d):
        def f(_m, x):
            y = x[0].clone()
            for r, (dd, k) in enumerate(jobs):
                if dd == d:
                    for o in COMBOS[k]: y[r, T + o] = cache[d][0, T + o]
            return (y,) + tuple(x[1:])
        return f
    hs = [mod.register_forward_pre_hook(hook(d)) for d, mod in enumerate(mods)]
    pb = m(B).logits[:, -1].softmax(-1)[:, BALL].tolist(); [h.remove() for h in hs]
    grid = {k: [None] * 13 for k in names}
    for r, (d, k) in enumerate(jobs): grid[k][d] = round((pb[r] - px) / (pc - px), 4)
    out.append(dict(subject=p["subject"], corrupt=p["corrupt"], p_clean=round(pc, 4), p_corrupt=round(px, 4), grid=grid))
    if abs(pc - p["p_clean"]) > 1e-3: print("WARN clean prob differs from suite.json", p["subject"], p["corrupt"], pc, p["p_clean"], flush=True)
    if n % 50 == 0: print(n, p["subject"], p["corrupt"], f"{time.time() - t0:.0f}s", flush=True)
json.dump(dict(combos=COMBOS, pairs=out), open("joint.json", "w"))
import numpy as np
print("mean recovery by depth (0 = embeddings, d = after block d); middle 80% in brackets")
for k in names:
    G = np.array([o["grid"][k] for o in out])
    print(f"{k:>15}", " ".join(f"{v:4.0%}" for v in G.mean(0)))
    print(f"{'p10..p90':>15}", " ".join(f"{a:.0%}-{b:.0%}" for a, b in zip(np.percentile(G, 10, 0), np.percentile(G, 90, 0))))
