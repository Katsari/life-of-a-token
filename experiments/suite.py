# Minimal-pair suite: does the "curled -> ball" route seen in one sentence hold across many?
# For each pair (clean "S curled up into a", corrupt with another verb), patch the residual
# stream at every depth and role, and record the share of P(" ball") that comes back.
import itertools, os
from gpt2_common import encode, load_gpt2, p_ball, read_json, write_json

tok, m, BALL = load_gpt2()
SUBJ = ["The hedgehog", "The cat", "The kitten", "The dog", "The puppy", "The child", "The baby", "She", "He", "The fox",
        "The squirrel", "The snake", "The armadillo", "The girl", "The boy", "My cat", "The little hedgehog", "The old dog",
        "The tired kitten", "The small boy", "The woman", "The man", "The hamster", "The mouse", "The rabbit", "The bear",
        "The caterpillar", "The pangolin", "My little sister", "The frightened child", "The worm", "The sleepy cat"]
CORR = [" walked", " climbed", " moved", " looked", " went", " ran", " jumped", " stood", " sat", " got"]
def pb(ids, hook=None):
    return p_ball(m(ids).logits, BALL)
pairs = []
for s, c in itertools.product(SUBJ, CORR):
    a, b = encode(tok, s + " curled up into a"), encode(tok, s + c + " up into a")
    if a.shape != b.shape: continue
    pc, px = pb(a), pb(b)
    if pc > 0.2 and px < 0.05: pairs.append((s, c, a, b, pc, px))
print("pairs kept", len(pairs), "of", len(SUBJ) * len(CORR), flush=True)
ROLES = ["first", "subject", "verb", "up", "into", "a"]
res = read_json("suite.json")["pairs"] if os.path.exists("suite.json") else []  # resume after an interruption
done = {(r["subject"], r["corrupt"]) for r in res}
for n, (s, c, a, b, pc, px) in enumerate(pairs):
    if (s, c.strip()) in done: continue
    T = a.shape[1]; role = ["first"] + ["subject"] * (T - 5) + ["verb", "up", "into", "a"]
    cache = {}
    hs = [blk.register_forward_pre_hook(lambda mod, x, l=l: cache.__setitem__(l, x[0].clone())) for l, blk in enumerate(m.transformer.h)]
    hs.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, x: cache.__setitem__(12, x[0].clone())))
    m(a); [h.remove() for h in hs]
    grid = []
    for d in range(13):
        mod = m.transformer.h[d] if d < 12 else m.transformer.ln_f
        row = {r: 0.0 for r in ROLES}
        for p in range(T):
            def f(module, x, d=d, p=p):
                y = x[0].clone(); y[:, p] = cache[d][:, p]; return (y,) + tuple(x[1:])
            h = mod.register_forward_pre_hook(f); v = (pb(b) - px) / (pc - px); h.remove()
            row[role[p]] = max(row[role[p]], round(v, 4))  # subject spans several tokens: keep the best one
        grid.append([row[r] for r in ROLES])
    res.append(dict(subject=s, corrupt=c.strip(), p_clean=round(pc, 4), p_corrupt=round(px, 4), grid=grid))
    if n % 10 == 0: print(n, s, c, round(pc, 3), round(px, 4), "a-row", [g[5] for g in grid], flush=True)
    if len(res) % 20 == 0: write_json("suite.json", dict(roles=ROLES, pairs=res))
write_json("suite.json", dict(roles=ROLES, pairs=res))
import numpy as np
G = np.array([r["grid"] for r in res])
print("mean grid (rows=depth 0..12, cols=", ROLES, ")")
for d in range(13): print(d, np.round(G[:, d].mean(0), 2), " sd a:", round(float(G[:, d, 5].std()), 2), " sd verb:", round(float(G[:, d, 2].std()), 2))
