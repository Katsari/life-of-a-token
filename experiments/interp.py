import json, sys, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.set_grad_enabled(False)
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
BALL = tok.encode(" ball")[0]
def ids(s): return tok(s, return_tensors="pt").input_ids
def pball(logits): return logits[0, -1].softmax(-1)[BALL].item()
CLEAN = "The hedgehog curled up into a"
if sys.argv[1:] == ["probe"]:
    for w in [" sat", " stood", " climbed", " jumped", " moved", " walked", " looked", " went"]:
        s = CLEAN.replace(" curled", w); i = ids(s)
        p = m(i).logits[0, -1].softmax(-1); top = p.topk(3)
        print(repr(w), i.shape[1], round(pball(m(i).logits), 4), [(tok.decode([j]), round(v.item(), 3)) for v, j in zip(top.values, top.indices)])
    sys.exit()
CORR = CLEAN.replace(" curled", sys.argv[1])
ci, xi = ids(CLEAN), ids(CORR); T = ci.shape[1]; assert xi.shape[1] == T
# clean cache: block inputs, final pre-LayerNorm stream, per-head outputs before c_proj
cache = {"pre": {}, "heads": {}, "attn": {}, "mlp": {}}
hs = []
for l, b in enumerate(m.transformer.h):
    hs.append(b.register_forward_pre_hook(lambda mod, a, l=l: cache["pre"].__setitem__(l, a[0].clone())))
    hs.append(b.attn.c_proj.register_forward_pre_hook(lambda mod, a, l=l: cache["heads"].__setitem__(l, a[0].clone())))
    hs.append(b.attn.register_forward_hook(lambda mod, a, o, l=l: cache["attn"].__setitem__(l, o[0].clone())))
    hs.append(b.mlp.register_forward_hook(lambda mod, a, o, l=l: cache["mlp"].__setitem__(l, o.clone())))
hs.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cache["pre"].__setitem__(12, a[0].clone())))
p_clean = pball(m(ci).logits)
for h in hs: h.remove()
p_corr = pball(m(xi).logits)
rec = lambda p: (p - p_corr) / (p_clean - p_corr)
def run_patched(module, l_or_none, fn, pre=True):
    h = (module.register_forward_pre_hook(lambda mod, a: (fn(a[0].clone()),) + tuple(a[1:])) if pre
         else module.register_forward_hook(lambda mod, a, o: fn(o)))
    try: return pball(m(xi).logits)
    finally: h.remove()
# 1. residual stream patching, every depth x position
grid = []
for d in range(13):
    mod = m.transformer.h[d] if d < 12 else m.transformer.ln_f
    row = []
    for p in range(T):
        def f(x, d=d, p=p): x[:, p] = cache["pre"][d][:, p]; return x
        row.append(round(rec(run_patched(mod, d, f)), 4))
    grid.append(row)
# 2. per-head patching at the last position
heads = []
for l in range(12):
    row = []
    for hh in range(12):
        def f(x, l=l, hh=hh): x[:, -1, hh*64:(hh+1)*64] = cache["heads"][l][:, -1, hh*64:(hh+1)*64]; return x
        row.append(round(rec(run_patched(m.transformer.h[l].attn.c_proj, l, f)), 4))
    heads.append(row)
# 3. attention / MLP output patching at the last position
def patch_out(mod, key, l):
    def f(o):
        if isinstance(o, tuple): x = o[0].clone(); x[:, -1] = cache[key][l][:, -1]; return (x,) + tuple(o[1:])
        x = o.clone(); x[:, -1] = cache[key][l][:, -1]; return x
    return round(rec(run_patched(mod, l, f, pre=False)), 4)
attn_out = [patch_out(m.transformer.h[l].attn, "attn", l) for l in range(12)]
mlp_out = [patch_out(m.transformer.h[l].mlp, "mlp", l) for l in range(12)]
# 4. zero-ablate each head in the clean run
abl = []
for l in range(12):
    row = []
    for hh in range(12):
        h = m.transformer.h[l].attn.c_proj.register_forward_pre_hook(lambda mod, a, hh=hh: (a[0].clone().index_fill_(-1, torch.arange(hh*64, (hh+1)*64), 0.0),))
        row.append(round(pball(m(ci).logits), 4)); h.remove()
    abl.append(row)
out = dict(clean=CLEAN, corrupt=CORR, tokens=[tok.decode([i]) for i in ci[0]], corrupt_tokens=[tok.decode([i]) for i in xi[0]],
           p_clean=p_clean, p_corrupt=p_corr, resid_grid=grid, head_patch=heads, attn_patch=attn_out, mlp_patch=mlp_out, head_ablate=abl)
json.dump(out, open("interp.json", "w"))
print("p_clean", round(p_clean, 4), "p_corrupt", round(p_corr, 4))
print("resid grid (rows = before block d+1, last row = final):")
for d, r in enumerate(grid): print(d, r)
import numpy as np
H_ = np.array(heads); print("top head patches:", [(int(i // 12) + 1, int(i % 12) + 1, round(float(H_.flat[i]), 3)) for i in np.argsort(-H_.ravel())[:8]])
print("attn patch", attn_out); print("mlp patch", mlp_out)
A = np.array(abl); print("biggest drops when ablated:", [(int(i // 12) + 1, int(i % 12) + 1, round(float(A.flat[i]), 3)) for i in np.argsort(A.ravel())[:8]])
print("block 4 head 10 ablated:", abl[3][9])
