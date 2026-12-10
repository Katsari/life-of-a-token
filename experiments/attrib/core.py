"""Shared machinery: GPT-2 small, a manual forward with optional frozen attention/LayerNorm,
and the Dunefsky/Chlenski transcoders (pchlenski/gpt2-transcoders).

Conventions (match TransformerLens, which the transcoders were trained in):
- transcoder input  = blocks.L.ln2.hook_normalized = (x - mean) / sqrt(var + eps), no gamma/beta
  (TL folds gamma/beta into W_in, so the MLP sees exactly this).
- transcoder output = blocks.L.hook_mlp_out in TL with center_writing_weights, which equals the
  HF MLP output minus its mean over d_model. The mean is removed by the next LayerNorm anyway.
- encode: relu((n - b_dec) @ W_enc + b_enc); decode: f @ W_dec + b_dec_out (checked in recon stage).
"""
import torch, torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import tc_load

tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
for p_ in m.parameters(): p_.requires_grad_(False)
BLK = m.transformer.h
WTE, WPE = m.transformer.wte.weight, m.transformer.wpe.weight
LNF = m.transformer.ln_f
EPS = 1e-5
BALL = tok.encode(" ball")[0]
CLEAN = "The hedgehog curled up into a"
IDS = tok(CLEAN, return_tensors="pt").input_ids[0]
T = IDS.shape[0]
TOKS = [tok.decode([i]) for i in IDS]
NH, DH, D = 12, 64, 768

def embed(ids=IDS): return (WTE[ids] + WPE[torch.arange(len(ids))])[None]

def ln_parts(x):
    xc = x - x.mean(-1, keepdim=True)
    return xc, (xc.pow(2).mean(-1, keepdim=True) + EPS).sqrt()

def true_mlp(l, n):
    b = BLK[l]
    return b.mlp(n * b.ln_2.weight + b.ln_2.bias)

def forward(x0, frozen=None, mlp_fn=None, head_gate=None, head_zero=None , freeze_from=0, freeze_ln=True, freeze_pat=True):
    """x0: [B,T,D] embeddings. frozen: dict of clean 'pat','s1','s2','sf' (frozen for layers >= freeze_from).
    mlp_fn(l, n, x_mid) -> mlp output. head_gate: [12,12,T] multiplier on head outputs (z).
    head_zero: list of (layer, head) to zero."""
    x = x0; B = x.shape[0]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for l, b in enumerate(BLK):
        fz = frozen is not None and l >= freeze_from
        xc, s = ln_parts(x)
        if fz and freeze_ln: s = frozen["s1"][l]
        h = xc / s * b.ln_1.weight + b.ln_1.bias
        q, k, v = (h @ b.attn.c_attn.weight + b.attn.c_attn.bias).split(D, -1)
        q, k, v = [t.view(B, T, NH, DH).transpose(1, 2) for t in (q, k, v)]
        if fz and freeze_pat: pat = frozen["pat"][l]
        else:
            sc = (q @ k.transpose(-1, -2)) / DH ** 0.5
            pat = sc.masked_fill(~mask, float("-inf")).softmax(-1)
        z = pat @ v                                   # [B,H,T,DH]
        if head_gate is not None: z = z * head_gate[l][None, :, :, None]
        if head_zero:
            keep = torch.ones(NH, 1, 1)
            for (hl, hh) in head_zero:
                if hl == l: keep[hh] = 0
            z = z * keep
        x = x + z.transpose(1, 2).reshape(B, T, D) @ b.attn.c_proj.weight + b.attn.c_proj.bias
        xc, s = ln_parts(x)
        if fz and freeze_ln: s = frozen["s2"][l]
        n = xc / s
        out = mlp_fn(l, n, x) if mlp_fn else true_mlp(l, n)
        x = x + out
    xc, s = ln_parts(x)
    if frozen is not None and freeze_ln: s = frozen["sf"]
    return (xc / s * LNF.weight + LNF.bias) @ WTE.T

def clean_cache():
    """Clean-run attention patterns, LN scales, normalized MLP inputs and true MLP outputs."""
    c = {"pat": {}, "s1": {}, "s2": {}, "n": {}, "mlp": {}}
    x = embed(); mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for l, b in enumerate(BLK):
        xc, s = ln_parts(x); c["s1"][l] = s
        h = xc / s * b.ln_1.weight + b.ln_1.bias
        q, k, v = (h @ b.attn.c_attn.weight + b.attn.c_attn.bias).split(D, -1)
        q, k, v = [t.view(1, T, NH, DH).transpose(1, 2) for t in (q, k, v)]
        pat = ((q @ k.transpose(-1, -2)) / DH ** 0.5).masked_fill(~mask, float("-inf")).softmax(-1); c["pat"][l] = pat
        x = x + (pat @ v).transpose(1, 2).reshape(1, T, D) @ b.attn.c_proj.weight + b.attn.c_proj.bias
        xc, s = ln_parts(x); c["s2"][l] = s; n = xc / s; c["n"][l] = n
        o = true_mlp(l, n); c["mlp"][l] = o; x = x + o
    c["sf"] = ln_parts(x)[1]; c["logits"] = forward(embed())
    return c

def target(logits):
    """Graph target: ' ball' logit minus the mean logit (circuit-tracer convention), last position."""
    z = logits[:, -1]; return z[:, BALL] - z.mean(-1)

def pball(logits): return logits[:, -1].softmax(-1)[:, BALL]

_TC = {}
def tc(l):
    if l not in _TC:
        import os; sd = tc_load.load(0 if os.environ.get("TC_DEBUG") else l)["state_dict"]
        _TC[l] = {k: v.float() for k, v in sd.items()}
    return _TC[l]

def encode(l, n, sub_b_dec=True):
    t = tc(l)
    return F.relu(((n - t["b_dec"]) if sub_b_dec else n) @ t["W_enc"] + t["b_enc"])

def decode(l, f): t = tc(l); return f @ t["W_dec"] + t["b_dec_out"]
