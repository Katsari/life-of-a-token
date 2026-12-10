import json, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
S = "The hedgehog curled up into a"
ids = tok(S, return_tensors="pt").input_ids
T = ids.shape[1]; last = T-1
acts = {}
hooks = []
for i,b in enumerate(m.transformer.h):
    hooks.append(b.mlp.c_fc.register_forward_hook(lambda mod,inp,out,i=i: acts.__setitem__(i, out[0,last].clone())))
lnf_in=[]
hooks.append(m.transformer.ln_f.register_forward_hook(lambda mod,inp,out: lnf_in.append(inp[0])))
with torch.no_grad():
    out = m(ids, output_hidden_states=True, output_attentions=True)
H = out.hidden_states  # 13 x [1,T,768]; H[12] is after ln_f in HF
W = m.lm_head.weight; lnf = m.transformer.ln_f
ball = tok.encode(" ball")[0]
def lens(v):
    p = (lnf(v) @ W.T).softmax(-1)
    top = p.topk(5)
    return [(tok.decode([i]), round(x.item(),4)) for x,i in zip(top.values, top.indices)], p[ball].item(), int((p > p[ball]).sum())+1
D = {"sentence": S, "tokens": [tok.decode([i]) for i in ids[0]], "ids": ids[0].tolist()}
# residual before ln_f at each layer: HF hidden_states[-1] has ln_f applied, recompute raw
raw = [H[i][0,last] for i in range(12)]
# raw output of block 12 = input of ln_f; get via hook-free recompute
with torch.no_grad():
    raws=[H[i][0,last].clone() for i in range(12)] + [lnf_in[0][0,last].clone()]
    layers=[]
    for i,v in enumerate(raws):
        top,pb,rk = lens(v)
        layers.append({"layer": i, "norm": round(v.norm().item(),2), "top": top, "p_ball": pb, "rank_ball": rk,
                       "vec": [round(z,3) for z in v.tolist()]})
    D["layers"]=layers
    D["final_top"] = [(tok.decode([i]), round(x.item(),4)) for x,i in zip(*[t for t in out.logits[0,-1].softmax(-1).topk(12)])]
    # attention: per layer per head from last token to every position
    D["attn"] = [[[round(a,4) for a in out.attentions[l][0,h,last].tolist()] for h in range(12)] for l in range(12)]
    # hog -> hedge attention per layer (max head)
    D["hog_to_hedge"] = [max((out.attentions[l][0,h,2,1].item(),h) for h in range(12)) for l in range(12)]
    # MLP neurons active (gelu>0 approx: preact>0) for last token
    D["mlp_active"] = [int((acts[i]>0).sum()) for i in range(12)]
    D["mlp_neurons"]=3072
    D["emb_tok"] = [round(z,3) for z in m.transformer.wte.weight[ids[0,last]].tolist()]
    D["emb_pos"] = [round(z,3) for z in m.transformer.wpe.weight[last].tolist()]
    print("check ln_f match", torch.allclose(lnf(raws[-1]), H[12][0,last], atol=1e-3))
    D["norm_pos0_last_layer"] = round(raws[-1].norm().item(),2)
json.dump(D, open("gpt2_data.json","w"))
print(D["tokens"], D["ids"])
for L in D["layers"]: print(L["layer"], L["norm"], L["top"][:3], round(L["p_ball"],4), L["rank_ball"])
print("final", D["final_top"])
print("mlp active", D["mlp_active"])
print("hog->hedge", D["hog_to_hedge"])
import numpy as np
A=np.array(D["attn"])
print("mean attn per layer (over heads) from ' a':")
for l in range(12): print(l, np.round(A[l].mean(0),2))
