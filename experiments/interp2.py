import json, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.set_grad_enabled(False)
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
def top(s, l=None, hh=None, k=5):
    h = None
    if l is not None:
        h = m.transformer.h[l].attn.c_proj.register_forward_pre_hook(lambda mod, a: (a[0].clone().index_fill_(-1, torch.arange(hh*64, (hh+1)*64), 0.0),))
    o = m(tok(s, return_tensors="pt").input_ids, output_attentions=True)
    if h: h.remove()
    p = o.logits[0, -1].softmax(-1); t = p.topk(k)
    return [(tok.decode([i]), round(v.item(), 3)) for v, i in zip(t.values, t.indices)], o
for s in ["The hedgehog curled up into a", "The cat sat on the", "Once upon a"]:
    base, o = top(s); abl, _ = top(s, 0, 10)
    print(repr(s), "\n  normal :", base, "\n  no 1/11:", abl)
_, o = top("The hedgehog curled up into a")
print("block 1 head 11 attention from each token (rows=query):")
for q in range(7): print([round(x, 2) for x in o.attentions[0][0, 10, q, :q+1].tolist()])
