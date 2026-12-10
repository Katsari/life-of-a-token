import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.set_grad_enabled(False)
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
ids = tok("The hedgehog curled up into a", return_tensors="pt").input_ids; B = tok.encode(" ball")[0]
def run(pos):
    def f(mod, a):
        x = a[0].clone(); x[:, pos, 640:704] = 0; return (x,)
    h = m.transformer.h[0].attn.c_proj.register_forward_pre_hook(f); p = m(ids).logits[0, -1].softmax(-1)[B].item(); h.remove(); return round(p, 4)
print("block 1 head 11 off at one position:", {tok.decode([ids[0, q]]): run([q]) for q in range(7)})
