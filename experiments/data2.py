import json, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
ids = tok("The hedgehog curled up into a", return_tensors="pt").input_ids; last=ids.shape[1]-1
attn_out={}
for i,b in enumerate(m.transformer.h):
    b.attn.register_forward_hook(lambda mod,inp,out,i=i: attn_out.__setitem__(i, out[0][0].clone()))
lnf_in=[]; m.transformer.ln_f.register_forward_hook(lambda mod,inp,out: lnf_in.append(inp[0][0].clone()))
with torch.no_grad(): out=m(ids, output_hidden_states=True)
H=[out.hidden_states[i][0] for i in range(12)]+[lnf_in[0]]
D=json.load(open("gpt2_data.json"))
D["mid"]=[[round(z,3) for z in (H[l][last]+attn_out[l][last]).tolist()] for l in range(12)]
D["norms_all"]=[[round(H[l][p].norm().item(),1) for p in range(ids.shape[1])] for l in range(13)]
D["attn_norm"]=[round(attn_out[l][last].norm().item(),2) for l in range(12)]
D["mlp_norm"]=[round((H[l+1][last]-H[l][last]-attn_out[l][last]).norm().item(),2) for l in range(12)]
D["rest_prob"]=round(1-sum(p for _,p in D["final_top"]),4)
json.dump(D,open("gpt2_data.json","w"))
print(D["norms_all"][6], D["norms_all"][12]); print("attn",D["attn_norm"]); print("mlp",D["mlp_norm"]); print("rest",D["rest_prob"])
