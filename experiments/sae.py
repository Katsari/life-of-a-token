import json, os, sys, time, torch, urllib.request
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from gpt2_common import CLEAN_PROMPT, encode, load_gpt2, read_json, write_json

tok, m, _ = load_gpt2()
S = CLEAN_PROMPT; ids = encode(tok, S)
fin = []; m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: fin.append(a[0].clone()))
o = m(ids, output_hidden_states=True)
resid = {f"blocks.{l}.hook_resid_pre": o.hidden_states[l][0] for l in range(12)}
resid["blocks.11.hook_resid_post"] = fin[0][0]
REPO = "jbloom/GPT2-Small-SAEs-Reformatted"
def label(layer_id, idx):
    for _ in range(3):
        try:
            r = json.load(urllib.request.urlopen(f"https://www.neuronpedia.org/api/feature/gpt2-small/{layer_id}-res-jb/{idx}", timeout=30))
            ex = r.get("explanations") or []
            return ex[0]["description"] if ex else None
        except Exception as e: time.sleep(2)
    return None
out = {}
for hook in sys.argv[1:]:
    t0 = time.time()
    w = load_file(hf_hub_download(REPO, f"{hook}/sae_weights.safetensors"))
    cfg = read_json(hf_hub_download(REPO, f"{hook}/cfg.json"))
    W_enc, b_enc, W_dec, b_dec = w["W_enc"], w["b_enc"], w["W_dec"], w["b_dec"]
    x = resid[hook]
    res = {}
    for name, xx in [("raw", x), ("centered", x - x.mean(-1, keepdim=True))]:
        f = torch.relu((xx - b_dec) @ W_enc + b_enc); rec = f @ W_dec + b_dec
        fvu = ((rec - xx) ** 2).sum(-1) / ((xx - xx.mean(0)) ** 2).sum(-1).clamp(min=1e-6)
        cos = torch.nn.functional.cosine_similarity(rec, xx, dim=-1)
        res[name] = (f, cos)
        print(hook, name, "cos per pos", [round(c, 3) for c in cos.tolist()], "L0 last", int((f[-1] > 0).sum()))
    best = max(res, key=lambda k: res[k][1][1:].mean().item())
    f = res[best][0]
    layer_id = 12 if "post" in hook else int(hook.split(".")[1])
    entry = {"input": best, "cos": [round(c, 3) for c in res[best][1].tolist()], "positions": {}}
    for p in [3, 6]:
        v, i = f[p].topk(6)
        entry["positions"][p] = [{"idx": int(j), "act": round(float(a), 2), "label": label(layer_id, int(j))} for a, j in zip(v, i) if a > 0]
        print("  pos", p, repr(tok.decode([ids[0, p]])), [(e["idx"], e["act"], e["label"]) for e in entry["positions"][p]])
    out[hook] = entry
    print("  took", round(time.time() - t0, 1), "s")
prev = read_json("sae.json") if os.path.exists("sae.json") else {}
prev.update(out); write_json("sae.json", prev, indent=1)
