"""Load Dunefsky et al. GPT-2 small transcoders (pchlenski/gpt2-transcoders) without sae_training.
The pickle references sae_training.config.LanguageModelSAERunnerConfig only; map it to a stub."""
import pickle, torch, types
from huggingface_hub import hf_hub_download
REPO = "pchlenski/gpt2-transcoders"
class _Cfg:
    def __setstate__(self, s): self.__dict__.update(s)
class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith("sae_training"): return _Cfg
        return super().find_class(mod, name)
_pm = types.SimpleNamespace(Unpickler=_U, load=pickle.load, __name__="pickle_stub")
def load(layer):
    p = hf_hub_download(REPO, f"final_sparse_autoencoder_gpt2-small_blocks.{layer}.ln2.hook_normalized_24576.pt")
    d = torch.load(p, map_location="cpu", pickle_module=_pm, weights_only=False)
    return d
if __name__ == "__main__":
    import sys
    for l in map(int, sys.argv[1:] or range(12)):
        d = load(l); cfg = d["cfg"].__dict__
        print(l, {k: v for k, v in cfg.items() if k in ("hook_point", "out_hook_point", "d_in", "d_out", "d_sae", "is_transcoder", "l1_coefficient", "lr")}, flush=True)
        for k, v in d["state_dict"].items(): print("  ", k, tuple(v.shape))
