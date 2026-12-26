from gpt2_common import CLEAN_PROMPT, encode, load_gpt2, p_ball

tok, m, B = load_gpt2()
ids = encode(tok, CLEAN_PROMPT)
def run(pos):
    def f(mod, a):
        x = a[0].clone(); x[:, pos, 640:704] = 0; return (x,)
    h = m.transformer.h[0].attn.c_proj.register_forward_pre_hook(f); p = p_ball(m(ids).logits, B); h.remove(); return round(p, 4)
print("block 1 head 11 off at one position:", {tok.decode([ids[0, q]]): run([q]) for q in range(7)})
