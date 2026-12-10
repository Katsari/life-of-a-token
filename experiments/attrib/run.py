"""Attribution graph for ' ball' in "The hedgehog curled up into a", plus faithfulness checks.
Stages: recon -> graph -> validate -> heads -> export. Run: python3 -u run.py [stage ...]"""
import json, os, sys, time, math, torch, numpy as np
from core import *

HERE = os.path.dirname(os.path.abspath(__file__))
K_NODES = 130          # nodes kept after pruning (features + errors + embeddings), logit added on top
N_VALID = 30           # nodes tested by real-model ablation
EDGE_COVER = 0.90      # keep edges covering this share of influence-weighted edge mass
RES = {}               # numbers for README / graph.json
def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def pearson(a, b): a, b = np.asarray(a, float), np.asarray(b, float); return float(np.corrcoef(a, b)[0, 1])
def spearman(a, b):
    r = lambda x: np.argsort(np.argsort(x)); return pearson(r(np.asarray(a)), r(np.asarray(b)))

torch.set_grad_enabled(False)
say("clean cache"); C = clean_cache()
P0, TGT0 = pball(C["logits"]).item(), target(C["logits"]).item()
say(f"P(ball)={P0:.4f} target(logit-mean)={TGT0:.3f} raw ball logit={C['logits'][0,-1,BALL].item():.3f}")
RES.update(p_clean=P0, target_clean=TGT0, target_def="logit(' ball') - mean logit over vocab, last position")

# ---------- transcoder activations on the clean run ----------
say("loading transcoders + encoding")
ACT, TCOUT, ERR = {}, {}, {}
for l in range(12):
    n = C["n"][l][0]; f = encode(l, n); ACT[l] = f; TCOUT[l] = decode(l, f); ERR[l] = C["mlp"][l][0] - TCOUT[l]
ERRS = torch.stack([ERR[l] for l in range(12)])     # [12,T,D]

# ---------- stage 1: reconstruction ----------
def recon():
    rows = []
    for l in range(12):
        y = C["mlp"][l][0]; y = y - y.mean(-1, keepdim=True)      # TL hook_mlp_out convention
        out = {}
        for sub in (True, False):
            r = decode(l, encode(l, C["n"][l][0], sub)); r = r - r.mean(-1, keepdim=True)
            se = ((r - y) ** 2).sum(-1)
            out[sub] = dict(
                fvu=float(se.sum() / ((y - y.mean(0)) ** 2).sum()),
                fvu_no0=float(se[1:].sum() / ((y[1:] - y[1:].mean(0)) ** 2).sum()),
                nmse=[round(float(v), 3) for v in se / (y ** 2).sum(-1)],
                cos=[round(float(v), 3) for v in torch.nn.functional.cosine_similarity(r, y, dim=-1)])
        l0 = [int(v) for v in (ACT[l] > 0).sum(-1)]
        rows.append(dict(layer=l, fvu=out[True]["fvu"], fvu_no_pos0=out[True]["fvu_no0"], nmse_per_pos=out[True]["nmse"],
                         cos_per_pos=out[True]["cos"], fvu_without_b_dec_sub=out[False]["fvu"], l0_per_pos=l0))
        say(f"L{l} FVU={out[True]['fvu']:.3f} (no pos0 {out[True]['fvu_no0']:.3f}; w/o b_dec sub {out[False]['fvu']:.3f}) "
            f"nmse/pos={out[True]['nmse']} L0={l0}")
    # whole-model replacement in the REAL model (live attention, live LN)
    def tc_mlp(keep_err, layers=range(12)):
        def fn(l, n, x):
            if l not in layers: return true_mlp(l, n)
            o = decode(l, encode(l, n)); return o + (true_mlp(l, n) - o) if keep_err else o
        return fn
    lg = forward(embed(), mlp_fn=tc_mlp(False)); p_drop = pball(lg).item()
    top = lg[0, -1].softmax(-1).topk(5)
    lk = forward(embed(), mlp_fn=tc_mlp(True)); p_keep = pball(lk).item()
    per_layer = [round(pball(forward(embed(), mlp_fn=tc_mlp(False, [l]))).item(), 4) for l in range(12)]
    say(f"all MLPs -> transcoders: P(ball) error dropped={p_drop:.4f} kept={p_keep:.4f}; top5 dropped "
        f"{[(tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(top.values, top.indices)]}")
    say(f"one layer at a time (error dropped): {per_layer}")
    RES["recon"] = dict(per_layer=rows, p_all_tc_error_dropped=p_drop, p_all_tc_error_kept=p_keep,
                        top5_error_dropped=[(tok.decode([int(i)]), round(float(v), 4)) for v, i in zip(top.values, top.indices)],
                        p_one_layer_tc_error_dropped=per_layer,
                        mean_fvu=float(np.mean([r["fvu"] for r in rows])), mean_fvu_no_pos0=float(np.mean([r["fvu_no_pos0"] for r in rows])))

# ---------- node bookkeeping ----------
POS, FID, VAL = {}, {}, {}
for l in range(12):
    nz = ACT[l].nonzero(); POS[l], FID[l] = nz[:, 0], nz[:, 1]; VAL[l] = ACT[l][POS[l], FID[l]]
NS = [len(VAL[l]) for l in range(12)]; NF = sum(NS); OFF = np.cumsum([0] + NS)
NE, NX = 12 * T, T; N = NF + NE + NX                  # sources: features, errors (l,p), embeddings (p)
SUB = {l: dict(We=tc(l)["W_enc"][:, FID[l]], be=tc(l)["b_enc"][FID[l]], Wd=tc(l)["W_dec"][FID[l]],
               M=torch.nn.functional.one_hot(POS[l], T).T.float()) for l in range(12)}
def node_info(i):
    if i < NF:
        l = int(np.searchsorted(OFF, i, side="right") - 1); j = i - OFF[l]
        return dict(kind="feature", layer=l, position=int(POS[l][j]), feature=int(FID[l][j]), activation=float(VAL[l][j]))
    if i < NF + NE:
        l, p = divmod(i - NF, T); return dict(kind="error", layer=l, position=p, feature=None, activation=float(ERRS[l, p].norm()))
    p = i - NF - NE; return dict(kind="embedding", layer=-1, position=p, feature=None, activation=float(embed()[0, p].norm()))
def node_id(info):
    k = info["kind"]
    return (f"F{info['layer']}.{info['feature']}@{info['position']}" if k == "feature" else
            f"E{info['layer']}@{info['position']}" if k == "error" else f"X@{info['position']}")

def leaf_forward(B, live=False, gate=False, pat_gate=False):
    """Local replacement model: transcoders replace MLPs, attention patterns and LN scales frozen
    at clean values, error terms added as constants. Leaves: embeddings X0, feature activations A,
    errors E. live=False: features are fixed (direct effects). live=True: features respond to their
    inputs with ReLU slope 1 (total linear effects)."""
    X0 = embed().expand(B, T, D).clone().requires_grad_()
    A = [VAL[l][None].expand(B, -1).clone().requires_grad_() for l in range(12)]
    E = ERRS[None].expand(B, -1, -1, -1).clone().requires_grad_()
    G = torch.ones(12, NH, T, requires_grad=True) if gate else None
    PG = torch.ones(12, NH, T, T, requires_grad=True) if pat_gate else None
    pre = {}
    def mlp_fn(l, n, x):
        s = SUB[l]; pa = ((n - tc(l)["b_dec"]) @ s["We"])[:, POS[l], torch.arange(NS[l])] + s["be"]
        pre[l] = pa
        a = A[l] + (pa - pa.detach()) if live else A[l]
        return (a[:, None, :] * s["M"][None]) @ s["Wd"] + tc(l)["b_dec_out"] + E[:, l]
    fr = C if PG is None else dict(C, pat={l: C["pat"][l] * PG[l][None] for l in range(12)})
    logits = forward(X0, frozen=fr, mlp_fn=mlp_fn, head_gate=G)
    return dict(X0=X0, A=A, E=E, G=G, PG=PG, pre=pre, logits=logits)

# ---------- stage 2: graph ----------
def graph():
    with torch.enable_grad():
        o = leaf_forward(1)
        say(f"replacement model reproduces clean: target {target(o['logits']).item():.4f} vs {TGT0:.4f}; NF={NF} features "
            f"(per layer {NS}), N sources={N}")
        # adjacency: rows = targets (NF feature pre-activations, then logit), cols = sources
        R = NF + 1; ADJ = torch.zeros(R, N); TV = torch.zeros(R); BS = 256
        for c0 in range(0, R, BS):
            idx = torch.arange(c0, min(R, c0 + BS)); B = len(idx)
            o = leaf_forward(B)
            tv = torch.cat([o["pre"][l] for l in range(12)] + [target(o["logits"])[:, None]], 1)
            sel = tv[torch.arange(B), idx]; TV[idx] = sel.detach()
            g = torch.autograd.grad(sel.sum(), [o["X0"], *o["A"], o["E"]], allow_unused=True)
            gx, ga, ge = g[0], g[1:13], g[13]
            cols = [(ga[l] * o["A"][l]).detach() if ga[l] is not None else torch.zeros(B, NS[l]) for l in range(12)]
            cols += [(ge * o["E"]).sum(-1).reshape(B, NE).detach(), (gx * o["X0"]).sum(-1).detach()]
            ADJ[idx] = torch.cat(cols, 1)
            say(f"  rows {c0}..{c0 + B - 1} / {R}")
        # total linear effects on the target (features respond through ReLU slope 1)
        o = leaf_forward(1, live=True)
        g = torch.autograd.grad(target(o["logits"]).sum(), [o["X0"], *o["A"], o["E"]])
        TE = torch.cat([(g[1 + l] * o["A"][l]).detach()[0] for l in range(12)] +
                       [(g[13] * o["E"]).sum(-1).reshape(NE).detach(), (g[0] * o["X0"]).sum(-1).detach()[0]])
    logit_row = ADJ[-1]
    gap = TGT0 - logit_row.sum().item()
    feat_gaps = (TV[:-1] - ADJ[:-1].sum(1))
    say(f"completeness: target {TGT0:.3f}, sum of direct attributions {logit_row.sum().item():.3f}, gap {gap:.3f} (biases)")
    # influence (circuit-tracer style): row-normalised |A|, summed over all path lengths
    Ab = ADJ[:-1].abs(); Ab = Ab / Ab.sum(1, keepdim=True).clamp(min=1e-9)
    Asq = torch.zeros(N, N); Asq[:NF] = Ab
    r = logit_row.abs() / logit_row.abs().sum(); infl = r.clone(); v = r.clone()
    for _ in range(14): v = v @ Asq; infl += v
    kinds = np.array(["feature"] * NF + ["error"] * NE + ["embedding"] * NX)
    share = lambda w, k: float(w[torch.from_numpy(kinds == k)].sum() / w.sum())
    # error share: by influence, and by |direct effect| on the logit
    RES["attribution_shares"] = dict(
        influence_share={k: share(infl, k) for k in ("feature", "error", "embedding")},
        direct_logit_abs_share={k: share(logit_row.abs(), k) for k in ("feature", "error", "embedding")},
        direct_logit_signed_sum={k: float(logit_row[torch.from_numpy(kinds == k)].sum()) for k in ("feature", "error", "embedding")},
        total_effect_signed_sum={k: float(TE[torch.from_numpy(kinds == k)].sum()) for k in ("feature", "error", "embedding")})
    RES["completeness"] = dict(target=TGT0, sum_direct=float(logit_row.sum()), gap_bias=gap,
                               feature_preact_gap_median_abs=float(feat_gaps.abs().median()),
                               feature_preact_median_abs=float(TV[:-1].abs().median()))
    say("shares", json.dumps(RES["attribution_shares"], indent=None))
    torch.save(dict(ADJ=ADJ, TV=TV, TE=TE, infl=infl), os.path.join(HERE, "graph_raw.pt"))

def load_raw(): return torch.load(os.path.join(HERE, "graph_raw.pt"))

# ---------- stage 3: validation in the REAL model ----------
def validate():
    raw = load_raw(); ADJ, TE, infl = raw["ADJ"], raw["TE"], raw["infl"]
    cand = [i for i in torch.argsort(-infl).tolist() if i < NF + NE][:N_VALID]
    infos = [node_info(i) for i in cand]
    def vec(i, info):
        l, p = info["layer"], info["position"]
        return ERRS[l, p] if info["kind"] == "error" else info["activation"] * tc(l)["W_dec"][info["feature"]]
    B = len(cand); vs = torch.stack([vec(i, f) for i, f in zip(cand, infos)])
    Ls = torch.tensor([f["layer"] for f in infos]); Ps = torch.tensor([f["position"] for f in infos])
    def real_fn(l, n, x):
        o = true_mlp(l, n).clone(); sel = (Ls == l).nonzero()[:, 0]
        o[sel, Ps[sel]] -= vs[sel]; return o
    lg = forward(embed().expand(B, T, D), mlp_fn=real_fn)
    meas_t, meas_p = (target(lg) - TGT0).tolist(), (pball(lg) - P0).tolist()
    # nonlinear local replacement model: frozen attention/LN, full transcoder re-encoded, errors fixed
    def rep_fn(l, n, x):
        f = encode(l, n); sel = (Ls == l).nonzero()[:, 0]
        o = decode(l, f) + ERRS[l][None]
        o[sel, Ps[sel]] -= vs[sel]; return o
    lr = forward(embed().expand(B, T, D), frozen=C, mlp_fn=rep_fn)
    rep_t, rep_p = (target(lr) - TGT0).tolist(), (pball(lr) - P0).tolist()
    sig = lambda zz: 1 / (1 + math.exp(-zz)); lo = math.log(P0 / (1 - P0))
    val = []
    for k, (i, f) in enumerate(zip(cand, infos)):
        pl = -float(TE[i]); pdir = -float(ADJ[-1, i])
        val.append(dict(node=node_id(f), kind=f["kind"], influence=float(infl[i]),
                        pred_dtarget_linear_total=pl, pred_dtarget_direct=pdir, pred_dP=sig(lo + pl) - P0,
                        replacement_dtarget=rep_t[k], replacement_dP=rep_p[k],
                        measured_dtarget=meas_t[k], measured_dP=meas_p[k]))
    a = lambda key: [v[key] for v in val]
    st = dict(n=len(val),
              pearson_dtarget_linear_vs_real=pearson(a("pred_dtarget_linear_total"), a("measured_dtarget")),
              spearman_dtarget_linear_vs_real=spearman(a("pred_dtarget_linear_total"), a("measured_dtarget")),
              pearson_dP_linear_vs_real=pearson(a("pred_dP"), a("measured_dP")),
              spearman_dP_linear_vs_real=spearman(a("pred_dP"), a("measured_dP")),
              pearson_dtarget_direct_vs_real=pearson(a("pred_dtarget_direct"), a("measured_dtarget")),
              pearson_dtarget_linear_vs_replacement=pearson(a("pred_dtarget_linear_total"), a("replacement_dtarget")),
              pearson_dtarget_replacement_vs_real=pearson(a("replacement_dtarget"), a("measured_dtarget")),
              sign_agreement=float(np.mean(np.sign(a("pred_dtarget_linear_total")) == np.sign(a("measured_dtarget")))))
    feats = [v for v in val if v["kind"] == "feature"]
    if len(feats) > 3:
        st["pearson_dtarget_linear_vs_real_features_only"] = pearson([v["pred_dtarget_linear_total"] for v in feats], [v["measured_dtarget"] for v in feats])
        st["n_features"] = len(feats)
    RES["validation_stats"] = st; RES["validation"] = val
    say("validation:", json.dumps(st))
    for v in val:
        say(f"  {v['node']:>16} infl={v['influence']:.3f} pred dT={v['pred_dtarget_linear_total']:+.3f} (direct {v['pred_dtarget_direct']:+.3f}) "
            f"repl dT={v['replacement_dtarget']:+.3f} real dT={v['measured_dtarget']:+.3f} | pred dP={v['pred_dP']:+.4f} real dP={v['measured_dP']:+.4f}")

# ---------- stage 4: heads and the ' curled' -> ' a' route ----------
def heads():
    with torch.enable_grad():
        o = leaf_forward(1, live=True, gate=True, pat_gate=True)
        gG, gP = torch.autograd.grad(target(o["logits"]).sum(), [o["G"], o["PG"]])
    head_te = gG.sum(-1)                          # [12,12] linear total effect of each head's output
    route = gP                                    # [12,12,Tq,Tk] effect of moving info k->q
    # real zero-ablation of each head (all positions), in batches
    real = torch.zeros(12, NH)
    for l in range(12):
        for h in range(NH): real[l, h] = target(forward(embed(), head_zero=[(l, h)])).item() - TGT0
    RES["heads"] = dict(pearson_gate_vs_real_ablation=pearson(-head_te.flatten(), real.flatten()),
                        spearman_gate_vs_real_ablation=spearman(-head_te.flatten(), real.flatten()))
    order = torch.argsort(head_te.flatten().abs(), descending=True)[:10].tolist()
    RES["heads"]["top_by_graph"] = [dict(head=f"L{i // 12}H{i % 12}", graph_effect=float(head_te.flatten()[i]),
                                         real_ablation_dtarget=float(real.flatten()[i])) for i in order]
    say("head gate vs real ablation:", RES["heads"]["pearson_gate_vs_real_ablation"], RES["heads"]["spearman_gate_vs_real_ablation"])
    for r in RES["heads"]["top_by_graph"]: say("  ", r)
    # mechanism test: zero the head in the real model with attention patterns and/or LN scales frozen at clean values
    mech = {}
    for (l, h) in [(0, 10), (0, 7), (2, 5), (3, 9)]:
        d = {}
        for name, kw in [("live", {}), ("patterns_frozen", dict(frozen=C, freeze_ln=False)),
                         ("ln_frozen", dict(frozen=C, freeze_pat=False)), ("both_frozen", dict(frozen=C))]:
            lg = forward(embed(), head_zero=[(l, h)], **kw); d[name] = dict(P=pball(lg).item(), dtarget=target(lg).item() - TGT0)
        d["graph_effect"] = float(head_te[l, h]); d["graph_route_from_pos"] = {TOKS[k]: float(route[l, h, :, k].sum()) for k in range(T)}
        d["graph_effect_by_query_pos"] = {TOKS[q]: float(gG[l, h, q]) for q in range(T)}
        mech[f"L{l}H{h}"] = d; say(f"L{l}H{h}", json.dumps(d))
    RES["head_mechanism"] = mech
    # which heads move information out of ' curled' (pos 3), by destination
    rc = route[:, :, :, 3]
    RES["curled_routes"] = {f"to {TOKS[q]!r}": sorted([dict(head=f"L{l}H{h}", effect=float(rc[l, h, q]))
                            for l in range(12) for h in range(NH)], key=lambda r: -abs(r["effect"]))[:6] for q in range(3, T)}
    RES["curled_routes_total_by_dest"] = {TOKS[q]: float(rc[:, :, q].sum()) for q in range(3, T)}
    say("curled routes", json.dumps(RES["curled_routes_total_by_dest"]))
    for k, v in RES["curled_routes"].items(): say("  ", k, v[:4])
    # direct copy of the head's own value? split route of L0H10 into destinations
    torch.save(dict(head_te=head_te, route=route, real=real), os.path.join(HERE, "heads_raw.pt"))

# ---------- stage 5: prune + labels + export ----------
def label(layer, idx):
    import urllib.request
    url = f"https://www.neuronpedia.org/api/feature/gpt2-small/{layer}-tres-dc/{idx}"
    for _ in range(3):
        try:
            r = json.load(urllib.request.urlopen(url, timeout=30)); ex = r.get("explanations") or []
            acts = r.get("activations") or []
            top = dict(tokens=acts[0]["tokens"], maxValue=acts[0]["maxValue"], idx=acts[0]["maxValueTokenIndex"]) if acts else None
            return dict(label=ex[0]["description"].strip() if ex else None, top=top)
        except Exception: time.sleep(2)
    return dict(label=None, top=None)

def export():
    raw = load_raw(); ADJ, TE, infl = raw["ADJ"], raw["TE"], raw["infl"]
    keep = torch.argsort(-infl)[:K_NODES].tolist()
    infos = {i: node_info(i) for i in keep}
    lab_path = os.path.join(HERE, "labels.json"); labs = json.load(open(lab_path)) if os.path.exists(lab_path) else {}
    from concurrent.futures import ThreadPoolExecutor
    todo = [(f["layer"], f["feature"]) for f in infos.values() if f["kind"] == "feature" and f"{f['layer']}-{f['feature']}" not in labs]
    say(f"fetching {len(todo)} Neuronpedia labels")
    with ThreadPoolExecutor(8) as ex:
        for (l, j), r in zip(todo, ex.map(lambda t: label(*t), todo)): labs[f"{l}-{j}"] = r
    json.dump(labs, open(lab_path, "w"), indent=1)
    say(f"labels found: {sum(1 for v in labs.values() if v['label'])}/{len(labs)}")
    # index check: re-run our transcoder on Neuronpedia's top example for a few features
    checks = []
    for i in keep:
        f = infos[i]
        if f["kind"] != "feature": continue
        top = labs[f"{f['layer']}-{f['feature']}"]["top"]
        if not top or len(checks) >= 6: continue
        toks = top["tokens"]; bos = toks[0] == "<|endoftext|>"
        ids = tok.encode("".join(toks[1:] if bos else toks)); ids = ([50256] if bos else []) + ids
        if len(ids) != len(toks): continue
        ids = torch.tensor(ids); Tn = len(ids)
        x = (WTE[ids] + WPE[torch.arange(Tn)])[None]
        import core; old = core.T; core.T = Tn
        got = {}
        def grab(l, n, xx):
            if l == f["layer"]: got["a"] = encode(l, n)[0, :, f["feature"]]
            return true_mlp(l, n)
        forward(x, mlp_fn=grab); core.T = old
        a = got["a"]; checks.append(dict(feature=f"{f['layer']}-{f['feature']}", np_max=top["maxValue"], np_idx=top["idx"],
                                         ours_at_idx=float(a[top["idx"]]), ours_argmax=int(a.argmax()), bos=bos))
    RES["label_index_check"] = checks; say("index check", checks)
    nodes = []
    for i in keep:
        f = infos[i]; lb = labs.get(f"{f['layer']}-{f['feature']}", {}) if f["kind"] == "feature" else {}
        nodes.append(dict(id=node_id(f), kind=f["kind"], layer=f["layer"], position=f["position"], token=TOKS[f["position"]],
                          feature=f["feature"], activation=round(f["activation"], 4),
                          attribution=round(float(TE[i]), 4), direct_attribution=round(float(ADJ[-1, i]), 4),
                          influence=round(float(infl[i]), 5), label=lb.get("label")))
    nodes.append(dict(id="logit", kind="logit", layer=12, position=T - 1, token=TOKS[-1], feature=BALL,
                      activation=round(TGT0, 4), attribution=round(TGT0, 4), direct_attribution=None, influence=1.0, label="' ball' logit minus mean logit"))
    # edges among kept nodes; score = |w| / (row abs sum) * influence(target); keep EDGE_COVER of the mass
    kt = torch.tensor(keep); rows = [(i, i) for i in keep if i < NF] + [(NF, "logit")]
    cand = []
    for r, tid in rows:
        row = ADJ[r]; tot = row.abs().sum().item(); ti = 1.0 if tid == "logit" else float(infl[r])
        for s in kt.tolist():
            w = float(row[s])
            if w != 0: cand.append((abs(w) / tot * ti, s, tid, w))
    cand.sort(key=lambda t: -t[0]); mass = sum(c[0] for c in cand); acc = 0; edges = []
    for sc, s, tid, w in cand:
        if acc >= EDGE_COVER * mass: break
        acc += sc; edges.append(dict(source=node_id(infos[s]), target="logit" if tid == "logit" else node_id(infos[tid]), weight=round(w, 4)))
    say(f"kept {len(nodes)} nodes, {len(edges)} edges (of {len(cand)} candidate edges among kept nodes)")
    RES["pruning"] = dict(nodes_kept=len(nodes), edges_kept=len(edges), candidate_edges=len(cand), edge_cover=EDGE_COVER,
                          influence_covered_by_kept=float(infl[kt].sum() / infl.sum()),
                          kept_by_kind={k: sum(1 for n in nodes if n["kind"] == k) for k in ("feature", "error", "embedding", "logit")})
    prev = json.load(open(os.path.join(HERE, "results.json"))) if os.path.exists(os.path.join(HERE, "results.json")) else {}
    val = RES.get("validation") or prev.get("validation", [])
    g = dict(prompt=CLEAN, tokens=TOKS, target=RES["target_def"], p_ball=P0, target_value=TGT0,
             method="per-layer transcoders (pchlenski/gpt2-transcoders), attention patterns + LayerNorm scales frozen, errors as nodes, gradient x activation",
             nodes=nodes, edges=edges,
             validation=[dict(node=v["node"], predicted_dP=round(v["pred_dP"], 5), measured_dP=round(v["measured_dP"], 5),
                              predicted_dtarget=round(v["pred_dtarget_linear_total"], 4), measured_dtarget=round(v["measured_dtarget"], 4),
                              replacement_dtarget=round(v["replacement_dtarget"], 4)) for v in val])
    json.dump(g, open(os.path.join(HERE, "graph.json"), "w"), indent=1)

if __name__ == "__main__":
    stages = sys.argv[1:] or ["recon", "graph", "validate", "heads", "export"]
    rp = os.path.join(HERE, "results.json")
    if os.path.exists(rp): RES = {**json.load(open(rp)), **RES}
    for s in stages:
        say("=== stage", s); globals()[s]()
        json.dump(RES, open(rp, "w"), indent=1)
    say("done")
