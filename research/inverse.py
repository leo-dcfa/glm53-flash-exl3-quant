"""Inverse test: which objective was each quant of one layer's routed experts optimised for?

LDLQ makes a weight's error E small under one particular input statistic H (it minimises tr(E H E^T)). So we take
real inputs to layer L's experts and measure every quant's error under several candidate weightings of those inputs:
  shared    all tokens equally, the same set for every expert (stock exllamav3's one shared Hessian)
  routed    only the tokens the router sends to this expert, each counted once (a per-expert Hessian)
  routed_p  the same tokens weighted by routing probability p (exllamav3 -mae's per-expert Hessian)
  out_p2    the whole expert's output error (gate, up and down all quantised) on its routed tokens, weighted by p^2:
            what the layer's output actually sees
A quant built against weighting X should beat the others under X. Positive control: our -mae file must win on
routed_p and lose on shared. Then we see where Mia's file wins.
Every metric is computed per calibration source (stock bundled text; optional extra packed token files).
Usage, in the image: python inverse.py <fp8 dir> <layer> <out.pt> --cal name=path:rows ... name=quantdir ...
The first quant listed is the baseline the others are compared with.
"""
import sys, os, glob, torch
sys.path.insert(0, "/opt/exllamav3")
from safetensors import safe_open
from exllamav3 import Config, Model, Tokenizer
from exllamav3.conversion import calibration_data as cd
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.quant.exl3 import LinearEXL3

torch.set_grad_enabled(False)
src, L, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cals, quants, a = [], [], sys.argv[4:]
while a:
    if a[0] == "--cal": cals.append(a[1]); a = a[2:]
    else: quants.append(a[0].split("=", 1)); a = a[1:]
dev = torch.device("cuda:0")
N_SHARED = int(os.environ.get("INV_SHARED_TOKENS", 32768))
config = Config.from_directory(src); config.override_dynamic_seq_len(2048)
tok = Tokenizer.from_config(config); model = Model.from_config(config)

# ---- calibration rows: the bundled set (as get_default_calibration builds it), then any extra token files
rows, tags = cd.get_default_calibration({"cal_rows": 250, "cal_cols": 2048}, tok), []
tags = ["stock"] * len(rows)
for spec in cals:
    name, rest = spec.split("=", 1); path, n = rest.rsplit(":", 1)
    r = cd.get_file_calibration({"cal_data": path, "cal_rows": int(n), "cal_cols": 2048}, tok)
    rows += r; tags += [name] * len(r)
names = sorted(set(tags), key = tags.index)
print("rows:", {t: tags.count(t) for t in names}, "tokens:", sum(r.shape[-1] for r in rows), flush = True)

# ---- run the source model up to layer L; capture the expert input, the picks and their weights at layer L's router
cap, cur = {"z": [], "sel": [], "w": [], "src": []}, {"tag": 0}
def wrap(m):
    fn = m.routing_fn
    def captured(bsz, cfg, z, params, _fn = fn):
        sel, w = _fn(bsz, cfg, z, params)
        z2 = z.view(-1, z.shape[-1]); n = z2.shape[0]
        cap["z"].append(z2.half().cpu()); cap["sel"].append(sel.reshape(n, -1).short().cpu()); cap["w"].append(w.reshape(n, -1).float().cpu())
        cap["src"].append(torch.full((cap["z"][-1].shape[0],), cur["tag"], dtype = torch.uint8))
        return sel, w
    m.routing_fn = captured
target, moe = None, None
for i, mod in enumerate(model.modules):
    if mod.key.endswith(f"layers.{L}"): target = i
assert target is not None, f"no module for layer {L}"
def find(m):
    global moe
    if isinstance(m, BlockSparseMLP) and m.routing_gate is not None: moe = m
    for s in m.modules: find(s)

chunk_tokens = int(os.environ.get("COV_CHUNK_TOKENS", 500000))
chunks, c, t = [], [], 0
for i, r in enumerate(rows):
    if c and t + r.shape[-1] > chunk_tokens: chunks.append(c); c, t = [], 0
    c.append(i); t += r.shape[-1]
if c: chunks.append(c)
for ci, chunk in enumerate(chunks):
    params = [{} for _ in chunk]
    states = [model.prepare_inputs(rows[i], p) for i, p in zip(chunk, params)]
    for idx in range(target + 1):
        module = model.modules[idx]
        config.stc.begin_deferred_load(); module.load(dev if not module.caps.get("prefer_cpu") else "cpu"); config.stc.end_deferred_load()
        if idx == target and moe is None: find(module); wrap(moe)
        for b in range(len(states)):
            cur["tag"] = names.index(tags[chunk[b]]); params[b]["dev_cache"] = None
            s = module.prepare_for_device(states[b], params[b])
            states[b] = module.forward(s, params[b]).clone()
        module.unload(); torch.cuda.empty_cache()           # routing_fn is set in __init__, so the wrap survives
    del states
    print(f"chunk {ci + 1}/{len(chunks)} captured", flush = True)
E, K = moe.num_experts, moe.num_experts_per_tok
Z = torch.cat(cap["z"]); SEL = torch.cat(cap["sel"]).long(); W = torch.cat(cap["w"]); SRC = torch.cat(cap["src"]).long()
del cap, model; torch.cuda.empty_cache()
assert SEL.shape == (Z.shape[0], K), (SEL.shape, Z.shape)
print(f"captured {Z.shape[0]} tokens x {Z.shape[1]}, {E} experts, top-{K}; p mean {W.mean():.4f}", flush = True)
g = torch.Generator().manual_seed(0)
shared = {s: (lambda ix: ix[torch.randperm(len(ix), generator = g)[:N_SHARED]])((SRC == s).nonzero().flatten())
          for s in range(len(names))}

# ---- weights: FP8 source (128x128 block scales) and each quant's EXL3 tensors
pre = f"model.language_model.layers.{L}.mlp.experts."
def index(d):
    m = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k.startswith(pre): m.setdefault(k.rsplit(".", 1)[0], {})[k.rsplit(".", 1)[1]] = f
    return m
def get(f, k):
    with safe_open(f, "pt") as h: return h.get_tensor(k)
def expand(s, shape):
    b0, b1 = -(-shape[0] // s.shape[0]), -(-shape[1] // s.shape[1])
    return s.repeat_interleave(b0, 0)[: shape[0]].repeat_interleave(b1, 1)[:, : shape[1]]
isrc = index(src); iq = {n: index(d) for n, d in quants}
for n, m in iq.items(): assert f"{pre}0.gate_proj" in m, f"{n}: no layer {L} experts"
def ref(k):
    f = isrc[k]; w = get(f["weight"], k + ".weight").float()
    return (w * expand(get(f["weight_scale_inv"], k + ".weight_scale_inv").float(), w.shape)).to(dev)
def qw(m, k, shape):
    t = {x: get(f, f"{k}.{x}").to(dev) for x, f in m[k].items()}
    lin = LinearEXL3(None, shape[1], shape[0], suh = t.get("suh"), svh = t.get("svh"), trellis = t["trellis"],
                     mcg = t.get("mcg"), mul1 = t.get("mul1"))
    return lin.get_weight_tensor().float().T.contiguous()

act = torch.nn.functional.silu
S = len(names); M = ("gate.shared", "up.shared", "down.shared", "gate.routed", "up.routed", "down.routed",
                     "gate.routed_p", "up.routed_p", "down.routed_p", "out_p2")
res = {n: {m: torch.zeros(E, S, dtype = torch.float64) for m in M} for n, _ in quants}
energy = {m: torch.zeros(E, S, dtype = torch.float64) for m in M}     # reference output energy, same weighting
count = torch.zeros(E, S, dtype = torch.long)
def err2(X, Ew): return (X @ Ew.T).pow(2).sum(1)
for e in range(E):
    k = f"{pre}{e}."
    Wg, Wu, Wd = ref(k + "gate_proj"), ref(k + "up_proj"), ref(k + "down_proj")
    hit = (SEL == e); tix, slot = hit.nonzero(as_tuple = True)
    X = Z[tix].to(dev).float(); P = W[tix, slot].to(dev).double(); Sx = SRC[tix].to(dev)
    A = act(X @ Wg.T) * (X @ Wu.T); Y = A @ Wd.T
    sets = []
    for s in range(S):
        Xs = Z[shared[s]].to(dev).float(); sets.append((Xs, act(Xs @ Wg.T) * (Xs @ Wu.T)))
        count[e, s] = (Sx == s).sum()
    def acc(store, vals_r, vals_sh, part):
        for s in range(S):
            mk = (Sx == s)
            store[part + ".routed"][e, s] = vals_r[mk].double().sum().item() / max(1, mk.sum().item())
            store[part + ".routed_p"][e, s] = (vals_r[mk].double() * P[mk]).sum().item() / max(1e-12, P[mk].sum().item())
            store[part + ".shared"][e, s] = vals_sh[s].double().mean().item()
    acc(energy, (X @ Wg.T).pow(2).sum(1), [(Xs @ Wg.T).pow(2).sum(1) for Xs, _ in sets], "gate")
    acc(energy, (X @ Wu.T).pow(2).sum(1), [(Xs @ Wu.T).pow(2).sum(1) for Xs, _ in sets], "up")
    acc(energy, Y.pow(2).sum(1), [(As @ Wd.T).pow(2).sum(1) for _, As in sets], "down")
    for s in range(S):
        mk = (Sx == s); energy["out_p2"][e, s] = (Y[mk].pow(2).sum(1).double() * P[mk] ** 2).sum().item()
    for n, m in iq.items():
        Gq, Uq, Dq = qw(m, k + "gate_proj", Wg.shape), qw(m, k + "up_proj", Wu.shape), qw(m, k + "down_proj", Wd.shape)
        r = res[n]
        acc(r, err2(X, Gq - Wg), [err2(Xs, Gq - Wg) for Xs, _ in sets], "gate")
        acc(r, err2(X, Uq - Wu), [err2(Xs, Uq - Wu) for Xs, _ in sets], "up")
        acc(r, err2(A, Dq - Wd), [err2(As, Dq - Wd) for _, As in sets], "down")
        Yq = (act(X @ Gq.T) * (X @ Uq.T)) @ Dq.T
        d = (Yq - Y).pow(2).sum(1).double() * P ** 2
        for s in range(S): r["out_p2"][e, s] = d[Sx == s].sum().item()
    if e % 32 == 0: print(f"expert {e}/{E}", flush = True)
torch.save({"names": names, "quants": [n for n, _ in quants], "res": res, "energy": energy, "count": count}, out_path)

# ---- report: for each weighting, each quant vs the baseline (first quant)
def rank(x): return x.argsort().argsort().double()
def spear(a, b): return torch.corrcoef(torch.stack([rank(a), rank(b)]))[0, 1].item()
base = quants[0][0]
for s, sn in enumerate(names):
    use = count[:, s].double()
    print(f"\n== calibration source: {sn} ({int(use.sum())} routed slots; shared set {len(shared[s])} tokens)")
    print("   relative error = error / reference energy, summed over experts; vs base = median per-expert ratio,")
    print("   wins = experts where this quant beats the base, rho = spearman(ratio, expert usage)")
    for mt in M:
        line = f"  {mt:15s}"
        for n, _ in quants:
            v = res[n][mt][:, s]; rel = v.sum() / energy[mt][:, s].sum()
            if n == base: line += f" | {n} {rel:.5f}"
            else:
                ratio = v / res[base][mt][:, s]
                line += f" | {n} {rel:.5f} x{ratio.median():.3f} wins {int((ratio < 1).sum())} rho {spear(ratio, use):+.2f}"
        print(line, flush = True)
print("INVERSE DONE", out_path, flush = True)
