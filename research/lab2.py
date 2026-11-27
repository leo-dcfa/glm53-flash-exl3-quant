"""Blend lab: per-expert Hessians mixing the exact shared table with the expert's own routed tokens.

H(lam) = (1 - lam) * H_shared / tr + lam * H_routed / tr, for gate/up (inputs) and down (gated activations), with the
routed tokens weighted by p or p^2. Each config quantises an expert's gate, up and down with exllamav3's quantize_exl3
and scores the whole expert's answer on its routed tokens, weighted by p^2 (ruler 4), on GLM's own answers (held out:
the Hessians use stock text only) and on stock text. Baselines: the same experts from finished quants.
Writes /q/inverse/blend-best.txt with the best config by held-out median ratio vs the first quant.
Usage, in the image: python lab2.py <fp8 dir> name=quantdir ...
"""
import sys, os, glob, torch
sys.path.insert(0, "/opt/exllamav3")
from safetensors import safe_open
from exllamav3.modules.quant.exl3 import LinearEXL3
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

torch.set_grad_enabled(False)
src, quants = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
dev = torch.device("cuda:0"); pre = "model.language_model.layers.3.mlp.experts."; LIMIT = 10.0
C = torch.load("/q/inverse/cap-3.pt"); Z, SEL, W, SRC = C["z"], C["sel"].long(), C["w"], C["src"]
STOCK, TRACE = 0, 1
def gram(X, w = None, chunk = 65536):
    H = torch.zeros(X.shape[1], X.shape[1], dtype = torch.float64, device = dev)
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk].to(dev).double()
        H += (x * w[i:i + chunk, None]).T @ x if w is not None else x.T @ x
    return H / (w.sum() if w is not None else X.shape[0])
H_sh = gram(Z[SRC == STOCK])
usage = torch.bincount(SEL[SRC == STOCK].flatten(), minlength = 288)
order = usage.argsort(descending = True)
experts = [int(order[i]) for i in (0, 40, 100, 160, 230, 287)]
print("experts:", experts, "stock routed tokens:", [int(usage[e]) for e in experts], flush = True)

def index(d):
    m = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k.startswith(pre): m[k] = f
    return m
def get(m, k):
    with safe_open(m[k], "pt") as h: return h.get_tensor(k)
def expand(s, shape):
    return s.repeat_interleave(128, 0)[: shape[0]].repeat_interleave(128, 1)[:, : shape[1]]
isrc = index(src); iq = {n: index(d) for n, d in quants}
def ref(k):
    w = get(isrc, k + ".weight").float(); return (w * expand(get(isrc, k + ".weight_scale_inv").float(), w.shape)).to(dev)
def decoded(m, k, out_in):
    t = {x.rsplit(".", 1)[-1]: get(m, x).to(dev) for x in (f"{k}.trellis", f"{k}.suh", f"{k}.svh", f"{k}.mcg", f"{k}.mul1") if x in m}
    lin = LinearEXL3(None, out_in[1], out_in[0], suh = t.get("suh"), svh = t.get("svh"), trellis = t["trellis"], mcg = t.get("mcg"), mul1 = t.get("mul1"))
    return lin.get_weight_tensor().float().T.contiguous()          # [out, in]
def unpack(path, n):
    with safe_open(path, "pt") as h: t = h.get_tensor("hin")
    H = torch.zeros(n, n, dtype = torch.float64, device = dev); iu = torch.triu_indices(n, n, device = dev)
    H[iu[0], iu[1]] = t.to(dev).double(); return H + H.triu(1).T
def act(g, u): return torch.nn.functional.silu(g.clamp(max = LIMIT)) * u.clamp(-LIMIT, LIMIT)
def expert(X, G, U, D): return act(X @ G.T, X @ U.T) @ D.T
def quant(Wm, H, e):                                               # Wm [out, in] -> quantised [out, in]
    qa = {"seed": 1000 + e, "K": 4, "devices": [0], "apply_out_scales": None, "scaled_hessian": True, "mcg": True,
          "debug_dir": "/q/inverse/debug"}
    Hd = {"H": H.float().clone(), "count": 1, "finalized": False, "L": None, "device": dev, "first_key": "lab2"}
    Wq, _, _ = quantize_exl3(Wm.T.contiguous().clone(), Hd, qa, True)
    return Wq.float().T.contiguous()
def blend(Hs, Hr, lam): return (1 - lam) * Hs / Hs.trace() + lam * Hr / Hr.trace()

CONFIGS = [("shared", None, 0.0), ("p 0.5", "p", 0.5), ("p 0.8", "p", 0.8), ("p 1.0", "p", 1.0),
           ("p2 0.5", "p2", 0.5), ("p2 0.8", "p2", 0.8), ("p2 1.0", "p2", 1.0)]
res = {}
for e in experts:
    k = f"{pre}{e}."
    Wg, Wu, Wd = ref(k + "gate_proj"), ref(k + "up_proj"), ref(k + "down_proj")
    tix, slot = (SEL == e).nonzero(as_tuple = True); p = W[tix, slot]; s = SRC[tix]
    def sel(src_id): m = (s == src_id); return Z[tix[m]].to(dev).float(), p[m].to(dev).double()
    Xs, ps = sel(STOCK); Xt, pt = sel(TRACE)
    Ys, Yt = expert(Xs, Wg, Wu, Wd), expert(Xt, Wg, Wu, Wd)
    def score(G, U, D):
        out = []
        for X, pp, Y in ((Xt, pt, Yt), (Xs, ps, Ys)):
            d = (expert(X, G, U, D) - Y).pow(2).sum(1).double() * pp ** 2
            out.append((d.sum() / ((Y.pow(2).sum(1).double() * pp ** 2).sum())).item())
        return out                                                  # [held-out trace, stock]
    r = {}
    for n, m in iq.items():
        r[n] = score(*(decoded(m, k + q, w.shape) for q, w in (("gate_proj", Wg), ("up_proj", Wu), ("down_proj", Wd))))
    Hd_sh = unpack(f"/q/hess-exact/{k}down_proj.safetensors", Wd.shape[1])
    As = act(Xs @ Wg.T, Xs @ Wu.T).double()
    Hr = {"p": (Xs.double() * ps[:, None]).T @ Xs.double() / ps.sum(), "p2": (Xs.double() * ps[:, None] ** 2).T @ Xs.double() / (ps ** 2).sum()}
    Hdr = {"p": (As * ps[:, None]).T @ As / ps.sum(), "p2": (As * ps[:, None] ** 2).T @ As / (ps ** 2).sum()}
    for name, w, lam in CONFIGS:
        Hin = H_sh if w is None else blend(H_sh, Hr[w], lam)
        Hdn = Hd_sh if w is None else blend(Hd_sh, Hdr[w], lam)
        r[name] = score(quant(Wg, Hin, e), quant(Wu, Hin, e), quant(Wd, Hdn, e))
    res[e] = r
    b = r[quants[0][0]]
    print(f"\nexpert {e} ({int(usage[e])} stock tokens): ruler 4 error  [GLM answers (held out) | stock]  (x vs {quants[0][0]})", flush = True)
    for n, (a, c) in r.items(): print(f"  {n:10s} {a:.5f} x{a / b[0]:.3f}  | {c:.5f} x{c / b[1]:.3f}", flush = True)
torch.save(res, "/q/inverse/lab2.pt")
print(f"\nmedian ratio vs {quants[0][0]} over {len(experts)} experts  [held out | stock]:")
best, bestv = None, 9.0
for n in res[experts[0]]:
    a = torch.tensor([res[e][n][0] / res[e][quants[0][0]][0] for e in experts]).median().item()
    c = torch.tensor([res[e][n][1] / res[e][quants[0][0]][1] for e in experts]).median().item()
    print(f"  {n:10s} held out x{a:.3f}   stock x{c:.3f}", flush = True)
    cfg = [x for x in CONFIGS if x[0] == n]
    if cfg and a < bestv: best, bestv = cfg[0], a
open("/q/inverse/blend-best.txt", "w").write(f"{best[1] or 'none'} {best[2]}\n")
print(f"BEST {best[0]} (held out x{bestv:.3f})", flush = True)
print("LAB2 DONE", flush = True)
