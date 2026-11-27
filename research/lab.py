"""Single-matrix lab: quantise one layer-3 expert matrix with exllamav3's own quantize_exl3, under a Hessian built
exactly (fp64) from the captured layer inputs, and score it next to the same expert from finished quants.
Score = tr(E H E^T) / tr(W H W^T) (the LDLQ proxy, relative), under the shared ruler (all stock tokens) and the
expert's own routed tokens. If the lab's default run lands near Mia's file rather than our converter's, the converter's
captured Hessian is what costs us. Variants then test one change each.
Usage, in the image: python lab.py <fp8 dir> name=quantdir ...   (env LAB_EXPERTS="e1,e2,..", LAB_PROJ=gate_proj)
"""
import sys, os, glob, torch
sys.path.insert(0, "/opt/exllamav3")
from safetensors import safe_open
from exllamav3.modules.quant.exl3 import LinearEXL3
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

torch.set_grad_enabled(False)
src, quants = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
dev = torch.device("cuda:0"); L = 3; PROJ = os.environ.get("LAB_PROJ", "gate_proj")
pre = f"model.language_model.layers.{L}.mlp.experts."
C = torch.load("/q/inverse/cap-3.pt"); Z, SEL, SRC = C["z"], C["sel"].long(), C["src"]
stock = (SRC == 0)
def gram(X, chunk = 65536):
    H = torch.zeros(X.shape[1], X.shape[1], dtype = torch.float64, device = dev)
    for i in range(0, X.shape[0], chunk): x = X[i:i + chunk].to(dev).double(); H += x.T @ x
    return H / X.shape[0]
H_sh = gram(Z[stock])
usage = torch.bincount(SEL[stock].flatten(), minlength = 288)
order = usage.argsort(descending = True)
experts = [int(x) for x in os.environ.get("LAB_EXPERTS", "").split(",") if x] or \
          [int(order[0]), int(order[30]), int(order[144]), int(order[250]), int(order[-1])]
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
    b0, b1 = -(-shape[0] // s.shape[0]), -(-shape[1] // s.shape[1])
    return s.repeat_interleave(b0, 0)[: shape[0]].repeat_interleave(b1, 1)[:, : shape[1]]
isrc = index(src); iq = {n: index(d) for n, d in quants}
def decoded(m, k, shape_in_out):
    t = {x.rsplit(".", 1)[-1]: get(m, x).to(dev) for x in (f"{k}.trellis", f"{k}.suh", f"{k}.svh", f"{k}.mcg", f"{k}.mul1") if x in m}
    lin = LinearEXL3(None, shape_in_out[0], shape_in_out[1], suh = t.get("suh"), svh = t.get("svh"), trellis = t["trellis"],
                     mcg = t.get("mcg"), mul1 = t.get("mul1"))
    return lin.get_weight_tensor().double()                         # [in, out]
def score(Wq, W, H):
    E = Wq - W
    return ((E.T @ H) * E.T).sum().item() / ((W.T @ H) * W.T).sum().item()

VARIANTS = {
    "lab default":       {},
    "lab seed+1":        {"seed_add": 1},
    "lab no refit":      {"no_refit": True},
    "lab no scaled H":   {"scaled_hessian": False},
    "lab sigma 0.001":   {"sigma_reg": 0.001},
    "lab own tokens H":  {"H": "routed"},
}
only = os.environ.get("LAB_VARIANTS")
if only: VARIANTS = {k: v for k, v in VARIANTS.items() if k in only.split(",")}
rows = {}
for e in experts:
    k = f"{pre}{e}.{PROJ}"
    w = get(isrc, k + ".weight").float()
    W = (w * expand(get(isrc, k + ".weight_scale_inv").float(), w.shape)).T.contiguous().to(dev)   # [in, out]
    tix = (SEL == e).any(1) & stock
    H_r = gram(Z[tix])
    r = {}
    for n, m in iq.items():
        Wq = decoded(m, k, W.shape)
        r[n] = (score(Wq, W.double(), H_sh), score(Wq, W.double(), H_r))
    for vn, v in VARIANTS.items():
        H = (H_r if v.get("H") == "routed" else H_sh).float().clone()
        qa = {"seed": 1000 + e + v.get("seed_add", 0), "K": 4, "devices": [0], "apply_out_scales": None,
              "scaled_hessian": v.get("scaled_hessian", True), "mcg": True, "debug_dir": "/q/inverse/debug"}
        if "no_refit" in v: qa["no_refit"] = True
        if "sigma_reg" in v: qa["sigma_reg"] = v["sigma_reg"]
        H_data = {"H": H, "count": 1, "finalized": False, "L": None, "device": dev, "first_key": k}
        Wq, _, _ = quantize_exl3(W.clone(), H_data, qa, True)
        r[vn] = (score(Wq.double(), W.double(), H_sh), score(Wq.double(), W.double(), H_r))
    rows[e] = r
    base = r[quants[0][0]]
    print(f"\nexpert {e} ({int(usage[e])} routed stock tokens), {PROJ}: relative proxy error  [shared ruler | own-tokens ruler]  (x vs {quants[0][0]})", flush = True)
    for n, (a, b) in r.items():
        print(f"  {n:18s} {a:.5f} x{a / base[0]:.3f}   | {b:.5f} x{b / base[1]:.3f}", flush = True)
torch.save(rows, f"/q/inverse/lab-{PROJ}.pt")
print("\nmedian ratio vs", quants[0][0], "over experts:")
for n in rows[experts[0]]:
    a = torch.tensor([rows[e][n][0] / rows[e][quants[0][0]][0] for e in experts]).median().item()
    b = torch.tensor([rows[e][n][1] / rows[e][quants[0][0]][1] for e in experts]).median().item()
    print(f"  {n:18s} shared x{a:.3f}   own tokens x{b:.3f}")
print("LAB DONE", flush = True)
