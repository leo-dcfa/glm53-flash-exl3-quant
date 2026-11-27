"""Blended per-expert layer-3 Hessians for convert.py --hessians, using the config lab2.py picked (blend-best.txt):
gate/up: (1-lam) H_shared/tr + lam H_routed/tr from the expert's routed stock tokens weighted by p or p^2;
down: the same blend of the exact all-token activation Hessian (hess-exact) and the routed activations."""
import sys, os, torch
from safetensors import safe_open
from safetensors.torch import save_file
torch.set_grad_enabled(False)
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok = True)
w, lam = open("/q/inverse/blend-best.txt").read().split(); lam = float(lam)
assert w in ("p", "p2"), "lab2 picked the plain shared Hessian: nothing to build"
dev = torch.device("cuda:0"); pre = "model.language_model.layers.3.mlp.experts."; LIMIT = 10.0
C = torch.load("/q/inverse/cap-3.pt"); Z, SEL, W, SRC = C["z"], C["sel"].long(), C["w"], C["src"]
st = (SRC == 0)
import glob
idx = {}
for f in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with safe_open(f, "pt") as h:
        for k in h.keys():
            if k.startswith(pre): idx[k] = f
def get(k):
    with safe_open(idx[k], "pt") as h: return h.get_tensor(k)
def ref(k):
    x = get(k + ".weight").float(); s = get(k + ".weight_scale_inv").float()
    return (x * s.repeat_interleave(128, 0)[: x.shape[0]].repeat_interleave(128, 1)[:, : x.shape[1]]).to(dev)
def unpack(path, n):
    with safe_open(path, "pt") as h: t = h.get_tensor("hin")
    H = torch.zeros(n, n, dtype = torch.float64, device = dev); iu = torch.triu_indices(n, n, device = dev)
    H[iu[0], iu[1]] = t.to(dev).double(); return H + H.triu(1).T
def packed(H):
    iu = torch.triu_indices(H.shape[0], H.shape[0], device = H.device); return H[iu[0], iu[1]].float().contiguous().cpu()
def blend(Hs, Hr): return (1 - lam) * Hs / Hs.trace() + lam * Hr / Hr.trace()
H_sh = unpack(f"/q/hess-exact/_shared_in.safetensors", 4096)
print(f"blend: weight {w}, lam {lam}", flush = True)
for e in range(288):
    k = f"{pre}{e}."
    tix, slot = ((SEL == e) & st[:, None]).nonzero(as_tuple = True)
    X = Z[tix].to(dev).double(); p = W[tix, slot].to(dev).double(); q = p if w == "p" else p ** 2
    Hin = blend(H_sh, (X * q[:, None]).T @ X / q.sum())
    gi = os.path.join(out, f"{k}gate_proj.safetensors"); ui = os.path.join(out, f"{k}up_proj.safetensors")
    save_file({"hin": packed(Hin)}, gi)
    if os.path.exists(ui): os.remove(ui)
    os.link(gi, ui)
    Wg, Wu = ref(k + "gate_proj").double(), ref(k + "up_proj").double()
    A = torch.nn.functional.silu((X @ Wg.T).clamp(max = LIMIT)) * (X @ Wu.T).clamp(-LIMIT, LIMIT)
    Hd = blend(unpack(f"/q/hess-exact/{k}down_proj.safetensors", 2048), (A * q[:, None]).T @ A / q.sum())
    save_file({"hin": packed(Hd)}, os.path.join(out, f"{k}down_proj.safetensors"))
    if e % 32 == 0: print(f"expert {e}: {len(tix)} routed tokens", flush = True)
print("HESS2 DONE", out, flush = True)
