"""Exact layer-3 expert Hessians for convert.py --hessians, from the captured layer inputs (stock text, every token).
gate/up of every expert: one shared H = X^T X / n (what stock exllamav3 means to capture); down of expert e: the
expert's gated activation over every token, A_e = silu(min(X Wg^T, 10)) * clamp(X Wu^T, -10, 10), H = A^T A / n.
Writes <out>/<tensor key>.safetensors with hin as a packed upper triangle (row-major), gate/up as hard links."""
import sys, os, glob, torch
from safetensors import safe_open
from safetensors.torch import save_file
torch.set_grad_enabled(False)
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok = True)
dev = torch.device("cuda:0"); L = 3; pre = f"model.language_model.layers.{L}.mlp.experts."
C = torch.load("/q/inverse/cap-3.pt"); X = C["z"][C["src"] == 0]
n = X.shape[0]; print("stock tokens", n, flush = True)
def packed(H):
    iu = torch.triu_indices(H.shape[0], H.shape[0], device = H.device)
    return H[iu[0], iu[1]].float().contiguous().cpu()
H = torch.zeros(4096, 4096, dtype = torch.float64, device = dev)
for i in range(0, n, 65536): x = X[i:i + 65536].to(dev).double(); H += x.T @ x
H /= n
shared = os.path.join(out, "_shared_in.safetensors"); save_file({"hin": packed(H)}, shared)
idx = {}
for f in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with safe_open(f, "pt") as h:
        for k in h.keys():
            if k.startswith(pre): idx[k] = f
def ref(k):
    with safe_open(idx[k + ".weight"], "pt") as h: w = h.get_tensor(k + ".weight").float()
    with safe_open(idx[k + ".weight_scale_inv"], "pt") as h: s = h.get_tensor(k + ".weight_scale_inv").float()
    s = s.repeat_interleave(128, 0)[: w.shape[0]].repeat_interleave(128, 1)[:, : w.shape[1]]
    return (w * s).to(dev)
for e in range(288):
    k = f"{pre}{e}."
    for p in ("gate_proj", "up_proj"):
        t = os.path.join(out, f"{k}{p}.safetensors")
        if os.path.exists(t): os.remove(t)
        os.link(shared, t)
    Wg, Wu = ref(k + "gate_proj").half(), ref(k + "up_proj").half()
    Hd = torch.zeros(Wg.shape[0], Wg.shape[0], dtype = torch.float64, device = dev)
    for i in range(0, n, 65536):
        x = X[i:i + 65536].to(dev)
        g, u = (x @ Wg.T).float().clamp(max = 10.0), (x @ Wu.T).float().clamp(-10.0, 10.0)
        a = (torch.nn.functional.silu(g) * u).double(); Hd += a.T @ a
    Hd /= n
    save_file({"hin": packed(Hd)}, os.path.join(out, f"{k}down_proj.safetensors"))
    if e % 32 == 0: print(f"expert {e}: down H trace {Hd.trace():.4f}", flush = True)
print("HESS DONE", out, flush = True)
