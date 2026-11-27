import sys, torch
sys.path.insert(0, "/opt/exllamav3")
from exllamav3.modules.quant.exl3_lib import hessian_packed as hp
torch.set_grad_enabled(False)
dev = torch.device("cuda:0")
C = torch.load("/q/inverse/cap-3.pt"); Z, SRC = C["z"], C["src"]
X = Z[SRC == 0]
H = torch.zeros(4096, 4096, dtype = torch.float64, device = dev)
for i in range(0, X.shape[0], 65536): x = X[i:i + 65536].to(dev).double(); H += x.T @ x
H /= X.shape[0]
Hc = torch.load("/q/dumpH/H-0.pt")["H"].to(dev).double()
iu = torch.triu_indices(4096, 4096, device = dev)
a, b = H[iu[0], iu[1]].sort().values, Hc[iu[0], iu[1]].sort().values
print("same numbers in other places? sorted upper-triangle relative difference:", ((a - b).norm() / a.norm()).item())
print("sum of all entries: exact %.2f converter %.2f" % (H.sum(), Hc.sum()))
# 2. packed accumulate round trip on a small known input, the converter's own kernel
for n in (64, 512, 4096):
    x = torch.randn(3000, n, device = dev, dtype = torch.half)
    P = torch.zeros(hp.packed_numel(n), dtype = torch.float32, device = dev)
    hp.accumulate_(P, x); U = hp.unpack(P, n).double(); R = x.double().T @ x.double()
    print(f"packed accumulate round trip n={n}: relative error {((U - R).norm() / R.norm()).item():.2e}")
# 3. the same kernel on the real inputs (first 64k stock tokens), compared with the exact sum
P = torch.zeros(hp.packed_numel(4096), dtype = torch.float32, device = dev)
x = X[:65536].to(dev)
for i in range(0, 65536, 2048): hp.accumulate_(P, x[i:i + 2048])
U = hp.unpack(P, 4096).double() / 65536; R = x.double().T @ x.double() / 65536
print(f"real inputs, converter kernel vs exact: relative error {((U - R).norm() / R.norm()).item():.2e}")
