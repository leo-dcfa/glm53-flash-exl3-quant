"""Compare the converter's captured layer-3 Hessians (EXL3_DUMP_H dumps) with the exact one from captured inputs."""
import glob, torch
torch.set_grad_enabled(False)
dev = torch.device("cuda:0")
C = torch.load("/q/inverse/cap-3.pt"); Z, SRC = C["z"], C["src"]
X = Z[SRC == 0]
H = torch.zeros(4096, 4096, dtype = torch.float64, device = dev)
for i in range(0, X.shape[0], 65536): x = X[i:i + 65536].to(dev).double(); H += x.T @ x
H /= X.shape[0]
print(f"exact H from {X.shape[0]} stock tokens: trace {H.trace():.4f}")
ev_e = torch.linalg.eigvalsh(H)
for f in sorted(glob.glob("/q/dumpH/H-*.pt")):
    d = torch.load(f); Hc = d["H"].to(dev).double()
    print(f"\n{f}: key {d['key']}, count {d['count']}, keys {d['keys']}")
    print(f"  trace {Hc.trace():.4f} (exact {H.trace():.4f}), ratio {Hc.trace() / H.trace():.4f}")
    r = (Hc - H).norm() / H.norm(); print(f"  relative difference |Hc - H| / |H| = {r:.4f}")
    a = (Hc.trace() / H.trace()); r2 = (Hc / a - H).norm() / H.norm(); print(f"  after rescaling traces equal: {r2:.4f}")
    dc, de = Hc.diagonal(), H.diagonal()
    print(f"  diagonal correlation {torch.corrcoef(torch.stack([dc, de]))[0, 1]:.4f}, ratio min/median/max "
          f"{(dc / de).min():.3f} / {(dc / de).median():.3f} / {(dc / de).max():.3f}")
    ev_c = torch.linalg.eigvalsh(Hc)
    print(f"  eigenvalues converter min/median/max {ev_c[0]:.4g} / {ev_c[2048]:.4g} / {ev_c[-1]:.4g}; exact {ev_e[0]:.4g} / {ev_e[2048]:.4g} / {ev_e[-1]:.4g}")
    # how well does each Hessian's metric agree on random directions
    v = torch.randn(4096, 256, dtype = torch.float64, device = dev)
    qc, qe = ((v * (Hc @ v)).sum(0)), ((v * (H @ v)).sum(0))
    print(f"  random-direction energy ratio converter/exact: median {(qc / qe).median():.3f}, spread (sd) {(qc / qe).std():.3f}")
    # the converter's H in the exact H's whitened basis: identity if they agree up to scale
    Li = torch.linalg.cholesky(H); Linv = torch.linalg.inv(Li)
    M = Linv @ Hc @ Linv.T; ew = torch.linalg.eigvalsh(M)
    print(f"  whitened eigenvalues (1 = agree): min {ew[0]:.3f}, 1% {ew[40]:.3f}, median {ew[2048]:.3f}, 99% {ew[-41]:.3f}, max {ew[-1]:.3f}")
