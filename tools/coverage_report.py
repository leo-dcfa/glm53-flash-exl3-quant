"""Summarise a coverage.py result: routed tokens per expert, per MoE layer, per calibration set.
Usage: python tools/coverage_report.py <coverage.pt>  (needs torch: run it in the image)"""
import sys, torch, re
d = torch.load(sys.argv[1])
names, counts = d["names"], d["counts"]
keys = sorted(counts, key = lambda k: int(re.search(r"layers\.(\d+)", k).group(1)))
stock = [i for i, n in enumerate(names) if n.startswith("stock")]
sets = {"stock": stock, "stock without random rows": [i for i in stock if names[i] != "stock:random"]}
sets.update({n: [i] for i, n in enumerate(names) if not n.startswith("stock")})
if len(names) > len(stock): sets["everything"] = list(range(len(names)))
def q(x, p): return torch.quantile(x.float(), p).item()
print("rows per source:", d["rows"])
for label, idx in sets.items():
    per_layer = [counts[k][idx].sum(0) for k in keys]
    allc = torch.stack(per_layer)                       # [layers, E]
    E = allc.shape[1]; tot = allc[0].sum().item()
    print(f"\n== {label}: {tot // 8:,} tokens, {tot:,} expert slots per layer, mean {tot / E:,.0f} tokens per expert")
    print("   per layer: min / p1 / p5 / median / max tokens per expert, experts under 1,000 / 250 / 50 tokens")
    for k, c in zip(keys, per_layer):
        L = re.search(r"layers\.(\d+)", k).group(1)
        if k in (keys[0], keys[-1]) or int(L) % 10 == 0:
            print(f"   L{L:>2}: {c.min().item():>6} / {q(c, .01):>7.0f} / {q(c, .05):>7.0f} / {q(c, .5):>7.0f} / {c.max().item():>7}   "
                  f"{(c < 1000).sum().item():>3} / {(c < 250).sum().item():>3} / {(c < 50).sum().item():>3}")
    flat = allc.flatten()
    print(f"   all layers: experts under 1,000 tokens {(flat < 1000).float().mean() * 100:.1f}%, under 250 "
          f"{(flat < 250).float().mean() * 100:.1f}%, under 50 {(flat < 50).float().mean() * 100:.1f}%, zero {(flat == 0).sum().item()}")
# Do two sets starve the same experts? (stock against the first extra set)
extra = [n for n in names if not n.startswith("stock")]
if extra:
    cs = torch.stack([counts[k][stock].sum(0) for k in keys]).float().flatten()
    ct = torch.stack([counts[k][names.index(extra[0])] for k in keys]).float().flatten()
    rank = lambda x: x.argsort().argsort().float()
    print(f"\nrank correlation, stock vs {extra[0]}: {torch.corrcoef(torch.stack([rank(cs), rank(ct)]))[0, 1]:.3f}")
    lo_s, lo_t = cs < torch.quantile(cs, .1), ct < torch.quantile(ct, .1)
    print(f"bottom-10% experts shared: {(lo_s & lo_t).sum().item()} of {lo_s.sum().item()}")
r = counts[keys[0]][names.index("stock:random")].float()
print(f"stock:random rows send {r.sum().item() / counts[keys[0]][stock].sum().item() * 100:.0f}% of stock's layer-{re.search(r'layers.(\d+)', keys[0]).group(1)} slots")
