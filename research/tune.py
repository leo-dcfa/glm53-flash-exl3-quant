"""Scale tuning (plan B, step 2) for one layer's routed experts.

An EXL3 matrix decodes as W = diag(suh) . Had . T . Had . diag(svh): the trellis codes T are fixed bits, suh and svh are
plain fp16 vectors (one number per input / output channel). Multiplying suh by (1 + a) scales W's input rows, svh by
(1 + b) its output columns, so the file stays the same size and format. Per expert, we fit a and b for gate, up and
down so the expert's whole answer on its routed tokens matches the FP8 original's, each token weighted by p^2 (ruler 4
of the inverse test). A third of each expert's tokens are held out; an expert keeps its tuned scales only if the held-out
error drops.
Usage, in the image: python tune.py <fp8 dir> <layer> <quant dir> <out dir> [--cal name=path:rows ...]
Writes <out dir>/model.language_model.layers.<L>.safetensors (every EXL3 tensor of that layer, expert scales replaced)
and tune.pt (per-expert train / held-out errors). The captured layer inputs are cached in /q/inverse/cap-<L>.pt.
"""
import sys, os, glob, torch
sys.path.insert(0, "/opt/exllamav3")
from safetensors import safe_open
from safetensors.torch import save_file
from exllamav3.modules.quant.exl3 import LinearEXL3

src, L, qdir, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
cals, a = [], sys.argv[5:]
while a: cals.append(a[1]); a = a[2:]
dev = torch.device("cuda:0")
STEPS, NTOK, LR = int(os.environ.get("TUNE_STEPS", 150)), int(os.environ.get("TUNE_TOKENS", 8192)), float(os.environ.get("TUNE_LR", 2e-3))
LIMIT = float(os.environ.get("SWIGLU_LIMIT", 10.0))
torch.backends.cuda.matmul.allow_tf32 = True
cap_path = f"/q/inverse/cap-{L}.pt"

# ---- layer L's expert inputs, router picks and weights (captured once, then reused)
if not os.path.exists(cap_path):
    with torch.no_grad():
        from exllamav3 import Config, Model, Tokenizer
        from exllamav3.conversion import calibration_data as cd
        from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
        config = Config.from_directory(src); config.override_dynamic_seq_len(2048)
        tok = Tokenizer.from_config(config); model = Model.from_config(config)
        rows = cd.get_default_calibration({"cal_rows": 250, "cal_cols": 2048}, tok); tags = ["stock"] * len(rows)
        for spec in cals:
            name, rest = spec.split("=", 1); path, n = rest.rsplit(":", 1)
            r = cd.get_file_calibration({"cal_data": path, "cal_rows": int(n), "cal_cols": 2048}, tok); rows += r; tags += [name] * len(r)
        names = sorted(set(tags), key = tags.index)
        cap, cur, moe = {"z": [], "sel": [], "w": [], "src": []}, {"tag": 0}, []
        def wrap(m):
            fn = m.routing_fn
            def captured(bsz, cfg, z, params, _fn = fn):
                sel, w = _fn(bsz, cfg, z, params)
                z2 = z.view(-1, z.shape[-1]); n = z2.shape[0]
                cap["z"].append(z2.half().cpu()); cap["sel"].append(sel.reshape(n, -1).short().cpu()); cap["w"].append(w.reshape(n, -1).float().cpu())
                cap["src"].append(torch.full((n,), cur["tag"], dtype = torch.uint8))
                return sel, w
            m.routing_fn = captured
        def find(m):
            if isinstance(m, BlockSparseMLP) and m.routing_gate is not None: moe.append(m)
            for s in m.modules: find(s)
        target = [i for i, m in enumerate(model.modules) if m.key.endswith(f"layers.{L}")][0]
        chunk_tokens = int(os.environ.get("COV_CHUNK_TOKENS", 500000)); chunks, c, t = [], [], 0
        for i, r in enumerate(rows):
            if c and t + r.shape[-1] > chunk_tokens: chunks.append(c); c, t = [], 0
            c.append(i); t += r.shape[-1]
        if c: chunks.append(c)
        for chunk in chunks:
            params = [{} for _ in chunk]
            states = [model.prepare_inputs(rows[i], p) for i, p in zip(chunk, params)]
            for idx in range(target + 1):
                module = model.modules[idx]
                config.stc.begin_deferred_load(); module.load(dev if not module.caps.get("prefer_cpu") else "cpu"); config.stc.end_deferred_load()
                if idx == target and not moe: find(module); wrap(moe[0])
                for b in range(len(states)):
                    cur["tag"] = names.index(tags[chunk[b]]); params[b]["dev_cache"] = None
                    s = module.prepare_for_device(states[b], params[b]); states[b] = module.forward(s, params[b]).clone()
                module.unload(); torch.cuda.empty_cache()
            del states
        torch.save({"names": names, "z": torch.cat(cap["z"]), "sel": torch.cat(cap["sel"]), "w": torch.cat(cap["w"]),
                    "src": torch.cat(cap["src"])}, cap_path)
        del model, cap; torch.cuda.empty_cache()
C = torch.load(cap_path); Z, SEL, W = C["z"], C["sel"].long(), C["w"]
E = int(SEL.max()) + 1
print(f"inputs: {Z.shape[0]} tokens, {E} experts, top-{SEL.shape[1]}", flush = True)

# ---- weights
pre = f"model.language_model.layers.{L}.mlp.experts."
def index(d, p):
    m = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k.startswith(p): m[k] = f
    return m
def get(m, k):
    with safe_open(m[k], "pt") as h: return h.get_tensor(k)
def expand(s, shape):
    b0, b1 = -(-shape[0] // s.shape[0]), -(-shape[1] // s.shape[1])
    return s.repeat_interleave(b0, 0)[: shape[0]].repeat_interleave(b1, 1)[:, : shape[1]]
isrc = index(src, pre)
exl3 = (".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1")
iq = {k: f for k, f in index(qdir, f"model.language_model.layers.{L}.").items() if k.endswith(exl3)}
assert f"{pre}0.gate_proj.trellis" in iq, f"no layer {L} experts in {qdir}"
out = {k: get(iq, k) for k in iq}
def ref(k):
    w = get(isrc, k + ".weight").float()
    return (w * expand(get(isrc, k + ".weight_scale_inv").float(), w.shape)).to(dev)
def decode(k, suh, svh, shape):
    t = {x: out[f"{k}.{x}"].to(dev) for x in ("trellis", "mcg", "mul1") if f"{k}.{x}" in out}
    lin = LinearEXL3(None, shape[1], shape[0], suh = suh.to(dev), svh = svh.to(dev), trellis = t["trellis"],
                     mcg = t.get("mcg"), mul1 = t.get("mul1"))
    return lin.get_weight_tensor().float().T.contiguous()          # [out, in]
def expert(X, G, U, D):
    g, u = X @ G.T, X @ U.T
    if LIMIT: g, u = g.clamp(max = LIMIT), u.clamp(-LIMIT, LIMIT)
    return (torch.nn.functional.silu(g) * u) @ D.T

stats = torch.zeros(E, 4)                                          # train before/after, held-out before/after (relative)
for e in range(E):
    k = f"{pre}{e}."
    with torch.no_grad():
        R = [ref(k + p) for p in ("gate_proj", "up_proj", "down_proj")]
        Q = [decode(k + p, out[f"{k}{p}.suh"], out[f"{k}{p}.svh"], r.shape) for p, r in zip(("gate_proj", "up_proj", "down_proj"), R)]
        if e == 0:                                                 # the scales really are row / column multipliers
            a = torch.rand(R[0].shape[1], device = dev) * 0.1 + 0.95
            Qa = decode(k + "gate_proj", (out[f"{k}gate_proj.suh"].to(dev).float() * a).half(), out[f"{k}gate_proj.svh"], R[0].shape)
            err = ((Qa - Q[0] * a[None, :]).norm() / Q[0].norm()).item(); assert err < 2e-3, f"self-check failed: {err}"
            print(f"self-check: suh scales input columns of W exactly (rel diff {err:.1e})", flush = True)
        tix, slot = (SEL == e).nonzero(as_tuple = True)
        hold = (tix % 3 == 0)
        tr, va = tix[~hold], tix[hold]; ptr, pva = W[tix[~hold], slot[~hold]], W[tix[hold], slot[hold]]
        if len(tr) > NTOK:
            g = torch.Generator().manual_seed(e); pick = torch.randperm(len(tr), generator = g)[:NTOK]; tr, ptr = tr[pick], ptr[pick]
        Xt, Xv = Z[tr].to(dev).float(), Z[va].to(dev).float()
        wt, wv = (ptr ** 2).to(dev), (pva ** 2).to(dev)
        Yt, Yv = expert(Xt, *R), expert(Xv, *R)
        nt, nv = (wt * Yt.pow(2).sum(1)).sum(), (wv * Yv.pow(2).sum(1)).sum()
    knobs = [torch.zeros(q.shape[d], device = dev, requires_grad = True) for q in Q for d in (1, 0)]   # a (in), b (out)
    def scaled():
        return [(1 + knobs[2 * i + 1])[:, None] * q * (1 + knobs[2 * i])[None, :] for i, q in enumerate(Q)]
    def loss(X, Y, w, n): return (w * (expert(X, *scaled()) - Y).pow(2).sum(1)).sum() / n
    opt = torch.optim.Adam(knobs, lr = LR)
    with torch.no_grad(): t0, v0 = loss(Xt, Yt, wt, nt).item(), loss(Xv, Yv, wv, nv).item()
    for _ in range(STEPS):
        opt.zero_grad(); l = loss(Xt, Yt, wt, nt); l.backward(); opt.step()
    with torch.no_grad(): t1, v1 = loss(Xt, Yt, wt, nt).item(), loss(Xv, Yv, wv, nv).item()
    stats[e] = torch.tensor([t0, t1, v0, v1])
    if v1 < v0:                                                    # keep only if the held-out tokens agree
        for i, p in enumerate(("gate_proj", "up_proj", "down_proj")):
            for j, s in enumerate(("suh", "svh")):
                key = f"{k}{p}.{s}"; m = (1 + knobs[2 * i + j].detach()).cpu()
                out[key] = (out[key].float() * m).half()
    if e % 16 == 0:
        print(f"expert {e}: tokens {len(tr)}+{len(va)}  train {t0:.5f}->{t1:.5f}  held-out {v0:.5f}->{v1:.5f}", flush = True)
os.makedirs(out_dir, exist_ok = True)
save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(out_dir, f"model.language_model.layers.{L}.safetensors"))
torch.save(stats, os.path.join(out_dir, "tune.pt"))
kept = (stats[:, 3] < stats[:, 2]).sum().item()
print(f"held-out relative error, mean over experts: {stats[:, 2].mean():.5f} -> {torch.minimum(stats[:, 2], stats[:, 3]).mean():.5f}; "
      f"kept tuned scales on {kept}/{E} experts", flush = True)
print("TUNE DONE", out_dir, flush = True)
