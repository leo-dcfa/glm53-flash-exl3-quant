"""Patched copies of two exllamav3 1.6.7 files (built by build.sh, mounted over the image's by convert.sh).
Each change is off unless its environment variable is set:
EXL3_POOLED_SU=1  one input-channel scale per layer for all routed experts' gate_proj and up_proj, the RMS
                  pooled over all of them (stock exllamav3 gives every matrix its own); with one shared Hessian
                  per layer this makes the shared input transform identical for every expert
EXL3_SEED_OFFSET=n  shift the per-module RNG seed (sign flips) by n*1000, to measure seed-to-seed noise
EXL3_NO_REFIT=1   skip the post-LDLQ per-weight scale refit (it would make the scales per-weight again)"""
import sys
def sub(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)
q = open("quantize.orig.py").read()
q = sub(q, """    in_channel_scales = block_rms(weight, dim = 1, keepdim = True)
    in_channel_scales[in_channel_scales.abs() < 1e-30] = 0.1""",
"""    pooled = quant_args.get("pooled_in_scales")
    if pooled is not None:
        in_channel_scales = pooled.to(weight.device).view(-1, 1).clone()
    else:
        in_channel_scales = block_rms(weight, dim = 1, keepdim = True)
    in_channel_scales[in_channel_scales.abs() < 1e-30] = 0.1""")
q = sub(q, """            apply_out_scales, weight_r, _, su, sv = regularize(
                weight, su, sv, qa, verbose, H_diag, None, skip_g_scale = True)""",
"""            qa["pooled_in_scales"] = H_datas[t].get("pooled_in_scales")
            apply_out_scales, weight_r, _, su, sv = regularize(
                weight, su, sv, qa, verbose, H_diag, None, skip_g_scale = True)
            qa.pop("pooled_in_scales", None)""")
q = sub(q, 'not quant_args.get("no_refit")', 'not quant_args.get("no_refit") and not os.environ.get("EXL3_NO_REFIT")')
q = sub(q, 'not qa.get("no_refit")', 'not qa.get("no_refit") and not os.environ.get("EXL3_NO_REFIT")')
if "\nimport os" not in q: q = "import os\n" + q
open("quantize.py", "w").write(q)

c = open("convert_model.orig.py").read()
c = sub(c, """    if capture_H is None:
        return [[linear] for linear in linears]

    groups = []
    shared = {}""", """    if capture_H is None:
        return [[linear] for linear in linears]
    if os.environ.get("EXL3_POOLED_SU"):
        pool_expert_in_scales(linears, strategy, capture_H)

    groups = []
    shared = {}""")
c = sub(c, "def group_quant_linears(", '''def pool_expert_in_scales(linears, strategy, capture_H):
    """EXL3_POOLED_SU: one input-channel scale for all routed gate/up projections sharing a Hessian, the RMS of
    the rows of W / out_scales pooled over all of them (regularize() scales each weight by its own otherwise).
    The output Hadamard is orthonormal, so this is exactly the pooled version of regularize's block_rms"""
    import re
    from ..modules.quant.exl3_lib.quantize import block_rms
    pools = {}
    for l in linears:
        if strategy[l.key] != 16 and l.qmap in capture_H and re.search(r"\\.mlp\\.experts\\.\\d+\\.(gate|up)_proj$", l.key):
            pools.setdefault(l.qmap, []).append(l)
    for qmap, ls in pools.items():
        if len(ls) < 2 or "pooled_in_scales" in capture_H[qmap]:
            continue
        dev = torch.device("cuda", torch.cuda.current_device())
        sq, n = None, 0
        for l in ls:
            inner = l.inner
            w = inner.dequant_weight(dev) if hasattr(inner, "dequant_weight") else inner.get_weight_tensor().to(dev)
            w = w.float()
            oc = block_rms(w, dim = 0, keepdim = True)
            m = oc.mean()
            if m > 1e-30:
                oc /= m
            oc[oc.abs() < 1e-30] = 0.1
            r = (w / oc).square().sum(dim = 1)
            sq = r if sq is None else sq + r
            n += w.shape[1]
            del w, oc
        capture_H[qmap]["pooled_in_scales"] = (sq / n).sqrt().view(-1, 1).cpu()
        print(f" -- Pooled gate/up input scales over {len(ls)} tensors")


def group_quant_linears(''')
c = sub(c, '        "seed": idx,', '        "seed": idx + 1000 * int(os.environ.get("EXL3_SEED_OFFSET", "0")),')
if "\nimport os" not in c: c = "import os\n" + c
open("convert_model.py", "w").write(c)
print("ok")
