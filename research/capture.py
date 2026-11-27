"""Capture what one MoE layer's routed experts really receive in normal inference, for the research tools.

Runs the FP8 source model up to layer L on exllamav3's bundled calibration text (250 rows) plus any packed token files,
and records, at that layer's router, every token's input (fp16), the 8 experts picked and their routing weights, and
which text each token came from. Saved as /q/inverse/cap-<L>.pt (about 8 GB for a million tokens); inverse.py,
lab.py, lab2.py, mkhess.py, mkhess2.py, compareH.py and tune.py read it.
Usage, in the image (with ~/quant mounted at /q): python capture.py <fp8 dir> <layer> [--cal name=path:rows ...]
"""
import sys, os, torch
sys.path.insert(0, "/opt/exllamav3")

src, L = sys.argv[1], int(sys.argv[2])
cals, a = [], sys.argv[3:]
while a: cals.append(a[1]); a = a[2:]
dev = torch.device("cuda:0")
os.makedirs("/q/inverse", exist_ok = True)
cap_path = f"/q/inverse/cap-{L}.pt"
# ---- layer L's expert inputs, router picks and weights (captured once, then reused)
with torch.no_grad():
    if True:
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
print("CAPTURED", cap_path, flush = True)
