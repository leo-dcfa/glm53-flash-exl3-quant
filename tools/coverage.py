"""Expert coverage: how many calibration tokens the router sends to each routed expert, per MoE layer.

Runs the source model layer by layer (as exllamav3's eval/model_diff.py does) and wraps every BlockSparseMLP's
routing function to count its top-k picks. The bundled calibration text is always counted, split by source file;
calibration files given as name=path (packed token files, as convert.py --cal_data reads) are counted too.
Usage, in the image: python tools/coverage.py <model dir> <out.pt> [name=cal.safetensors ...]
"""
import sys, os, torch
sys.path.insert(0, "/opt/exllamav3")
from exllamav3 import Config, Model, Tokenizer
from exllamav3.conversion import calibration_data as cd
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

torch.set_grad_enabled(False)
model_dir, out_path, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
dev = torch.device("cuda:0")
config = Config.from_directory(model_dir); config.override_dynamic_seq_len(2048)
tok = Tokenizer.from_config(config); model = Model.from_config(config)

# The bundled calibration, rebuilt as get_default_calibration() builds it, each row tagged with its source file
rows, tags = [], []
data_dir = os.path.join(os.path.dirname(cd.__file__), "standard_cal_data")
files = [("c4.utf8", 20, cd.shuffle_lines), ("code.utf8", 20, cd.split_raw), ("multilingual.utf8", 10, cd.shuffle_lines),
         ("technical.utf8", 10, cd.split_raw), ("wiki.utf8", 50, cd.split_wiki), ("tiny.utf8", 5, cd.split_tiny),
         (None, 20, cd.random_data)]
dist_sum = sum(w for _, w, _ in files); n = 0
for fn, w, proc in files:
    target = max(1, int(w / dist_sum * 250)) if fn else max(1, 250 - n)
    text = open(os.path.join(data_dir, fn), encoding = "utf8").read() if fn else None
    r = proc(text, target, 2048, tok); n += len(r)
    rows += r; tags += ["stock:" + (fn or "random").split(".")[0]] * len(r)
for spec in extra:
    name, path = spec.split("=", 1)
    r = cd.get_file_calibration({"cal_data": path, "cal_rows": 10 ** 9, "cal_cols": 2048}, tok)
    rows += r; tags += [name] * len(r)
names = sorted(set(tags)); tag_idx = [names.index(t) for t in tags]
print("rows:", {t: tags.count(t) for t in names}, "tokens:", sum(r.shape[-1] for r in rows), flush = True)

counts = {}                                               # MoE layer key -> [sources, experts] token counts
cur = {"tag": 0}
def wrap(m):
    if getattr(m, "_cov", False): return
    fn = m.routing_fn
    def counted(bsz, cfg, z, params, _fn = fn, _m = m):
        sel, w = _fn(bsz, cfg, z, params)
        c = counts.setdefault(_m.key, torch.zeros(len(names), _m.num_experts, dtype = torch.long))
        c[cur["tag"]] += torch.bincount(sel.flatten().long().cpu(), minlength = _m.num_experts)
        return sel, w
    m.routing_fn = counted; m._cov = True
def walk(m):
    if isinstance(m, BlockSparseMLP) and m.routing_gate is not None: wrap(m)
    for s in m.modules: walk(s)

# Hidden states take ~65 KB per token on GLM-5.3 Flash (hyper-connections widen the residual), so the rows go
# through the model in chunks of COV_CHUNK_TOKENS (default 500k, ~33 GB); each chunk reloads every layer.
chunk_tokens = int(os.environ.get("COV_CHUNK_TOKENS", 500000))
chunks, c, t = [], [], 0
for i, r in enumerate(rows):
    if c and t + r.shape[-1] > chunk_tokens: chunks.append(c); c, t = [], 0
    c.append(i); t += r.shape[-1]
if c: chunks.append(c)
for ci, chunk in enumerate(chunks):
    params = [{} for _ in chunk]
    states = [model.prepare_inputs(rows[i], p) for i, p in zip(chunk, params)]
    for idx, module in enumerate(model.modules):
        if module == model.modules[-1]: break             # the head: no routing
        config.stc.begin_deferred_load(); module.load(dev if not module.caps.get("prefer_cpu") else "cpu"); config.stc.end_deferred_load()
        walk(module)
        for b in range(len(states)):
            cur["tag"] = tag_idx[chunk[b]]; params[b]["dev_cache"] = None
            s = module.prepare_for_device(states[b], params[b])
            states[b] = module.forward(s, params[b]).clone()
        module.unload(); torch.cuda.empty_cache()
    del states
    print(f"chunk {ci + 1}/{len(chunks)} done ({len(chunk)} rows), MoE layers counted: {len(counts)}", flush = True)
torch.save({"names": names, "counts": counts, "rows": {t: tags.count(t) for t in names}}, out_path)
print("COVERAGE SAVED", out_path, flush = True)
