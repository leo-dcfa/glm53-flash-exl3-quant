# Calibration file "mix": exllamav3's bundled corpus mix (250 x 2048, as convert.py builds it by default) followed
# by the self-sampled trace rows (cal_trace.safetensors from sc_trace.py). Rows keep their own lengths.
# Usage, in the image: python /src/make-mix.py <source model dir> <cal_trace.safetensors> <out cal_mix.safetensors>
#   docker run --rm -v $SRC:/src_model:ro -v $TRACES:/traces -v $PWD:/src:ro $IMAGE \
#     python /src/make-mix.py /src_model /traces/cal_trace.safetensors /traces/cal_mix.safetensors
import sys, torch
from safetensors.torch import load_file, save_file
from exllamav3 import Config, Tokenizer
from exllamav3.conversion.calibration_data import get_default_calibration
tok_dir, trace_path, out_path = sys.argv[1:4]
tokenizer = Tokenizer.from_config(Config.from_directory(tok_dir))
rows = get_default_calibration({"cal_rows": 250, "cal_cols": 2048}, tokenizer)
tr = load_file(trace_path)
cols = 2048
ids = torch.zeros((len(rows) + tr["input_ids"].shape[0], cols), dtype=torch.long)
lengths = torch.zeros((ids.shape[0],), dtype=torch.long)
for i, r in enumerate(rows):
    n = min(cols, r.shape[-1]); ids[i, :n] = r.view(-1)[:n]; lengths[i] = n
off = len(rows)
ids[off:, :tr["input_ids"].shape[1]] = tr["input_ids"][:, :cols]; lengths[off:] = tr["lengths"].clamp(max=cols)
save_file({"input_ids": ids, "lengths": lengths}, out_path)
print(f"{len(rows)} bundled rows + {tr['input_ids'].shape[0]} trace rows -> {out_path}, {int(lengths.sum()):,} tokens")
