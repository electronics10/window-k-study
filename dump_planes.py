"""dump_planes.py -- one d=0 plane (true scatter, prompts, k7 and k1 predictions) for a few
test runs, for the diagnosis figures. Writes results/diag/planes_<run>.npz (small)."""
import json, sys
from pathlib import Path
import numpy as np
import mcgpu_pet_wrapper as mpw
from scatter_ml.predict import load_model, predict_scatter_from_prompts
from scatter_ml.representation import build_geometry
HERE = Path(__file__).resolve().parent
split = json.loads((HERE / "runs/split.json").read_text())
test = {Path(p).name: Path(p) for p in split["test"]}
cfg = mpw.load_config(next(iter(test.values())) / "config.json")
geom = build_geometry(cfg)
seg = geom.segments[0]; plane = int(seg[len(seg) // 2])
models = {m: load_model(HERE / "runs" / m / "best.pt") for m in ("k1", "k7")}
for name in sys.argv[1:]:
    t = np.load(HERE / "cache_merged" / name / "trues_merged.npy").astype(np.float32)
    s = np.load(HERE / "cache_merged" / name / "scatter_merged.npy").astype(np.float32)
    p_o = geom.unmerge(t + s)
    out = {"true": s[plane], "trues": t[plane], "plane": plane}
    for m, (model, dev, meta) in models.items():
        out[m] = geom.merge(predict_scatter_from_prompts(p_o, cfg, model, window_k=meta["window_k"], device=dev))[plane]
    np.savez_compressed(HERE / "results" / "diag" / f"planes_{name}.npz", **out)
    print(name, "ok", flush=True)
