"""ONNX closure: torch (for_inference) vs onnxruntime on real test electrons. Exit 1 if max |diff| > 1e-3.
Usage: python3 scripts/onnx_closure.py <network.py> <data yaml> <state.pt> <model.onnx> <file list .txt>"""
import sys
import numpy as np, onnxruntime as ort, torch
sys.path.insert(0, "weaver")
from weaver.utils.dataset import SimpleIterDataset
from weaver.utils.import_tools import import_module

net, yaml, state, onx, flist = sys.argv[1:6]
f = [l.strip() for l in open(flist) if l.strip()][:8]
ds = SimpleIterDataset({"t": f}, yaml, for_training=False, load_range_and_fraction=((0, 1), 1, 1), fetch_by_files=True, fetch_step=1)
X = []
for i, (x, _, _) in enumerate(ds):
    X.append(x)
    if i == 1999: break
dc = ds.config
inp = {k: np.stack([x[k] for x in X]).astype(np.float32) for k in dc.input_names}
m, info = import_module(net, "closure").get_model(dc, for_inference=True)
m.load_state_dict(torch.load(state, map_location="cpu")); m.eval()
with torch.no_grad():
    ref = m(*[torch.from_numpy(inp[k]) for k in dc.input_names]).numpy()
so = ort.SessionOptions(); so.intra_op_num_threads = 4
s = ort.InferenceSession(onx, so, providers=["CPUExecutionProvider"])
out = s.run(None, {i.name: inp[i.name] for i in s.get_inputs()})[0]  # the export drops inputs the model does not use
d = np.abs(out - ref).max()
print(f"ONNX closure on {len(X)} electrons ({len(f)} files of {flist}): output {out.shape}, max |torch - ORT| = {d:.3g}")
print("ONNX_CLOSURE", "OK" if d < 1e-3 else "FAILED")
sys.exit(0 if d < 1e-3 else 1)
