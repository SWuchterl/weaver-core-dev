
import sys, time, torch
sys.path.insert(0, ".")
torch.set_num_threads(1)
from weaver.utils.data.config import DataConfig
from weaver.utils.import_tools import import_module

variant, shape = sys.argv[1], sys.argv[2]

LENS = {
    "padded": dict(pf=60, lt=6, sv=6, rh=100, lepton=1),
    "real":   dict(pf=36, lt=1, sv=1, rh=72,  lepton=1),
}[shape]

def make_branch_tensors(dc, prefix, length):
    feat_dim = len(dc.input_dicts[f"{prefix}_features"])
    vec_dim = len(dc.input_dicts[f"{prefix}_vectors"])
    x = torch.randn(1, feat_dim, length)
    v = torch.randn(1, vec_dim, length)
    mask = torch.ones(1, 1, length)
    return x, v, mask

def build(yaml_path, module_path, module_name, **get_model_kwargs):
    dc = DataConfig.load(yaml_path, load_observers=False, load_reweight_info=False)
    mod = import_module(module_path, module_name)
    model, _ = mod.get_model(dc, for_inference=True, trim=False, **get_model_kwargs)
    prefixes = list(dict.fromkeys(n.split("_")[0] for n in dc.input_names if n.endswith("_features")))
    args = []
    for p in prefixes:
        args += list(make_branch_tensors(dc, p, LENS[p]))
    return model, tuple(args)

if variant == "no_rechit":
    model, args = build("data/electron_ParT_unwnone.yaml", "networks/ParT.py", "v1mod")
elif variant == "v1":
    model, args = build("data/electron_ParT_unwnone_withRH.yaml", "networks/ParT.py", "v1mod")
elif variant == "v2large":
    model, args = build("data/electron_ParT_unwnone_withRHv2.yaml", "networks/ParT_electron_v2.py", "v2mod")
elif variant == "v2small_noLT":
    model, args = build("data/electron_ParT_unwnone_withRHv2_noLT.yaml", "networks/ParT_electron_v2.py", "v2mod",
                         embed_dims=[192, 256, 192], num_heads=8, num_layers=8)
elif variant == "v2small_noSV":
    model, args = build("data/electron_ParT_unwnone_withRHv2_noSV.yaml", "networks/ParT_electron_v2.py", "v2mod",
                         embed_dims=[192, 256, 192], num_heads=8, num_layers=8)
else:
    raise ValueError(variant)

model.eval()
with torch.no_grad():
    for _ in range(20):
        model(*args)
    times = []
    for _ in range(150):
        t0 = time.perf_counter()
        model(*args)
        times.append(time.perf_counter() - t0)
ms_min = min(times) * 1000.0
ms_avg = (sum(times) / len(times)) * 1000.0
print(f"RESULT {ms_min:.3f} {ms_avg:.3f}")
