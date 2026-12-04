"""CPU ONNX cost on the 2024 test set (same method as plots_electron/v5_trainingTest_v1/onnx_timing.py): onnxruntime,
1 thread, batch 1, 300 TTtoLNu2Q test electrons (batch 0, shard 0 of all 12 class/pT folders = natural class mix, fixed seed),
true collection lengths and padded to the yaml caps; also MFLOP, file size, RSS and ONNX vs torch closure.
Run from the repo root, CPU only, on an idle node:
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python plots_electron/v5aux3_full1/onnx_timing_2024.py
"""
import csv, glob, os, subprocess, sys, time
import numpy as np

T = "ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1"
P = "ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq"
V5 = ("data/electron_ParT_v5_pqtest.yaml", "networks/ParT_electron_v5.py")
# name: (onnx file, state file, yaml, network config, extra model options)
MODELS = {
    "v5aux3 full1 (ep. 39)": (f"model/electron_ParT_v5aux3.{P}.full1/epoch39/model.onnx", f"model/electron_ParT_v5aux3.{P}.full1/net_epoch-39_state.pt",
                              "data/electron_ParT_v5aux3_pqtest.yaml", "networks/ParT_electron_v5aux3.py", {}),
    "ID only (ep. 37)": (f"model/electron_ParT_v5aux3idonly.{P}.full1/epoch37/model.onnx", f"model/electron_ParT_v5aux3idonly.{P}.full1/net_epoch-37_state.pt",
                         "data/electron_ParT_v5aux3idonly_pqtest.yaml", "networks/ParT_electron_v5aux3idonly.py", {}),
    "v5": (f"model/electron_ParT_v5.{T}.test1/model.onnx", f"model/electron_ParT_v5.{T}.test1/net_best_epoch_state.pt", *V5, {}),
    "ECAL encoder only": (f"model/electron_ParT_v5.{T}.ecal.test1/model.onnx", f"model/electron_ParT_v5.{T}.ecal.test1/net_best_epoch_state.pt", *V5,
                          dict(use_hcal=False, use_es=False)),
    "v5 no ES": (f"model/electron_ParT_v5.{T}.noes.test1/model.onnx", f"model/electron_ParT_v5.{T}.noes.test1/net_best_epoch_state.pt", *V5, dict(use_es=False)),
    "R0": (f"model/electron_ParT_v5.{T}.r0.test1/model.onnx", f"model/electron_ParT_v5.{T}.r0.test1/net_best_epoch_state.pt", *V5,
           dict(use_ecal_encoder=False, use_hcal=False, use_es=False)),
    "v6": (f"model/electron_ParT_v6.{T}.test1/model.onnx", f"model/electron_ParT_v6.{T}.test1/net_best_epoch_state.pt",
           "data/electron_ParT_v6_pqtest.yaml", "networks/ParT_electron_v6.py", {}),
    "v2base": (f"model/electron_ParT_v2base.{T}.test1/model.onnx", f"model/electron_ParT_v2base.{T}.test1/net_best_epoch_state.pt",
               "data/electron_ParT_v2base_pqtest.yaml", "networks/ParT_electron_v2base.py", {}),
    "S": (f"model/electron_ParT_S.{T}.test1/model.onnx", f"model/electron_ParT_S.{T}.test1/net_best_epoch_state.pt",
          "data/electron_ParT_S_pqtest.yaml", "networks/ParT_electron_S.py", {}),
}
for e in sorted(glob.glob(f"model/electron_ParT_v5aux3binary.{P}.binary/epoch*/model.onnx")):  # binary, once exported
    ep = e.split("/epoch")[1].split("/")[0]
    MODELS[f"binary (ep. {ep})"] = (e, f"model/electron_ParT_v5aux3binary.{P}.binary/net_epoch-{ep}_state.pt",
                                    "data/electron_ParT_v5aux3binary_pqtest.yaml", "networks/ParT_electron_v5aux3binary.py", {})
N, POOL = 300, 4000
LIST = "data/filelists/test_parts2024pq_electron_batchX0_20261026/tt2.txt"
F = [l.strip() for l in open(LIST) if "_batch0_shard0.parquet" in l]
OUT = os.path.dirname(os.path.abspath(__file__))


def electrons(yaml):
    import torch
    from weaver.utils.dataset import SimpleIterDataset
    ds = SimpleIterDataset({"tt": F}, yaml, for_training=False, load_range_and_fraction=((0, 1), 1, 1), fetch_by_files=True, fetch_step=len(F))
    X, _, Z = next(iter(torch.utils.data.DataLoader(ds, batch_size=POOL, num_workers=0)))
    ev = Z["event_no"].numpy().astype(np.int64)
    pick = np.random.default_rng(1).choice(len(ev), size=N, replace=False)
    pick = pick[np.argsort(ev[pick], kind="stable")]  # same electrons for every model, in a fixed order
    true, padded = [], []
    for i in pick:
        t, p = {}, {}
        for k in ds.config.input_names:
            v = X[k][i:i + 1].numpy()
            p[k] = v
            g = k.rsplit("_", 1)[0]
            if v.ndim == 3 and g != "lepton":
                m = X[g + "_mask"][i, 0].numpy() > 0.5
                v = v[..., :int(np.nonzero(m)[0].max()) + 1 if m.any() else 1]
            t[k] = v
        true.append(t)
        padded.append(p)
    return true, padded, ev[pick], ds.config


def one(name):
    import onnxruntime as ort, torch
    from torch.utils.flop_counter import FlopCounterMode
    from weaver.utils.import_tools import import_module
    onx, state, yaml, netcfg, opts = MODELS[name]
    true, padded, ev, dc = electrons(yaml)
    assert np.all(ev % 10 == 9), "not the test slice"
    rss = lambda: int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20  # noqa: E731
    r0 = rss()
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    s = ort.InferenceSession(onx, so, providers=["CPUExecutionProvider"])
    r1 = rss()
    names = [i.name for i in s.get_inputs()]

    def timed(els):
        for e in els[:20]:
            s.run(None, {k: e[k] for k in names})
        t, out = [], []
        for e in els:
            t0 = time.perf_counter(); out.append(s.run(None, {k: e[k] for k in names})[0]); t.append(1e3 * (time.perf_counter() - t0))
        return np.array(t), np.concatenate(out)

    tt, on = timed(true)
    r2 = rss()
    tp, op = timed(padded)
    m, _ = import_module(netcfg, "net").get_model(dc, for_inference=True, **opts)
    m.load_state_dict(torch.load(state, map_location="cpu")); m.eval()
    fl, pt = [], []
    with torch.no_grad():
        for i, e in enumerate(true):
            pt.append(m(*[torch.from_numpy(e[k]) for k in dc.input_names]).numpy())
            if i < 100 and fl is not None:
                try:  # the counter's module tracker needs autograd on (AssertionError under no_grad)
                    with torch.enable_grad(), FlopCounterMode(display=False) as fc:
                        m(*[torch.from_numpy(e[k]) for k in dc.input_names])
                    fl.append(fc.get_total_flops() / 1e6)
                except AssertionError:
                    fl = None
    pt = np.concatenate(pt)
    ntok = np.mean([sum(e[k].shape[-1] for k in names if k.endswith("_mask") and not k.startswith("lepton")) for e in true])
    return dict(model=name, ms_mean=tt.mean(), ms_p50=np.median(tt), ms_p90=np.percentile(tt, 90), ms_padded_mean=tp.mean(),
                mflop_mean=np.mean(fl) if fl else float('nan'), onnx_MB=os.path.getsize(onx) / 2**20, rss_session_MB=r1 - r0,
                rss_after_runs_MB=r2 - r0, params_M=sum(p.numel() for p in m.parameters()) / 1e6,
                closure_onnx_vs_torch=np.abs(on - pt).max(), closure_padded_vs_true=np.abs(op - on).max(),
                input_objects_mean=ntok, first_event=int(ev[0]), last_event=int(ev[-1]))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("ROW", repr(one(sys.argv[1])), flush=True)
        sys.exit()
    print(len(F), "input files", flush=True)
    rows = []
    for name in MODELS:
        r = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        line = [x for x in r.stdout.splitlines() if x.startswith("ROW ")]
        if not line:
            print(f"{name} failed:\n{r.stderr[-3000:]}", flush=True)
            continue
        rows.append(eval(line[0][4:], {"np": np, "nan": float("nan")}))
        print({k: (round(float(v), 7) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    with open(os.path.join(OUT, "onnx_timing_2024.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{float(v):.4g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
