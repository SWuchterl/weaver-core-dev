"""CPU ONNX cost of the trainingTest_v1 models: onnxruntime, 1 thread, batch 1, 300 TT test-slice electrons (tree_3.root),
each electron at its true collection lengths and padded to the yaml caps. Also MFLOP, file size, RSS and ONNX vs torch closure.
Run from the repo root (one subprocess per model, so the RSS numbers do not mix):
    OMP_NUM_THREADS=1 python plots_electron/v5_trainingTest_v1/onnx_timing.py
"""
import csv, glob, os, subprocess, sys, time
import numpy as np

T = "ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1"
MODELS = {  # name: (model dir, yaml, network config, extra model options)
    "S": (f"model/electron_ParT_S.{T}.test1", "data/electron_ParT_S.yaml", "networks/ParT_electron_S.py", {}),
    "v5": (f"model/electron_ParT_v5.{T}.test1", "data/electron_ParT_v5.yaml", "networks/ParT_electron_v5.py", {}),
    "v6": (f"model/electron_ParT_v6.{T}.test1", "data/electron_ParT_v6.yaml", "networks/ParT_electron_v6.py", {}),
    "v2base": (f"model/electron_ParT_v2base.{T}.test1", "data/electron_ParT_v2base.yaml", "networks/ParT_electron_v2base.py", {}),
    "R0": (f"model/electron_ParT_v5.{T}.r0.test1", "data/electron_ParT_v5.yaml", "networks/ParT_electron_v5.py",
           dict(use_ecal_encoder=False, use_hcal=False, use_es=False)),
}
N = 300
F = sorted(glob.glob("/eos/cms/store/group/cmst3/group/deepjet/LeptonParT/trainingTest_v1/TTtoLNu2Q*/*/*/0000/tree_3.root"))
OUT = os.path.dirname(os.path.abspath(__file__))


def electrons(yaml):
    import torch
    from weaver.utils.dataset import SimpleIterDataset
    ds = SimpleIterDataset({"tt": F}, yaml, for_training=False, load_range_and_fraction=((0, 1), 1, 1), fetch_by_files=True, fetch_step=1)
    X, _, Z = next(iter(torch.utils.data.DataLoader(ds, batch_size=N, num_workers=0)))
    true, padded = [], []
    for i in range(N):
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
    return true, padded, Z["event_no"].numpy().astype(np.int64), ds.config


def one(name):
    import onnxruntime as ort, torch
    from torch.utils.flop_counter import FlopCounterMode
    from weaver.utils.import_tools import import_module
    d, yaml, netcfg, opts = MODELS[name]
    true, padded, ev, dc = electrons(yaml)
    assert np.all(ev % 10 == 9), "not the test slice"
    rss = lambda: int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20  # noqa: E731
    r0 = rss()
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    s = ort.InferenceSession(f"{d}/model.onnx", so, providers=["CPUExecutionProvider"])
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
    m.load_state_dict(torch.load(f"{d}/net_best_epoch_state.pt", map_location="cpu")); m.eval()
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
                mflop_mean=np.mean(fl) if fl else float('nan'), onnx_MB=os.path.getsize(f"{d}/model.onnx") / 2**20, rss_session_MB=r1 - r0,
                rss_after_runs_MB=r2 - r0, closure_onnx_vs_torch=np.abs(on - pt).max(), closure_padded_vs_true=np.abs(op - on).max(),
                input_objects_mean=ntok, first_event=int(ev[0]), last_event=int(ev[-1]))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("ROW", repr(one(sys.argv[1])), flush=True)
        sys.exit()
    rows = []
    for name in MODELS:
        r = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        line = [x for x in r.stdout.splitlines() if x.startswith("ROW ")]
        if not line:
            sys.exit(f"{name} failed:\n{r.stderr[-3000:]}")
        rows.append(eval(line[0][4:], {"np": np, "nan": float("nan")}))
        print({k: (round(float(v), 7) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    with open(os.path.join(OUT, "onnx_timing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{float(v):.4g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
