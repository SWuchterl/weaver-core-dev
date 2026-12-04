# v5 vs v6 random-weight ONNX export (weaver-like, legacy exporter): ORT vs torch at true and padded lengths, CPU ms. Arg: output dir.
import glob, sys, time, torch, numpy as np, onnxruntime as ort
sys.path.insert(0, 'weaver')
from weaver.utils.dataset import SimpleIterDataset
from weaver.utils.import_tools import import_module
D = sys.argv[1]
f = sorted(glob.glob('/eos/cms/store/group/cmst3/group/deepjet/LeptonParT/trainingTest_v1/TTtoLNu2Q*/*/*/0000/tree_*.root'))[:1]
ds = SimpleIterDataset({'tt': f}, 'data/electron_ParT_v6.yaml', for_training=False, load_range_and_fraction=((0, 0.05), 1, 1), fetch_by_files=True, fetch_step=1)
dc = ds.config
X = []
for i, (x, _, _) in enumerate(ds):
    X.append(x)
    if i == 199: break
torch.manual_seed(0)
res = {}
for net in ('v5', 'v6'):
    W = import_module(f'networks/ParT_electron_{net}.py', 'w' + net)
    m, info = W.get_model(dc, for_inference=True)
    m.eval()
    ex = tuple(torch.tensor(X[0][k][None]) for k in dc.input_names)
    p = f'{D}/{net}.onnx'
    torch.onnx.export(m, ex, p, input_names=info['input_names'], output_names=info['output_names'],
                      dynamic_axes=info['dynamic_axes'], opset_version=17, dynamo=False)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
    diffs, ts = [], []
    for x in X:
        # true lengths: cut each padded collection to its real count (at least 1)
        feed = {}
        for k in dc.input_names:
            a = x[k][None]
            g = k.split('_')[0]
            if not k.startswith('lepton_'):
                n = max(1, int((x[g + '_mask'][0] > 0.5).sum()))
                a = a[..., :n]
            feed[k] = np.ascontiguousarray(a)
        t0 = time.perf_counter(); o = s.run(None, feed)[0]; ts.append(time.perf_counter() - t0)
        with torch.no_grad():
            r = m(*[torch.tensor(x[k][None]) for k in dc.input_names]).numpy()
        op = s.run(None, {k: np.ascontiguousarray(x[k][None]) for k in dc.input_names})[0]
        with torch.no_grad():
            rt = m(*[torch.tensor(feed[k]) for k in dc.input_names]).numpy()
        diffs.append((np.abs(o - r).max(), np.abs(op - r).max(), np.abs(rt - r).max()))
    print(net, 'max|diff| onnx-true/torch-pad %.1e onnx-pad/torch-pad %.1e torch-true/torch-pad %.1e' % tuple(np.max(diffs, 0)), 'ms mean %.2f p90 %.2f' % (1e3 * np.mean(ts[20:]), 1e3 * np.percentile(ts[20:], 90)))
