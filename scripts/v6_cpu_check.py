# v5 vs v6 on 256 real TT electrons (CPU): finite, gradients, trimmed == padded, alone == in batch. Run from repo root.
import glob, sys, torch, numpy as np
sys.path.insert(0, 'weaver')
from weaver.utils.dataset import SimpleIterDataset
from weaver.utils.import_tools import import_module
f = sorted(glob.glob('/eos/cms/store/group/cmst3/group/deepjet/LeptonParT/trainingTest_v1/TTtoLNu2Q*/*/*/0000/tree_*.root'))[:1]
ds = SimpleIterDataset({'tt': f}, 'data/electron_ParT_v6.yaml', for_training=True, load_range_and_fraction=((0, 0.05), 1, 1), fetch_by_files=True, fetch_step=1)
dc = ds.config
X, y = [], []
for i, (x, lab, _) in enumerate(ds):
    X.append(x); y.append(lab[dc.label_names[0]])
    if i == 255: break
inp = [torch.tensor(np.stack([x[k] for x in X])) for k in dc.input_names]
lab = torch.tensor(np.array(y)).long()
torch.manual_seed(0)
res = {}
for net in ('v5', 'v6'):
    W = import_module(f'networks/ParT_electron_{net}.py', 'w' + net)
    m, _ = W.get_model(dc)
    m.train()
    out = m(*inp); loss = torch.nn.functional.cross_entropy(out, lab); loss.backward()
    nog = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    print(net, 'params %.3f M' % (sum(p.numel() for p in m.parameters()) / 1e6), 'loss', float(loss), 'finite', bool(torch.isfinite(out).all()), 'no-grad params:', nog)
    if net == 'v6':
        m.eval()
        with torch.no_grad():
            a = m(*inp)  # trimmed to batch max (cut)
            m.cut = False
            for t in m.trimmers.values(): t.enabled = False
            b = m(*inp)  # full padded length
        print('v6 eval trimmed vs padded max|diff| logits', float((a - b).abs().max()))
        m.cut = True
        for t in m.trimmers.values(): t.enabled = True
        with torch.no_grad():
            full = m(*inp)
            d = max(float((m(*[t[i:i + 1] for t in inp]) - full[i:i + 1]).abs().max()) for i in range(0, 256, 16))
        print('v6 single electron alone vs in batch max|diff| logits', d)
        L = [int((inp[dc.input_names.index(k)][:, 0] > 0.5).sum(-1).max()) for k in ('rh_mask', 'rho_mask', 'hh_mask', 'es_mask')]
        print('batch max lengths RH RHO HH ES', L, 'joint', sum(L))
