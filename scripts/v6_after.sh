#!/bin/bash
# waits for the v6 training + last validation, then test (GPU 0), export, branch check of the prediction files
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
while pgrep -f "run-mode train.*electron_ParT_v6.ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1.test1" > /dev/null; do sleep 120; done
until grep -q "Epoch #19: Current validation metric" logs/electron_ParT_v6.ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1.test1/val.log 2>/dev/null; do sleep 120; done
pkill -f "run-mode val.*electron_ParT_v6.ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1.test1"; sleep 30
GPUS=0 NET=v6 source run_electron_v5.sh test > /tmp/claude-108742/-afs-cern-ch-work-s-sewuchte-private-LeptonID-TrainingCode-weaver-core-dev/e57a92b9-16ce-4bc0-8d85-2e0608f1cc0c/scratchpad/v6/test.out 2>&1
NET=v6 source run_electron_v5.sh export > /tmp/claude-108742/-afs-cern-ch-work-s-sewuchte-private-LeptonID-TrainingCode-weaver-core-dev/e57a92b9-16ce-4bc0-8d85-2e0608f1cc0c/scratchpad/v6/export.out 2>&1
python3 - > /tmp/claude-108742/-afs-cern-ch-work-s-sewuchte-private-LeptonID-TrainingCode-weaver-core-dev/e57a92b9-16ce-4bc0-8d85-2e0608f1cc0c/scratchpad/v6/branchcheck.out 2>&1 <<'PY'
import uproot, numpy as np, glob
for f in sorted(glob.glob('predict/electron_ParT_v6.ddp2-bs1024-lr2p50e-04.nepoch20.trainingTest_v1.test1/pred_*.root')):
    t = uproot.open(f)['Events']; bad = []
    for k in t.keys():
        try:
            a = t[k].array(library='np')
            if a.dtype.kind == 'f' and not np.isfinite(a).all(): bad.append(k + '(nan)')
        except Exception: bad.append(k)
    print(f.split('/')[-1], t.num_entries, len(t.keys()), 'bad:', bad)
PY
echo done > /tmp/claude-108742/-afs-cern-ch-work-s-sewuchte-private-LeptonID-TrainingCode-weaver-core-dev/e57a92b9-16ce-4bc0-8d85-2e0608f1cc0c/scratchpad/v6/after.done
