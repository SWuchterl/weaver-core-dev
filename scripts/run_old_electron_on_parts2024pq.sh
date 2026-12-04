#!/bin/bash
# Test the old electron models (own yaml = own inputs and scaling, + test observers) on the ParTSamples2024 Parquet
# test groups of run_electron_v5.sh (dy1-3, tt1-3; batches TESTBATCH, default *0). GPU: GPU (0). Run from the repo root.
DATASET=parts2024pq LEPTON=electron NET=v5aux3 RUNTAG=groups_only source run_electron_v5.sh none > /dev/null   # sets GROUPS_TEST only
for job in "v5aux3 electron_ParT_v5aux3_oldscale_pqtest electron_ParT_v5aux3.ddp2-bs1024-lr2p50e-04.nepoch20.parts2024.test1" \
           "v5aux electron_ParT_v5aux_v3_pqtest electron_ParT_v5aux.ddp2-bs1024-lr2p50e-04.nepoch20.fromjules_v3.test1"; do
    set -- $job
    O=$3.on_parts2024pq
    mkdir -p logs/$O predict/$O
    CUDA_VISIBLE_DEVICES=${GPU:-0} python3 weaver/weaver/train.py --gpus 0 --network-config networks/ParT_electron_$1.py \
        --data-config ./data/$2.yaml --model-prefix model/$3/net --num-workers ${NWORKERS:-10} --fetch-step 1 --data-split-num 20 \
        --prefetch-factor 1 --batch-size 2048 --use-amp --run-mode test --data-test $GROUPS_TEST \
        --predict-output predict/$O/pred.root --log-file logs/$O/test.log > logs/$O/test.nohup 2>&1
    echo "$(date '+%F %T') done $O rc $?"
done
