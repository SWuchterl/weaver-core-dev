#!/bin/bash
# Evaluate the old electron models (own yaml = own inputs and scaling) on the ParTSamples2024 test slice.
R=root://maite.iihe.ac.be:1094//pnfs/iihe/cms/store/group/CustomNanoAODv15/ParTSamples2024
TEST="tt:$R/TTtoLNu2Q*/*/261021_181650/0000/tree_*0.root dy:$R/DYto2E*/*/*/0000/tree_*0.root"
B=ddp2-bs1024-lr2p50e-04.nepoch20
for job in "v5aux electron_ParT_v5aux_v3 electron_ParT_v5aux.$B.fromjules_v3.test1" \
           "v5aux electron_ParT_v5aux.noParTLL electron_ParT_v5aux.$B.trainingTest_v1.test1" \
           "v5 electron_ParT_v5.noParTLL electron_ParT_v5.$B.trainingTest_v1.test1"; do
    set -- $job
    O=$3.on_parts2024
    mkdir -p logs/$O predict/$O
    CUDA_VISIBLE_DEVICES=0 python3 weaver/weaver/train.py --gpus 0 --network-config networks/ParT_electron_$1.py \
        --data-config ./data/$2.yaml --model-prefix model/$3/net --num-workers 10 --fetch-step 0.015 --data-split-num 10 \
        --prefetch-factor 1 --batch-size 1024 --use-amp --run-mode test --data-test $TEST \
        --predict-output predict/$O/pred.root --log-file logs/$O/test.log > logs/$O/test.nohup 2>&1
    echo "$(date '+%F %T') done $O rc $?"
done
