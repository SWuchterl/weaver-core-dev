#!/bin/bash
# Test the trial electron models (own yaml = own inputs and scaling, *_pqtest = + test observers, no ParTLL) on the
# ParTSamples2024 Parquet test groups of run_electron_v5.sh (dy1-3, tt1-3; batches TESTBATCH, default *0).
# 4 lanes, one per GPU (GPUS="0 1 2 3"); output predict/<model>.on_parts2024pq/. Run from the repo root, GPUs free.
TESTLISTS=${TESTLISTS:-data/filelists/test_parts2024pq_electron_batchX0_20261026}  # frozen test lists, the same as for all final tests
DATASET=parts2024pq LEPTON=electron NET=v5aux3 RUNTAG=groups_only TESTLISTS=$TESTLISTS source run_electron_v5.sh none > /dev/null   # sets GROUPS_TEST
B=ddp2-bs1024-lr2p50e-04.nepoch20
# net yaml model-dir model-options
JOBS=(
"v5 v5_pqtest electron_ParT_v5.$B.trainingTest_v1.test1 -"
"v5 v5_pqtest electron_ParT_v5.$B.trainingTest_v1.seedB -"
"v5 v5_pqtest electron_ParT_v5.$B.trainingTest_v1.half -"
"v5 v5_long_pqtest electron_ParT_v5.$B.trainingTest_v1.long -"
"v5 v5_pqtest electron_ParT_v5.$B.trainingTest_v1.r0.test1 -o:use_ecal_encoder:False:-o:use_hcal:False:-o:use_es:False"
"v5 v5_pqtest electron_ParT_v5.$B.trainingTest_v1.ecal.test1 -o:use_hcal:False:-o:use_es:False"
"v5 v5_pqtest electron_ParT_v5.$B.trainingTest_v1.noes.test1 -o:use_es:False"
"v2base v2base_pqtest electron_ParT_v2base.$B.trainingTest_v1.test1 -"
"v2base v2base_pqtest electron_ParT_v2base.$B.trainingTest_v1.seedB -"
"v2base v2base_pqtest electron_ParT_v2base.$B.trainingTest_v1.half -"
"v2base v2base_noLT_pqtest electron_ParT_v2base.$B.trainingTest_v1.noLT -"
"S S_pqtest electron_ParT_S.$B.trainingTest_v1.test1 -"
"v6 v6_pqtest electron_ParT_v6.$B.trainingTest_v1.test1 -"
"v5aux v5aux_pqtest electron_ParT_v5aux.$B.trainingTest_v1.test1 -"
"v5auxdscb v5auxdscb_pqtest electron_ParT_v5auxdscb.$B.trainingTest_v1.test1 -"
"v5auxmdmm v5auxmdmm_pqtest electron_ParT_v5auxmdmm.$B.trainingTest_v1.test1 -"
"v5aux3 v5aux3_oldscale_pqtest electron_ParT_v5aux3.$B.parts2024.test1 -"
)
lane() {  # lane index, GPU
    local first=$1 gpu=$2
    for ((j = first; j < ${#JOBS[@]}; j += NL)); do
        set -- ${JOBS[$j]} "$gpu"
        O=$3.on_parts2024pq; OPTS=$([ "$4" = - ] || echo "$4" | tr ':' ' ')
        [ -s predict/$O/pred_tt3.root ] && { echo "skip $O (done)"; continue; }
        mkdir -p logs/$O predict/$O
        CUDA_VISIBLE_DEVICES=$5 python3 weaver/weaver/train.py --gpus 0 --network-config networks/ParT_electron_$1.py \
            --data-config ./data/electron_ParT_$2.yaml $OPTS --model-prefix model/$3/net --num-workers ${NWORKERS:-6} \
            --fetch-step 1 --data-split-num 20 --prefetch-factor 1 --batch-size 2048 --use-amp --run-mode test \
            --data-test $GROUPS_TEST --predict-output predict/$O/pred.root --log-file logs/$O/test.log > logs/$O/test.nohup 2>&1
        echo "$(date '+%F %T') GPU $5 done $O rc $? errors $(grep -c Traceback logs/$O/test.nohup)"
    done
}
k=0; G=(${GPUS:-0 1 2 3}); NL=${#G[@]}
for g in ${GPUS:-0 1 2 3}; do lane $k $g & k=$((k + 1)); done
wait
