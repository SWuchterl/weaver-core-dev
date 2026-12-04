# v2-small, no SV (input ablation). Same model as the already-evaluated
# v2-small (AUC 0.99792, best of all 5 electron models so far), with the SV
# (secondary vertex) branch dropped entirely (data/electron_ParT_unwnone_withRHv2_noSV.yaml,
# needs `ParticleTransformerTaggerElectronV2(sv_input_dim=None, ...)` support).
# Question: SV is only 6 tokens (~10-15% of total compute by itself), and it
# is the standard heavy-flavor tag -- v2-small's real win over v1 on
# `light vs heavy` (0.95646 vs 0.94994) is a plausible place for SV to matter.
# Expect this to cost more accuracy than it saves in compute; run it to check.
#
# run_electron_v2.sh (the large-dims run) and scripts/train_electron_v2.sh are
# untouched. `--network-option` forces the small dims explicitly, regardless
# of whatever embed_dims/num_heads/num_layers are currently active (commented
# in/out) in networks/ParT_electron_v2.py.
#
# Usage:  source run_electron_v2_noSV.sh smoke              # ~10 min, proves the path
#         source run_electron_v2_noSV.sh train
#         GPUS=0,1,2,3,4,5,6,7 source run_electron_v2_noSV.sh train
#         source run_electron_v2_noSV.sh autorecover | val | test

# ============ GPUs
GPUS=${GPUS:-2,3,4,5}
NGPUS=$(echo $GPUS | tr "," "\n" | wc -l)

# ============ LR, same point as the already-evaluated v2-small run (base
# 0.0005, NOT the 0.0009 base the large-dims run used) -- v2-large's noisy
# gradient norm (median 13.5 vs v2-small's 3.8, see the convergence
# comparison) is consistent with 0.0009 being too aggressive once the model
# gets bigger; these ablations stay at v2-small's own proven-stable point.
#   4 GPU -> 3.54e-4   5 GPU -> 3.95e-4   6 GPU -> 4.33e-4
#   7 GPU -> 4.68e-4   8 GPU -> 5.00e-4
LR=$(awk "BEGIN{printf \"%.2e\", 0.0005*sqrt($NGPUS/8.0)}")
LRTAG=$(echo $LR | tr '.' 'p')

PREFIX=electron_ParT_unwnone_withRHv2_noSV.nlayerDef.Class.ddp${NGPUS}-bs1024-lr${LRTAG}.nepoch50.testrun.v2small.noSV
config=./data/${PREFIX%%.*}.yaml

# ============ pre-create output dirs (races otherwise, see run_electron_v2.sh)
mkdir -p logs/${PREFIX} model/${PREFIX} predict/${PREFIX}

export OMP_NUM_THREADS=4

# ============ model options: force v2-small's dims, independent of the file's
# current (mutable, sometimes-large) defaults
modelopts="--network-option embed_dims [192,256,192] --network-option num_heads 8 --network-option num_layers 8 "

# ============ train options -- same as the v2 rechit runs
trainopts="--num-workers 6 --fetch-step 0.35 --data-split-num 300 --num-epochs 50 "

# ============ val options
valopts="--run-mode val --num-workers 6 --num-epochs 50 --fetch-step 0.35 --data-split-num 300 --log-file logs/${PREFIX}/val.log "
valextopts=""

# ============ test options
testopts="--run-mode test --num-workers 6 --data-split-num 300 "

# ============ batch size -- same as the other v2 runs
bssettings="--batch-size 1024 --start-lr $LR "

# ============ smoke test: short run to prove the path before committing hours
smokeopts="--num-epochs 1 --samples-per-epoch $((300 * 1024)) --samples-per-epoch-val $((30 * 1024)) --data-split-num 400 "

# =========== run

if [ "$1" == "smoke" ]; then
    for g in $(echo $GPUS | tr "," " "); do
        used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "$used" -gt 2000 ]; then
            echo "ERROR: GPU $g already holds ${used} MiB. Pick idle devices, e.g. GPUS=2,3,4,5"
            nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
            return 1 2>/dev/null || exit 1
        fi
    done
    echo "Using $NGPUS GPU(s): $GPUS   start-lr $LR   prefix $PREFIX"
    source scripts/train_electron_v2.sh run $GPUS $modelopts $trainopts $bssettings $smokeopts
fi

if [ "$1" == "train" ]; then
    for g in $(echo $GPUS | tr "," " "); do
        used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "$used" -gt 2000 ]; then
            echo "ERROR: GPU $g already holds ${used} MiB. Pick idle devices, e.g. GPUS=2,3,4,5"
            nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
            return 1 2>/dev/null || exit 1
        fi
    done
    echo "Using $NGPUS GPU(s): $GPUS   start-lr $LR   prefix $PREFIX"
    source scripts/train_electron_v2.sh run $GPUS $modelopts $trainopts $bssettings
fi

if [ "$1" == "autorecover" ]; then
    for g in $(echo $GPUS | tr "," " "); do
        used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "$used" -gt 2000 ]; then
            echo "ERROR: GPU $g already holds ${used} MiB. Pick idle devices, e.g. GPUS=2,3,4,5"
            nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
            return 1 2>/dev/null || exit 1
        fi
    done
    echo "Using $NGPUS GPU(s): $GPUS   start-lr $LR   prefix $PREFIX"
    source scripts/train_electron_v2.sh autorecover $GPUS $modelopts $trainopts $bssettings
fi

# =========== val training
if [ "$1" == "val" ]; then
    source scripts/train_electron_v2.sh run 6 $valopts $valextopts $modelopts $bssettings
fi

# =========== test training
if [ "$1" == "test" ]; then
    source scripts/train_electron_v2.sh run 6 $testopts $modelopts $bssettings
fi
