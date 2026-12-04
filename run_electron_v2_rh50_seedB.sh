# v2-small, RH=50: SEED REPEAT (study C, noise floor).
#
# Identical to the evaluated "v2-small, RH=50" run (testrun.v2small.rh50: AUC 0.99779): same data config
# (electron_ParT_unwnone_withRHv2_RH50.yaml), small dims, 2 GPUs, LR 2.50e-4, bs 1024 per GPU, 50 epochs.
# Only the random seed differs: weaver sets no fixed seed, so every launch gets a new initialisation and data
# order. The spread between this run and the original is the run-to-run noise for all 2-GPU comparisons
# (RH=50, control, noEcalPair, minRH, noSV, noLT, v4).
#
# Usage (2 GPUs):
#   GPUS=2,3 source run_electron_v2_rh50_seedB.sh train      # ~1 week
#   GPUS=2,3 source run_electron_v2_rh50_seedB.sh autorecover
#   GPUS=2,3 source run_electron_v2_rh50_seedB.sh test       # writes predict/<PREFIX>/pred_tttt.root
#   RUNTAG=v2small.rh50.seedC ...                           # a third seed, if wanted

# ============ GPUs: exactly 2 per run
GPUS=${GPUS:-0,1}
NGPUS=$(echo $GPUS | tr "," "\n" | wc -l)
if [ "$NGPUS" -ne 2 ]; then
    echo "ERROR: this run is defined for 2 GPUs (LR and comparability), got $NGPUS: $GPUS"
    return 1 2>/dev/null || exit 1
fi

# ============ LR: v2-small point (base 0.0005, sqrt scaling with GPU count)
LR=$(awk "BEGIN{printf \"%.2e\", 0.0005*sqrt($NGPUS/8.0)}")
LRTAG=$(echo $LR | tr '.' 'p')

RUNTAG=${RUNTAG:-v2small.rh50.seedB}
PREFIX=electron_ParT_unwnone_withRHv2_RH50.nlayerDef.Class.ddp${NGPUS}-bs1024-lr${LRTAG}.nepoch50.testrun.${RUNTAG}
config=./data/${PREFIX%%.*}.yaml

# ============ pre-create output dirs (races otherwise, see run_electron_v2.sh)
mkdir -p logs/${PREFIX} model/${PREFIX} predict/${PREFIX}

export OMP_NUM_THREADS=4

# ============ model options: force v2-small's dims
modelopts="--network-option embed_dims [192,256,192] --network-option num_heads 8 --network-option num_layers 8 "

trainopts="--num-workers 6 --fetch-step 0.35 --data-split-num 300 --num-epochs 50 "
valopts="--run-mode val --num-workers 6 --num-epochs 50 --fetch-step 0.35 --data-split-num 300 --log-file logs/${PREFIX}/val.log "
valextopts=""
testopts="--run-mode test --num-workers 6 --data-split-num 300 "
bssettings="--batch-size 1024 --start-lr $LR "
smokeopts="--num-epochs 1 --samples-per-epoch $((300 * 1024)) --samples-per-epoch-val $((30 * 1024)) --data-split-num 400 "

_check_gpus() {
    for g in $(echo $GPUS | tr "," " "); do
        used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "$used" -gt 2000 ]; then
            echo "ERROR: GPU $g already holds ${used} MiB. Pick idle devices with GPUS=a,b"
            nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
            return 1
        fi
    done
    echo "Using $NGPUS GPU(s): $GPUS   start-lr $LR   prefix $PREFIX   config $config"
}

# =========== run
if [ "$1" == "smoke" ]; then
    _check_gpus || { return 1 2>/dev/null || exit 1; }
    source scripts/train_electron_v2.sh run $GPUS $modelopts $trainopts $bssettings $smokeopts
fi

if [ "$1" == "train" ]; then
    _check_gpus || { return 1 2>/dev/null || exit 1; }
    source scripts/train_electron_v2.sh run $GPUS $modelopts $trainopts $bssettings
fi

if [ "$1" == "autorecover" ]; then
    _check_gpus || { return 1 2>/dev/null || exit 1; }
    source scripts/train_electron_v2.sh autorecover $GPUS $modelopts $trainopts $bssettings
fi

# =========== val / test on the first GPU only
if [ "$1" == "val" ]; then
    source scripts/train_electron_v2.sh run 0 $valopts $valextopts $modelopts $bssettings
fi

if [ "$1" == "test" ]; then
    source scripts/train_electron_v2.sh run 0 $testopts $modelopts $bssettings
fi
