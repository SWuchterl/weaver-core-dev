# v2-small CONTROL: RH=100, all inputs, all v2 pair features.
#
# The reference for RH50, noLT, noSV, a) and b). The old v2-small (AUC 0.99792) used 7 GPUs, a different LR
# and TTTT events it partly saw in training, so it is not comparable. Run it twice (RUNTAG=ctrlB) to get
# the run-to-run noise floor.
#
# Same protocol as the RH50 / noLT / noSV runs, so all of them are comparable:
# small dims (192/256/192, 8h/8l) forced with --network-option, 2 GPUs, LR base
# 0.0005 (-> 2.50e-4 at 2 GPUs), bs 1024 per GPU, event%10 train/test split
# (data yaml), 50 epochs. scripts/train_electron_v2.sh is untouched.
#
# Usage (2 GPUs, default 0,1):
#   source run_electron_v2_ctrl.sh smoke                  # ~6 min, proves the path
#   GPUS=0,1 source run_electron_v2_ctrl.sh train      # ~1 week
#   GPUS=0,1 source run_electron_v2_ctrl.sh autorecover
#   GPUS=0,1 source run_electron_v2_ctrl.sh test       # writes predict/<PREFIX>/pred_tttt.root, on the first GPU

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

# RUNTAG separates repeat runs: RUNTAG=ctrlB gives a second control (noise floor)
RUNTAG=${RUNTAG:-ctrl}
PREFIX=electron_ParT_unwnone_withRHv2.nlayerDef.Class.ddp${NGPUS}-bs1024-lr${LRTAG}.nepoch50.testrun.v2small.${RUNTAG}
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
    # source scripts/train_electron_v2.sh run ${GPUS%%,*} $valopts $valextopts $modelopts $bssettings
    source scripts/train_electron_v2.sh run 0 $valopts $valextopts $modelopts $bssettings
fi

if [ "$1" == "test" ]; then
    source scripts/train_electron_v2.sh run 0 $testopts $modelopts $bssettings
fi
