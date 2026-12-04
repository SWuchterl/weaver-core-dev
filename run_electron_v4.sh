# v4: CLUSTER ENCODER (networks/ParticleTransformerElectronV4.py), RH=50, all inputs.
#
# Rechits are grouped into islands of touching crystals inside the model; self-attention runs only inside
# an island; one token per island (6 most energetic + 1 remainder) enters the unchanged v2 main stage.
# Same protocol as control / RH50 / noLT / noSV / noEcalPair / minRH, so it compares directly with
# "v2-small, RH=50" (same data config): 2 GPUs, LR base 0.0005 (-> 2.50e-4), bs 1024 per GPU,
# event%10 train/test split, 50 epochs. Small main-stage dims are the v4 defaults, no --network-option needed.
#
# Usage (2 GPUs, default 0,1):
#   source run_electron_v4.sh smoke                   # ~6 min, proves the path
#   GPUS=0,1 source run_electron_v4.sh train          # ~1 week
#   GPUS=0,1 source run_electron_v4.sh autorecover
#   GPUS=0,1 source run_electron_v4.sh test           # writes predict/<PREFIX>/pred_tttt.root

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

RUNTAG=${RUNTAG:-v4clus}
PREFIX=electron_ParT_unwnone_withRHv2_RH50.nlayerDef.Class.ddp${NGPUS}-bs1024-lr${LRTAG}.nepoch50.testrun.${RUNTAG}
config=./data/${PREFIX%%.*}.yaml

# ============ pre-create output dirs (races otherwise, see run_electron_v2.sh)
mkdir -p logs/${PREFIX} model/${PREFIX} predict/${PREFIX}

export OMP_NUM_THREADS=4

# ============ model options: none, the v4 defaults are the v2-small dims
modelopts=""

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
    source scripts/train_electron_v4.sh run $GPUS $modelopts $trainopts $bssettings $smokeopts
fi

if [ "$1" == "train" ]; then
    _check_gpus || { return 1 2>/dev/null || exit 1; }
    source scripts/train_electron_v4.sh run $GPUS $modelopts $trainopts $bssettings
fi

if [ "$1" == "autorecover" ]; then
    _check_gpus || { return 1 2>/dev/null || exit 1; }
    source scripts/train_electron_v4.sh autorecover $GPUS $modelopts $trainopts $bssettings
fi

# =========== val / test on the first GPU only
if [ "$1" == "val" ]; then
    source scripts/train_electron_v4.sh run 0 $valopts $valextopts $modelopts $bssettings
fi

if [ "$1" == "test" ]; then
    source scripts/train_electron_v4.sh run 0 $testopts $modelopts $bssettings
fi
