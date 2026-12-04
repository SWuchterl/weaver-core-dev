# RECIPE TEST: the simple model with the 7-GPU recipe of v2-small.
#
# Simple model = the three ablations that each showed no loss at the 2-GPU recipe, combined:
#   50 rechits, minimal rechit inputs (8 features, no rechit time), no ecal pair features (use_ecal_pairwise False),
#   all other inputs as usual (PF, LT, SV, lepton), v2-small dims (192/256/192, 8h/8l).
#   Data config: data/electron_ParT_unwnone_withRHv2_RH50_minRH.yaml
#
# Recipe = the evaluated 7-GPU v2-small run (AUC 0.99790): 7168 electrons per optimizer step, LR 4.68e-4,
#   10714 steps per epoch, 50 epochs. Here on 4 GPUs: 4 x 1792 = 7168 per step, LR fixed at 4.68e-4; the
#   training script's sample formula (150000*512/NGPUS per GPU) then gives the same 10714 steps per epoch.
#
# Compare with:
#   - "v2-small, RH=50" (2 GPUs, 2048 per step, LR 2.5e-4) and its seed repeat seedB -> effect of the recipe
#   - "v2-small" (7 GPUs, full model)                    -> effect of the simplification at the good recipe
#     (caveat: that run used the August data config and remove_self_pair True; this one the current defaults)
#
# Usage (exactly 4 GPUs):
#   GPUS=4,5,6,7 source run_electron_v2_recipe.sh smoke     # ~10 min, proves the path and the memory
#   GPUS=4,5,6,7 source run_electron_v2_recipe.sh train
#   GPUS=4,5,6,7 source run_electron_v2_recipe.sh autorecover
#   GPUS=4,5,6,7 source run_electron_v2_recipe.sh test      # writes predict/<PREFIX>/pred_tttt.root

# ============ GPUs: exactly 4 per run
GPUS=${GPUS:-4,5,6,7}
NGPUS=$(echo $GPUS | tr "," "\n" | wc -l)
if [ "$NGPUS" -ne 4 ]; then
    echo "ERROR: this run is defined for 4 GPUs (4 x 1792 = 7168 per step), got $NGPUS: $GPUS"
    return 1 2>/dev/null || exit 1
fi

# ============ the 7-GPU recipe: global batch 7168, LR 4.68e-4 (not the sqrt formula of the other launchers)
BS=1792
LR=4.68e-04
LRTAG=$(echo $LR | tr '.' 'p')

RUNTAG=${RUNTAG:-v2small.simple.rec7}
PREFIX=electron_ParT_unwnone_withRHv2_RH50_minRH.nlayerDef.Class.ddp${NGPUS}-bs${BS}-lr${LRTAG}.nepoch50.testrun.${RUNTAG}
config=./data/${PREFIX%%.*}.yaml

# ============ pre-create output dirs (races otherwise, see run_electron_v2.sh)
mkdir -p logs/${PREFIX} model/${PREFIX} predict/${PREFIX}

export OMP_NUM_THREADS=4

# ============ model options: v2-small dims, ecal pair features off
modelopts="--network-option embed_dims [192,256,192] --network-option num_heads 8 --network-option num_layers 8 --network-option use_ecal_pairwise False "

trainopts="--num-workers 6 --fetch-step 0.35 --data-split-num 300 --num-epochs 50 "
valopts="--run-mode val --num-workers 6 --num-epochs 50 --fetch-step 0.35 --data-split-num 300 --log-file logs/${PREFIX}/val.log "
valextopts=""
testopts="--run-mode test --num-workers 6 --data-split-num 300 "
bssettings="--batch-size $BS --start-lr $LR "
smokeopts="--num-epochs 1 --samples-per-epoch $((300 * BS)) --samples-per-epoch-val $((30 * BS)) --data-split-num 400 "

_check_gpus() {
    for g in $(echo $GPUS | tr "," " "); do
        used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "$used" -gt 2000 ]; then
            echo "ERROR: GPU $g already holds ${used} MiB. Pick idle devices with GPUS=a,b,c,d"
            nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
            return 1
        fi
    done
    echo "Using $NGPUS GPU(s): $GPUS   batch $BS/GPU   start-lr $LR   prefix $PREFIX   config $config"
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

# =========== val / test on one GPU
if [ "$1" == "val" ]; then
    source scripts/train_electron_v2.sh run ${GPUS%%,*} $valopts $valextopts $modelopts $bssettings
fi

if [ "$1" == "test" ]; then
    source scripts/train_electron_v2.sh run ${GPUS%%,*} $testopts $modelopts $bssettings
fi
