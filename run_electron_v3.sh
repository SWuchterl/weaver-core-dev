# v3 rechit run: separate rechit encoder (ELECTRON_RECHITS_FINDINGS.md section
# 7b, Option 6). run_electron.sh and run_electron_v2.sh are untouched.
#
# Usage:  source run_electron_v3.sh smoke              # ~10 min, proves the path
#         source run_electron_v3.sh train
#         GPUS=0,1,2,3,4,5,6,7 source run_electron_v3.sh train
#         source run_electron_v3.sh autorecover | val | test
#
# Batch size and LR below are copied unchanged from run_electron_v2.sh. v3's
# CPU compute cost is much lower than v2's (measured ~44 ms/electron at
# RH=100 vs. v2's ~80 ms, single CPU thread, batch 1 -- see
# benchmark_electron_compute.py), but its actual GPU training memory/step-time
# has NOT been measured yet: v3 has slightly more parameters than v2 (15.56M
# vs. 15.25M) and a shorter main-stage sequence (~85 tokens vs. ~173), so the
# net effect on GPU batch-1024 memory is unverified. Run `smoke` first and
# check `nvidia-smi` before trusting this batch size / LR pair for a full run.

# ============ GPUs
GPUS=${GPUS:-2,3,4,5}
NGPUS=$(echo $GPUS | tr "," "\n" | wc -l)

# ============ LR, same starting point as the v2 rechit run
# 4 GPU -> 3.54e-4   5 GPU -> 3.95e-4   6 GPU -> 4.33e-4
# 7 GPU -> 4.68e-4   8 GPU -> 5.00e-4  (identical LR point as the v2 run)
LR=$(awk "BEGIN{printf \"%.2e\", 0.0009*sqrt($NGPUS/8.0)}")
LRTAG=$(echo $LR | tr '.' 'p')

PREFIX=electron_ParT_unwnone_withRHv2.nlayerDef.Class.ddp${NGPUS}-bs1024-lr${LRTAG}.nepoch50.testrun.v3rhenc
config=./data/${PREFIX%%.*}.yaml

# ============ pre-create output dirs (races otherwise, see run_electron_v2.sh)
mkdir -p logs/${PREFIX} model/${PREFIX} predict/${PREFIX}

export OMP_NUM_THREADS=4

# ============ model options, general
modelopts=""

# ============ train options -- same as the v2 rechit run
trainopts="--num-workers 6 --fetch-step 0.35 --data-split-num 300 --num-epochs 50 "

# ============ val options
valopts="--run-mode val --num-workers 6 --num-epochs 50 --fetch-step 0.35 --data-split-num 300 --log-file logs/${PREFIX}/val.log "
valextopts=""

# ============ test options
testopts="--run-mode test --num-workers 6 --data-split-num 300 "

# ============ batch size -- unverified for v3, see note at the top of this file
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
    source scripts/train_electron_v3.sh run $GPUS $modelopts $trainopts $bssettings $smokeopts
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
    source scripts/train_electron_v3.sh run $GPUS $modelopts $trainopts $bssettings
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
    source scripts/train_electron_v3.sh autorecover $GPUS $modelopts $trainopts $bssettings
fi

# =========== val training
if [ "$1" == "val" ]; then
    source scripts/train_electron_v3.sh run 0 $valopts $valextopts $modelopts $bssettings
fi

# =========== test training
if [ "$1" == "test" ]; then
    source scripts/train_electron_v3.sh run 7 $testopts $modelopts $bssettings
fi
