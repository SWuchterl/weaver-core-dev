# v2 rechit run. run_electron.sh and scripts/train_electron.sh are untouched.
#
# Usage:  source run_electron_v2.sh smoke              # ~10 min, proves the path
#         source run_electron_v2.sh train
#         GPUS=0,1,2,3,4,5,6,7 source run_electron_v2.sh train
#         source run_electron_v2.sh autorecover | val | test
#
# The batch size stays 1024 per GPU whatever the GPU count, because the memory
# is per device. The learning rate and the run name follow the GPU count, so a
# 4-GPU and an 8-GPU run cannot overwrite each other's checkpoints.

# ============ GPUs
# Checked 2026-08-26: GPU 0, 1 at 95-100 % with ~8 GB, GPU 7 at 87 % with 5 GB,
# GPU 2-6 idle. Use all 8 when they free up.
#
# Topology (nvidia-smi topo -m): NVLink only inside the pairs (0,1) (2,3) (4,5)
# (6,7). NUMA 0 holds GPU 0-3 with CPU 1-93,193-285; NUMA 1 holds GPU 4-7 with
# CPU 96-191,288-383. Cross-NUMA is the slow SYS path, but the gradient
# all-reduce is only 6.44 M parameters = 26 MB, so a ring moves ~39 MB and costs
# a few ms against a ~450 ms step, under 2 %. Prefer whole NVLink pairs and one
# NUMA node when you have the choice; do not distort the GPU count for it.
GPUS=${GPUS:-2,3,4,5}
NGPUS=$(echo $GPUS | tr "," "\n" | wc -l)

# ============ LR, scaled from the v1 reference
# The v1 rechit run used 5.0e-4 at 8 GPUs x 1024 = global batch 8192. Keep the
# same point and scale with sqrt of the global batch:
#   4 GPU -> 3.54e-4   5 GPU -> 3.95e-4   6 GPU -> 4.33e-4
#   7 GPU -> 4.68e-4   8 GPU -> 5.00e-4  (identical to the v1 rechit run)
# LR=$(awk "BEGIN{printf \"%.2e\", 0.0005*sqrt($NGPUS/8.0)}")
LR=$(awk "BEGIN{printf \"%.2e\", 0.0009*sqrt($NGPUS/8.0)}")
LRTAG=$(echo $LR | tr '.' 'p')

# PREFIX=electron_ParT_unwnone_withRHv2.nlayerDef.Class.ddp${NGPUS}-bs1024-lr${LRTAG}.nepoch50.testrun.v1
# PREFIX=electron_ParT_unwnone_withRHv2.nlayerDef.Class.ddp${NGPUS}-bs1024-lr${LRTAG}.nepoch50.testrun.v2
PREFIX=electron_ParT_unwnone_withRHv2.nlayerDef.Class.ddp7-bs1024-lr8p42e-04.nepoch50.testrun.v2
config=./data/${PREFIX%%.*}.yaml

# ============ guard: refuse to start on a busy GPU
# The run needs ~27 GiB per device. Abort rather than fight another job for it.
# for g in $(echo $GPUS | tr "," " "); do
#     used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
#     if [ "$used" -gt 2000 ]; then
#         echo "ERROR: GPU $g already holds ${used} MiB. Pick idle devices, e.g. GPUS=2,3,4,5"
#         nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
#         return 1 2>/dev/null || exit 1
#     fi
# done
# echo "Using $NGPUS GPU(s): $GPUS   start-lr $LR   prefix $PREFIX"

# ============ pre-create output dirs
# weaver calls plain `os.makedirs` in utils/logger.py:18 and train.py:1118, with
# no `exist_ok`. With several DDP ranks starting together they race and all but
# one crash with FileExistsError. Existing runs never hit it because their
# directories are already there; a fresh PREFIX does. Create them up front.
mkdir -p logs/${PREFIX} model/${PREFIX} predict/${PREFIX}

# keep BLAS/OMP from spawning 378 threads per process on this node
export OMP_NUM_THREADS=4

# ============ model options, general
modelopts=""

# ============ train options
# Workers, measured on this node with 300 steps:
#   4 ranks, 2 workers ->  781 entries/s per rank
#   4 ranks, 6 workers ->  886 entries/s per rank
#   5 ranks, 6 workers -> 1778 entries/s per rank
# The jump at 5 ranks is not compute scaling. weaver splits the file list per
# rank (train.py:220), so more ranks means a shorter list, a smaller fetch chunk
# and a shorter first-fetch stall. In a 300-step smoke run that stall dominates
# the average, so smoke throughput understates the steady state and is not a
# clean scaling measurement. Steady-state step time sits between the 0.42 s of
# pure GPU compute and the 0.58 s seen at 5 ranks.
#
# RAM: measured peak 541 GiB at 4 ranks and 549 GiB at 5 ranks, against ~415 GiB
# with only the other job running. Flat in both rank count and worker count,
# which matches the note that these only redistribute the fetched data. Raise
# data-split-num if RAM gets tight; do NOT lower fetch-step, that raises EOS
# I/O, which the other job is already loading.
# Node load reached 62 of 378 cores at 5 ranks x 6 workers.
trainopts="--num-workers 6 --fetch-step 0.35 --data-split-num 300 --num-epochs 50 "

# ============ val options
# valopts="--run-mode val --num-workers 4 --num-epochs 50 --fetch-step 0.35 --data-split-num 300 --log-file logs/${PREFIX}/val.log "
valopts="--run-mode val --num-workers 6 --num-epochs 50 --fetch-step 0.35 --data-split-num 300 --log-file logs/${PREFIX}/val.log "
valextopts=""

# ============ test options
# testopts="--run-mode test --num-workers 1 --data-split-num 1 " # fetch-by-file
testopts="--run-mode test --num-workers 6 --data-split-num 300 " # fetch-by-file

# ============ batch size
# Peak GPU memory measured in the real runs: 25.8 GiB at 4 ranks, 26.6 GiB at
# 5 ranks as weaver reports it, 31.2 GiB as nvidia-smi sees it including context
# and fragmentation. My synthetic worst case, every one of the 173 tokens valid,
# said 39.3 GiB, so real data stays well under. That leaves >60 GiB free per
# device, so a neighbour job cannot OOM us and we cannot OOM it. bs 2048 would
# need ~60-78 GiB, too close to the edge on a shared node, and it would not be
# faster: the FLOPs per lepton are the same.
# 32-bit index cliff: 1024 * 173*174/2 * 64 = 9.9e8, well under 2**31, and
# PairEmbedV2 chunks as a hard guard anyway.
bssettings="--batch-size 1024 --start-lr $LR "

# ============ smoke test: short run to prove the path before committing hours
# 300 steps, about 3-6 min of loop plus ~2-4 min to scan 43465 files on EOS.
# Epoch cost is 75000/NGPUS steps per rank at ~0.45 s:
#   4 GPU -> 18750 steps, ~2.3 h/epoch, ~117 h for 50 epochs
#   7 GPU -> 10714 steps, ~1.3 h/epoch, ~67 h
#   8 GPU ->  9375 steps, ~1.2 h/epoch, ~59 h
# Total samples per epoch is 76.8 M whatever the GPU count, so epochs stay
# comparable and only the wall time changes.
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
    # source scripts/train_electron_v2.sh run $GPUS $valopts $valextopts $modelopts $bssettings
    source scripts/train_electron_v2.sh run 7 $valopts $valextopts $modelopts $bssettings
fi

# =========== test training
if [ "$1" == "test" ]; then
    # source scripts/train_electron_v2.sh run ${GPUS%%,*} $testopts $modelopts $bssettings
    source scripts/train_electron_v2.sh run 7 $testopts $modelopts $bssettings
fi
