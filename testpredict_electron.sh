PREFIX=electron_ParT_unwnone.nlayerDef.Class.ddp7-bs6144-lr8p0e-4.nepoch50.testrun.v1 # 8GPU NGT
# PREFIX=electron_ParT_unwnone_withRH.nlayerDef.Class.ddp7-bs6144-lr8p0e-4.nepoch50.testrun.v1 # 8GPU NGT
config=./data/${PREFIX%%.*}.yaml




# ============ model options, general
modelopts=""


# ============ train options
# trainopts="--num-workers 10 --fetch-step 0.45 --data-split-num 30 --num-epochs 50 "
# with RH
trainopts="--num-workers 2 --fetch-step 0.35 --data-split-num 150 --num-epochs 50 " # node data RAM ~ 2*(fetch_step/split_num)*dataset (~187 GB here); nGPU/workers only redistribute, not lower it. Lever = raise split_num (I/O-neutral) or lower fetch_step (raises EOS I/O).


# ============ val options
# valopts="--run-mode val --num-workers 10 --num-epochs 50 --fetch-step 0.15 --data-split-num 30 --log-file logs/${PREFIX}/val.log "
valopts="--run-mode val --num-workers 2 --num-epochs 50 --fetch-step 0.35 --data-split-num 150 --log-file logs/${PREFIX}/val.log "
valextopts=""


# ============ test options
testopts="--run-mode test --num-workers 1 --data-split-num 1 " # fetch-by-file

# bssettings="--batch-size 6144 --start-lr 0.0008 "

# with RH
bssettings="--batch-size 1024 --start-lr 0.0005 " # with rechits we need less -> 4096
# means LR scales with sqrt() so lr becomes 0.0008 * sqrt(1024/6144) = 0.00045

# =========== run




# if [ "$1" == "train" ]; then
#     source scripts/train_electron.sh run 0,1,2,3,4,5,6,7 $modelopts $trainopts $bssettings
#     # source scripts/train_electron.sh run 0,1,2,3 $modelopts $trainopts $bssettings
# fi

# if [ "$1" == "autorecover" ]; then
#     source scripts/train_electron.sh autorecover 0,1,2,3,4,5,6,7 $modelopts $trainopts $bssettings
# fi

# # =========== val training
# if [ "$1" == "val" ]; then
#     # source scripts/train_electron.sh run 7 $valopts $valextopts $modelopts $bssettings
#     source scripts/train_electron.sh run 1,2,3,4 $valopts $valextopts $modelopts $bssettings
# fi

# =========== test training

if [ "$1" == "test" ]; then
    source scripts/train_electron.sh run 7 $testopts $modelopts $bssettings
fi
