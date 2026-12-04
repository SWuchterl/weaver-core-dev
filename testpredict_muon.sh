PREFIX=muon_ParT_unwnone.nlayerDef.Class.ddp4-bs8192-lr2p0e-3.nepoch20.testrun.v1 # 8GPU NGT
# PREFIX=muon_ParT_unwnone.nlayerDef.Class.ddp7-bs6144-lr8p0e-4.nepoch50.testrun.v2 # 8GPU NGT
# PREFIX=muon_ParT_unwnone_noLepton.nlayerDef.Class.ddp3-bs8192-lr8p0e-4.nepoch50.testrun.v1 # 8GPU NGT
config=./data/${PREFIX%%.*}.yaml


# add option for argument: train, val, test, autorecover, dryrun


# ============ model options, general
modelopts=""


# ============ train options
# 15 would be lowest nfiles for group

# trainopts="--num-workers 10 --fetch-step 0.45 --data-split-num 30 --num-epochs 50 "
trainopts="--num-workers 2 --fetch-step 0.45 --data-split-num 100 --num-epochs 50 "

# ============ val options
valopts="--run-mode val --num-workers 10 --num-epochs 50 --fetch-step 0.45 --data-split-num 30 --log-file logs/${PREFIX}/val.log "
valextopts=""

# ============ test options
testopts="--run-mode test --num-workers 1 --data-split-num 1 " # fetch-by-file


# =========== general options
bssettings="--batch-size 6144 --start-lr 0.0008 "

# =========== run training
# source scripts/train_muon.sh run 0,1 --batch-size 8192 --start-lr 0.0008 $modelopts $trainopts
# source scripts/train_muon.sh run 0,1 --batch-size 8192 --start-lr 0.0004 $modelopts $trainopts
# source scripts/train_muon.sh run 0,1 --batch-size 6144 --start-lr 0.0004 $modelopts $trainopts
# source scripts/train_muon.sh run 0,1 --batch-size 6144 --start-lr 0.0008 $modelopts $trainopts
# source scripts/train_muon.sh autorecover 0,1 --batch-size 8192 --start-lr 0.0008 $modelopts $trainopts
# source scripts/train_muon.sh autorecover 0,1 --batch-size 6144 --start-lr 0.0008 $modelopts $trainopts
# source scripts/train_muon.sh autorecover 0,1 --batch-size 6144 --start-lr 0.0004 $modelopts $trainopts #mega training

if [ "$1" == "train" ]; then
    # source scripts/train_muon.sh run 0,1,2,3,4,5,6 $modelopts $trainopts $bssettings
    source scripts/train_muon.sh run 0,6,7 $modelopts $trainopts $bssettings
fi

if [ "$1" == "autorecover" ]; then
    source scripts/train_muon.sh autorecover 0,1 $modelopts $trainopts $bssettings
fi

# =========== val training
if [ "$1" == "val" ]; then
    source scripts/train_muon.sh run 7 $valopts $valextopts $modelopts $bssettings
fi

# =========== test training

if [ "$1" == "test" ]; then
    # make sure to use the best epoch model 
    source scripts/train_muon.sh run 7 $testopts $modelopts $bssettings
fi
