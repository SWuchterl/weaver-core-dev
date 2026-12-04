# v5: raw-input ParT with ECAL / ES encoders (networks/ParticleTransformerElectronV5.py), data config
# data/electron_ParT_v5.yaml, 2024 trees trainingTest_v1 (TT 350 + DYto2E 20 + QCD EM 30to50 20 files).
# Split: event%10 < 9 train (weaver takes 20% of it for validation), event%10 == 9 test.
# 1 epoch = 1 pass over the training part (~13.8M electrons). LR: v2-small point (base 0.0005, sqrt GPU scaling).
#
# Usage (2 GPUs, default 0,1):
#   GPUS=a,b source run_electron_v5.sh smoke          # 300 steps per GPU, proves the path and the memory
#   GPUS=a,b source run_electron_v5.sh train
#   GPUS=a,b source run_electron_v5.sh val            # 2nd shell, same GPUS: validates each checkpoint on the
#                                                     # first GPU when it appears, keeps net_best_epoch_state.pt
#   GPUS=a,b source run_electron_v5.sh autorecover    # continues from the last saved epoch
#   GPUS=a source run_electron_v5.sh test             # predict/<PREFIX>/pred_{dy,qcd,tt}.root (best epoch)
#   source run_electron_v5.sh export                  # model/<PREFIX>/model.onnx + preprocess.json (CPU)
# Optional: NEPOCH (20), BS per GPU (1024), RUNTAG (test1), NWORKERS per GPU (min(12, 20/NGPUS)),
#   MODEL (full | r0 | ecal; r0 = no ECAL/HCAL/ES encoders, CL scalars as direct tokens; ecal = ECAL encoder only; noes = without the ES encoder),
#   NET (v5 | v5aux | v2base | S | v6; v6 = option C, one joint calorimeter encoder, networks/ParticleTransformerElectronV6.py; v5aux = + charge-flip and pT-quantile outputs, networks/ParT_electron_v5aux.py),
#   YAMLSUFFIX (empty; _half = training selection event % 20 < 9, same test slice; _noLT = v2base without LT),
#   GPUCHECK_MIB (2000: stop if a GPU already holds more memory),
#   DATASET (trainingTest_v1 | fromjules_v3; fromjules_v3 = TT only, leptonid/fromjules_v3/testsample, use with YAMLSUFFIX=_v3;
#   the test step always uses the trainingTest_v1 files, so all runs have the same test events).
#   FETCH (--fetch-step; 0.25 for trainingTest_v1, 0.03 for fromjules_v3: its files are 27x larger, same load size).
#   XROOTD (weaver reads /eos/cms files through XRootD, WEAVER_XROOTD_REDIRECT in the weaver fork; default on for
#   fromjules_v3: 3.9 TB do not fit in the page cache and FUSE gives only about 16k electrons/s for 20 readers).
#   SOURCE (eos | t2b; fromjules_v3 only): t2b reads the original files at IIHE (root://maite.iihe.ac.be:1094, remote
#   file search in the weaver fork; 130k electrons/s for 20 readers measured); the prefix gets ".t2b".
#   DATASET=parts2024: ParTSamples2024 at IIHE through XRootD (TT task 261021_181650 + DYto2E or DYto2Mu); use with
#   NET=v5aux3. Test step: test slice (event % 10 >= 9) of the files tree_*0.root (every 10th file) of the same samples.
#   DATASET=parts2024pq: ParTSamples2024/<LEPTON>/ Parquet files (split by class and pT 35 GeV), all samples, no
#   "ambiguous" folders (codes 11-14, removed by the selection anyway), 12 groups (class x pT). SPLIT (--data-split-num,
#   1000). Test: dy (DYto2E) and tt (TTto2L2Nu, TTtoLNu2Q, TTto4Q), all folders of the batches TESTBATCH (*0), test slice
#   by event; use YAMLSUFFIX=_pqtest (more observers). TESTEPOCH=N tests net_epoch-N (output predict/<PREFIX>/epochN/).
#   LEPTON (electron | muon): network networks/ParT_<LEPTON>_<NET>.py, config data/<LEPTON>_ParT_<NET>.yaml, prefix <LEPTON>_ParT_...
#   SPE (training samples per epoch, all GPUs; 13800000). SPEVAL (validation samples per epoch; 1000000). LRSET (start LR, e.g. 7.00e-04; default 0.0005*sqrt(NGPUS/8)).
#   WARMUP (--warmup-steps; weaver default 0.25 = 25 % of all steps).

GPUS=${GPUS:-0,1}
NGPUS=$(echo $GPUS | tr "," "\n" | wc -l)
NEPOCH=${NEPOCH:-20}
BS=${BS:-1024}
RUNTAG=${RUNTAG:-test1}
MODEL=${MODEL:-full}
NET=${NET:-v5}
LEPTON=${LEPTON:-electron}
case $MODEL in
    r0) MODELOPTS="-o use_ecal_encoder False -o use_hcal False -o use_es False" ;;
    ecal) MODELOPTS="-o use_hcal False -o use_es False" ;;
    noes) MODELOPTS="-o use_es False" ;;
    *) MODELOPTS="" ;;
esac
# weaver gives each worker files[w::NWORKERS] of each sample per GPU; DY and QCD have 20 files,
# so NWORKERS * NGPUS must be <= 20 (else a worker gets no file -> AssertionError)
NWORKERS=${NWORKERS:-$((20 / NGPUS < 12 ? 20 / NGPUS : 12))}

LR=${LRSET:-$(awk "BEGIN{printf \"%.2e\", 0.0005*sqrt($NGPUS/8.0)}")}
DATASET=${DATASET:-trainingTest_v1}
_SPLIT=10
_SRC=$([ "$DATASET" = fromjules_v3 ] && [ "${SOURCE:-eos}" = t2b ] && echo .t2b)
PREFIX=${LEPTON}_ParT_${NET}.ddp${NGPUS}-bs${BS}-lr$(echo $LR | tr '.' 'p').nepoch${NEPOCH}.${DATASET}${_SRC}$([ $MODEL != full ] && echo .$MODEL).${RUNTAG}
config=./data/${PREFIX%%.*}${YAMLSUFFIX}.yaml
D=/eos/cms/store/group/cmst3/group/deepjet/LeptonParT/trainingTest_v1
GROUPS_V5="dy:${D}/DYto2E*/*/*/0000/tree_*.root qcd:${D}/QCD*/*/*/0000/tree_*.root tt:${D}/TTtoLNu2Q*/*/*/0000/tree_*.root"
GROUPS_TEST=${GROUPS_V5}
_GV=
# internal names: a sourced run must not leave dataset defaults in the shell
if [ $DATASET = fromjules_v3 ]; then _FETCH=${FETCH:-0.03}; _XROOTD=${XROOTD-/eos/cms=root://eoscms.cern.ch//eos/cms}
else _FETCH=${FETCH:-0.25}; _XROOTD=${XROOTD:-}; fi
[ $DATASET = fromjules_v3 ] && GROUPS_V5="tt:/eos/cms/store/cmst3/group/deepjet/leptonid/fromjules_v3/testsample/TTtoLNu2Q*/*/*/0000/tree_*.root"
if [ $DATASET = parts2024 ]; then
    R=root://maite.iihe.ac.be:1094//pnfs/iihe/cms/store/group/CustomNanoAODv15/ParTSamples2024
    _DY=$([ $LEPTON = muon ] && echo DYto2Mu || echo DYto2E)
    GROUPS_V5="tt:$R/TTtoLNu2Q*/*/261021_181650/0000/tree_*.root dy:$R/${_DY}*/*/*/0000/tree_*.root"
    GROUPS_TEST="tt:$R/TTtoLNu2Q*/*/261021_181650/0000/tree_*0.root dy:$R/${_DY}*/*/*/0000/tree_*0.root"
    _FETCH=${FETCH:-0.03}; _XROOTD=
fi
if [ $DATASET = parts2024pq ]; then
    R=root://maite.iihe.ac.be:1094//pnfs/iihe/cms/store/group/CustomNanoAODv15/ParTSamples2024/${LEPTON}
    # one weaver group per class and pT folder: every load takes 1/SPLIT of each group (natural mix in each load)
    # muon: conversions (genCategory 7, 8) are in the fake folders; ambiguous (11-14) is never used
    _CLS=$([ $LEPTON = muon ] && echo "prompt tau b c fake" || echo "prompt tau b c conversion fake")
    GROUPS_V5=$(for c in $_CLS; do for p in ptLt35 ptGe35; do echo -n "${c}_${p}:$R/*/*/${c}_${p}/*.parquet "; done; done)
    # GROUPSET=dzfix: training only, less low-pT DY signal (wrong PV, large |dz|): DY MLL 10-50 prompt 3 %, Z peak prompt
    # 30 %, DY->tautau tau 10 % of the files (by shard number); validation keeps the groups above (comparable with trial1)
    if [ "$GROUPSET" = dzfix ]; then
        _GV=$GROUPS_V5
        _D=$([ $LEPTON = muon ] && echo DYto2Mu || echo DYto2E)
        GROUPS_V5="$(printf '%s\n' $GROUPS_V5 | grep -v -e '^prompt_ptLt35:' -e '^tau_ptLt35:' | tr '\n' ' ')
 prompt_lt35_rest:$R/[!D]*/*/prompt_ptLt35/*.parquet prompt_lt35_rest:$R/DYto2Tau*/*/prompt_ptLt35/*.parquet
 prompt_lt35_zpeak:$R/${_D}-2Jets_Bin-MLL-50_*/*/prompt_ptLt35/*_shard*[012].parquet
 prompt_lt35_dylow:$R/${_D}-*_Bin-MLL-10to50_*/*/prompt_ptLt35/*_shard*[025]0.parquet
 tau_lt35_rest:$R/[!D]*/*/tau_ptLt35/*.parquet tau_lt35_rest:$R/${_D}*/*/tau_ptLt35/*.parquet
 tau_lt35_dy:$R/DYto2Tau*/*/tau_ptLt35/*_shard*0.parquet"
    fi
    # test: all class / pT folders of the batches TESTBATCH (default *0 = 0, 10, 20, ...): complete events for the Z pairing
    _TB="[bcfpt]*_pt*/*_batch${TESTBATCH:-*0}_shard*.parquet"
    # one group (= one pred_<group>.root) per sample, so that (sample, lumi, event) identifies an event
    _DYP=$([ $LEPTON = muon ] && echo DYto2Mu || echo DYto2E)
    GROUPS_TEST="dy1:$R/${_DYP}-2Jets_Bin-MLL-10to50_*/*/$_TB dy2:$R/${_DYP}-2Jets_Bin-MLL-50_*/*/$_TB dy3:$R/${_DYP}-4Jets_Bin-MLL-10to50_*/*/$_TB
 tt1:$R/TTto2L2Nu_Tune*/*/$_TB tt2:$R/TTtoLNu2Q_Tune*/*/$_TB tt3:$R/TTto4Q_Tune*/*/$_TB"
    # TESTLISTS=<dir with dy1.txt ... tt3.txt>: frozen test file lists instead of the globs (the production still adds files)
    [ -n "$TESTLISTS" ] && GROUPS_TEST=$(for g in dy1 dy2 dy3 tt1 tt2 tt3; do echo -n "$g:$TESTLISTS/$g.txt "; done)
    # 1 row group per file: FETCH 1 = the full train range of each file in one step (the fork caches the file bytes
    # for the consecutive slices of one file); SPLIT sets the load size (files per worker / SPLIT)
    _FETCH=${FETCH:-1}; _XROOTD=; _SPLIT=${SPLIT:-1000}
fi
[ -n "$_SRC" ] && GROUPS_V5="tt:root://maite.iihe.ac.be:1094//pnfs/iihe/cms/store/group/CustomNanoAODv15/ParTSamples2024/TTtoLNu2Q*/*/*/0000/tree_*.root" && _XROOTD=

mkdir -p logs/${PREFIX} model/${PREFIX} predict/${PREFIX}
export OMP_NUM_THREADS=4

# each load: 0.25 of the range / 10 splits = 2.5% of the worker's files (~40k electrons, all 3 samples)
common="--network-config networks/ParT_${LEPTON}_${NET}.py --data-config ${config} --model-prefix model/${PREFIX}/net
 ${MODELOPTS}
 --num-workers ${NWORKERS} --fetch-step ${_FETCH} --data-split-num ${_SPLIT} --prefetch-factor ${PREFETCH:-1} --batch-size ${BS} --use-amp"
trainopts="--run-mode train --data-train ${GROUPS_V5} --lr-scheduler warmup+cos --optimizer adamW --start-lr ${LR}
 --num-epochs ${NEPOCH} --samples-per-epoch $((${SPE:-13800000} / NGPUS)) --compile ${WARMUP:+--warmup-steps $WARMUP}
 --log-file logs/${PREFIX}/train.log --tensorboard _${PREFIX}"
valopts="--run-mode val --data-train ${_GV:-$GROUPS_V5}--num-epochs ${NEPOCH} --samples-per-epoch-val ${SPEVAL:-1000000}
 --log-file logs/${PREFIX}/val.log"
smokeopts="--num-epochs 1 --samples-per-epoch $((300 * BS)) --samples-per-epoch-val $((30 * BS))"
testopts="--run-mode test --data-test ${GROUPS_TEST} --predict-output predict/${PREFIX}/pred.root --log-file logs/${PREFIX}/test.log"

_check_gpus() {
    for g in $(echo $GPUS | tr "," " "); do
        used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "$used" -gt "${GPUCHECK_MIB:-2000}" ]; then
            echo "ERROR: GPU $g already holds ${used} MiB. Pick idle devices with GPUS=a,b"
            nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
            return 1
        fi
    done
    echo "Using $NGPUS GPU(s): $GPUS   start-lr $LR   prefix $PREFIX   config $config"
}

_run() {
    if [ "$NGPUS" -eq 1 ]; then
        cmd="python3 weaver/weaver/train.py --gpus 0 $*"
    else
        cmd="torchrun --standalone --nnodes=1 --nproc_per_node=$NGPUS weaver/weaver/train.py --backend nccl $*"
    fi
    echo "Run command: CUDA_VISIBLE_DEVICES=$GPUS ${_XROOTD:+WEAVER_XROOTD_REDIRECT=$_XROOTD }$cmd"
    env ${_XROOTD:+WEAVER_XROOTD_REDIRECT=$_XROOTD} CUDA_VISIBLE_DEVICES=$GPUS $cmd
}

case "$1" in
    smoke) _check_gpus && _run $common $trainopts $smokeopts ;;
    train) _check_gpus && _run $common $trainopts ;;
    autorecover)
        _check_gpus || { return 1 2>/dev/null || exit 1; }
        last=$(ls model/${PREFIX}/net_epoch-*_state.pt 2>/dev/null | sed -n 's/.*net_epoch-\([0-9]*\)_state.pt/\1/p' | sort -n | tail -n 1)
        _run $common $trainopts ${last:+--load-epoch $last} ;;
    val) GPUS=${GPUS%%,*} NGPUS=1 _run $common $valopts ;;
    test) GPUS=${GPUS%%,*} NGPUS=1 _run $common $testopts ${TESTEPOCH:+--model-prefix model/${PREFIX}/net_epoch-${TESTEPOCH}_state.pt --predict-output predict/${PREFIX}/epoch${TESTEPOCH}/pred.root} ;;
    export)
        python3 weaver/weaver/train.py --network-config networks/ParT_${LEPTON}_${NET}.py --data-config ${config} ${MODELOPTS} \
            --model-prefix model/${PREFIX}/net_best_epoch_state.pt --export-onnx model/${PREFIX}/model.onnx ;;
    *) echo "Usage: GPUS=a,b source run_electron_v5.sh smoke|train|val|autorecover|test|export" ;;
esac
