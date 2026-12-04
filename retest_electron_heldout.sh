#!/bin/bash
# Re-run the "test" (predict) step for the 3 electron models that were
# evaluated on the full TTTT sample instead of the held-out 10% slice
# (No rechits, Rechits v1, v2-small) -- the "leak risk" rows in the report's
# performance table. This makes them use the exact same held-out mechanism
# already used for v2-large, v3, RH=50, no LT and no SV: `test_time_selection:
# event % 10 >= 9` in the data config, applied by weaver's `--run-mode test`.
#
# IMPORTANT CAVEAT for "No rechits" specifically: its data config
# (data/electron_ParT_unwnone.yaml) never had a train/test split at all --
# `selection` (used for training) has always covered 100% of events, not 90%.
# I enabled `test_time_selection` (event % 10 >= 9) so this script can run,
# but that only fixes how the TEST step picks events. The already-trained
# "No rechits" model was trained on ALL events, including the ones this
# script now calls "held-out" -- so its resulting AUC will still not be a
# clean, non-confounded number. The only real fix is retraining "No rechits"
# with the 90/10 split active, which this script does not do.
#
# Rechits v1 and v2-small do not have this problem: their data configs
# (electron_ParT_unwnone_withRH.yaml, electron_ParT_unwnone_withRHv2.yaml)
# already had the 90/10 split active for `selection` at training time, same
# as v2-large/v3/etc, so re-running just the test step for them gives a
# genuinely clean, apples-to-apples number.
#
# This OVERWRITES each model's existing predict/<PREFIX>/pred_tttt.root
# (the current, leaky file) with a freshly computed, held-out-only version --
# same filename convention as every other model, so the notebook picks it up
# automatically with no changes. The old numbers stay recorded in the report
# if you want to compare before/after.
#
# Usage:  GPU=7 source retest_electron_heldout.sh            # all 3
#         GPU=7 source retest_electron_heldout.sh no_rechits  # just one
#         GPU=7 source retest_electron_heldout.sh v1 v2small

GPU=${GPU:-7}
used=$(nvidia-smi --id=$GPU --query-gpu=memory.used --format=csv,noheader,nounits)
# if [ "$used" -gt 2000 ]; then
#     echo "ERROR: GPU $GPU already holds ${used} MiB. Pick an idle device, e.g. GPU=6"
#     nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
#     return 1 2>/dev/null || exit 1
# fi

# Arrays and "$@" instead of word-split strings: this file is sourced from zsh,
# which neither splits unquoted $VAR nor accepts an unquoted [..] with no match.
targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(no_rechits v1 v2small)

run_test () {
    local PREFIX=$1 CONFIG=$2 NETCFG=$3 BS=$4 LR=$5
    shift 5
    echo "=== Re-testing on the held-out 10% slice: $PREFIX ==="
    mkdir -p "predict/${PREFIX}"
    python3 weaver/weaver/train.py \
        --run-mode test \
        --num-workers 1 --data-split-num 1 \
        --network-config "${NETCFG}" "$@" \
        --data-config "${CONFIG}" \
        --data-test "tttt:/eos/cms/store/group/phys_top/Run3Vcb/part/fromjules_v2/electron/parTsplitElectron/TTTT_TuneCP5_13TeV-amcatnlo-pythia8/NanoTuples-uParTv3-parTlepID-NanoAODv15_RunIISummer20UL18MiniAODv2-106X_v16-v2/*/*.parquet" \
        --model-prefix "model/${PREFIX}/net" \
        --predict-output "predict/${PREFIX}/pred.root" \
        --batch-size ${BS} --start-lr ${LR} --use-amp \
        --gpus ${GPU}
}

for w in "${targets[@]}"; do
    case $w in
        no_rechits)
            run_test \
                "electron_ParT_unwnone.nlayerDef.Class.ddp7-bs6144-lr8p0e-4.nepoch50.testrun.v1" \
                "data/electron_ParT_unwnone.yaml" \
                "networks/ParT.py" \
                6144 0.0008
            ;;
        v1)
            run_test \
                "electron_ParT_unwnone_withRH.nlayerDef.Class.ddp7-bs6144-lr8p0e-4.nepoch50.testrun.v1" \
                "data/electron_ParT_unwnone_withRH.yaml" \
                "networks/ParT.py" \
                6144 0.0008
            ;;
        v2small)
            run_test \
                "electron_ParT_unwnone_withRHv2.nlayerDef.Class.ddp7-bs1024-lr4p68e-04.nepoch50.testrun.v1" \
                "data/electron_ParT_unwnone_withRHv2_aug26.yaml" \
                "networks/ParT_electron_v2.py" \
                1024 0.000468 \
                --network-option embed_dims '[192,256,192]' --network-option num_heads 8 --network-option num_layers 8 \
                --network-option remove_self_pair True
            ;;
        *)
            echo "Unknown target: $w (expected no_rechits, v1, v2small)"
            ;;
    esac
done
