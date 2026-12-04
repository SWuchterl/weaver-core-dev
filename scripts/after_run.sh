#!/bin/bash
# After one 4-GPU parts2024pq training (same conventions as scripts/after_full1.sh, without starting a new training):
# (1) wait for epoch 39 and its validation (max 90 min), stop validation + watchdog; ALARM exit if the watchdog gave up
# (2) candidates: last 39, best val accuracy, lowest val loss (from the full validation nohup log)
# (3) tests on the frozen test lists, one GPU per epoch, in parallel; (4) branch check of all prediction files, 1 retry
# (5) ONNX export of the best-accuracy epoch + closure check; (6) plots on the CPU + upload to www
# Usage: AR_NET=v5aux3noreg AR_TAG=idflip AR_VN=logs/idflip_val.nohup AR_WD=logs/idflip_watchdog.log bash scripts/after_run.sh
# Log: logs/after_<NET>_<TAG>.log ; last line "ALL DONE" or "ALARM ..."
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
N=$AR_NET; T=$AR_TAG; VN=$AR_VN; WD=$AR_WD; L=${AR_LEPTON:-electron}  # muon: AR_LEPTON=muon
BS=${AR_BS:-2048}; LR=${AR_LR:-7.00e-04}; SPE=${AR_SPE:-57500000}
PFX=${L}_ParT_$N.ddp4-bs$BS-lr$(echo $LR | tr . p).nepoch40.parts2024pq.$T
TL=$([ $L = muon ] && echo data/filelists/test_parts2024pq_muon_batchX0_20261030 || echo data/filelists/test_parts2024pq_electron_batchX0_20261026)
LOG=logs/after_${N}_${T}.log
PD=plots_${L}/${N}_${T}
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
COMMON="LEPTON=$L NET=$N DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=$SPE LRSET=$LR WARMUP=0.05 BS=$BS"
mkdir -p $PD; log "started for $PFX"

# (1)
until [ -f model/$PFX/net_epoch-39_state.pt ] && ! pgrep -f "[r]un-mode train.*$PFX" > /dev/null; do
    grep -q "manual action needed" $WD 2>/dev/null && { log "ALARM: watchdog gave up, training stopped (see $WD)"; exit 1; }
    sleep 120
done
log "training finished"
t0=$(date +%s)
until grep -aq "Epoch #39: Current validation" $VN || [ $(( $(date +%s) - t0 )) -gt 5400 ]; do sleep 60; done
log "validation of epoch 39: $(grep -aq 'Epoch #39: Current validation' $VN && echo done || echo 'NOT done (timeout)')"
pkill -f "[w]atchdog_.*$T" ; pkill -f "[r]un-mode val.*$PFX"
sleep 30

# (2) the weaver best_epoch file is reset by each validation restart: use the full nohup log
for try in $(seq 10); do  # EOS fuse can refuse the open for a while
read BA BL <<< $(VN=$VN python3 - <<'EOF'
import os, re
acc, loss, cur = {}, {}, None
for l in open(os.environ["VN"], errors="ignore"):
    m = re.search(r"Eval Loss ([\d.]+) .*Acc ([\d.]+)", l)
    if m:
        cur = (float(m.group(1)), float(m.group(2)))
    m = re.search(r"Epoch #(\d+): Current validation", l)
    if m and cur:
        e = int(m.group(1)); loss[e], acc[e] = cur; cur = None
print(max(acc, key=acc.get), min(loss, key=loss.get))
EOF
)
[ -n "$BA" ] && break; log "no validation results readable in $VN (try $try of 10)"; sleep 120
done
[ -z "$BA" ] && { log "ALARM: no validation results in $VN"; exit 1; }
EPOCHS=$(echo 39 $BA $BL | tr ' ' '\n' | sort -un | tr '\n' ' ')
log "candidates: last 39, best val accuracy $BA, lowest val loss $BL -> test epochs $EPOCHS"

# (3) + (4)
tst() {  # gpu epoch
    env $COMMON GPUS=$1,$(echo 0 1 2 3 | tr ' ' '\n' | grep -v "^$1$" | paste -sd,) YAMLSUFFIX=_pqtest NWORKERS=6 SPLIT=20 \
        TESTEPOCH=$2 TESTLISTS=$TL bash -c "source run_electron_v5.sh test" > logs/${N}_${T}_test_epoch$2.nohup 2>&1
    log "test epoch $2 on GPU $1: rc $? errors $(grep -c Traceback logs/${N}_${T}_test_epoch$2.nohup)"
}
tst_checked() {  # gpu epoch
    for try in 1 2; do
        tst $1 $2
        python3 scripts/check_pred_branches.py predict/$PFX/epoch$2 > logs/${N}_${T}_branchcheck_epoch$2.out 2>&1 && { log "branch check epoch $2: OK"; return 0; }
        log "branch check epoch $2 FAILED (try $try): $(grep -E 'UNREADABLE|NONFINITE|NO pred' logs/${N}_${T}_branchcheck_epoch$2.out | head -3 | tr '\n' ' ')"
        mkdir -p predict/$PFX/bad_try$try && mv predict/$PFX/epoch$2 predict/$PFX/bad_try$try/
    done
    log "ALARM: epoch $2 test output bad after 2 tries"
}
g=0
for e in $EPOCHS; do tst_checked $g $e & g=$((g + 1)); done
wait
log "tests done"

# (5)
python3 weaver/weaver/train.py --network-config networks/ParT_${L}_$N.py --data-config data/${L}_ParT_${N}_pq.yaml \
    --model-prefix model/$PFX/net_epoch-${BA}_state.pt --export-onnx model/$PFX/epoch$BA/model.onnx > logs/${N}_${T}_export.out 2>&1
log "ONNX export epoch $BA: rc $?"
python3 scripts/onnx_closure.py networks/ParT_${L}_$N.py data/${L}_ParT_${N}_pq.yaml model/$PFX/net_epoch-${BA}_state.pt \
    model/$PFX/epoch$BA/model.onnx $TL/dy2.txt > logs/${N}_${T}_onnx_closure.out 2>&1
log "$(grep -E '^ONNX' logs/${N}_${T}_onnx_closure.out | tr '\n' ' ')"

[ -n "$AR_NOPLOTS" ] && { log "ALL DONE (no plots)"; exit 0; }

# (6) plots only without a training on this pod and below 550 GB (memory limit 720 GB); caches on local disk (AFS quota)
until ! pgrep -f "[r]un-mode train" > /dev/null && [ $(( $(cat /sys/fs/cgroup/memory.current) / 1000000000 )) -lt 550 ]; do sleep 120; done
export PLOTCACHE=/scratch/sewuchte/plotcache/${N}_${T}; mkdir -p $PLOTCACHE
MD="ParT $N $T (4 GPUs x BS $BS, LR $LR warmup 5% + cosine, 40 epochs x $SPE samples${GROUPSET:+, groups $GROUPSET})"
TD="frozen test lists $TL (batches with ids ending in 0, all class/pT folders)"
for e in $EPOCHS; do
    [ -f predict/$PFX/epoch$e/pred_dy1.root ] || continue
    lab=$([ $e = 39 ] && echo "last epoch 39" || echo "epoch $e (best validation $([ $e = $BA ] && echo accuracy || echo loss))")
    env LEPTON=$L FRIENDS=$([ $L = muon ] && echo none || echo predict/test_friends_batchX0_20261026) PRED=predict/$PFX/epoch$e OUTDIR=$PWD/$PD/final_epoch$e MODELDESC="$MD, checkpoint: $lab" \
        TESTDESC="$TD" python3 plots_electron/v5aux3_full1/make_all.py logs/$PFX > $PD.final_epoch$e.out 2>&1
    [ $L = electron ] && env LEPTON=electron PRED=predict/$PFX/epoch$e OUTDIR=$PWD/$PD/final_epoch$e/comparison/previous CMPSET=previous NEWNAME="$N $T" \
        MODELDESC="$MD, checkpoint: $lab" TESTDESC="$TD" python3 plots_electron/v5aux3_full1/compare_models.py >> $PD.final_epoch$e.out 2>&1
    log "plots epoch $e: errors $(grep -c Traceback $PD.final_epoch$e.out)"
    WWW=/eos/user/s/sewuchte/www/LeptonID/ParT2024_${L}/${N}_${T} bash plots_electron/v5aux3_full1/deploy_www.sh $PD/final_epoch$e final_epoch$e >> $LOG 2>&1
done
log "ALL DONE"
