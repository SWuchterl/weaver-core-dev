#!/bin/bash
# After the v5aux3 full1 training: (1) wait for epoch 39 and its validation, (2) 4 tests in parallel on the frozen test lists
# (last epoch, best val-accuracy epoch, v5aux3 2-GPU, run A; + lowest val-loss epoch if different), (3) start the ID-only
# training (NET=v5aux3idonly, same settings) with validation and watchdog, (4) plots on the CPU, upload to www.
# Log: logs/after_full1.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
PFX=electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1
TL=data/filelists/test_parts2024pq_electron_batchX0_20261026
LOG=logs/after_full1.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
COMMON="NET=v5aux3 DATASET=parts2024pq RUNTAG=full1 NEPOCH=40 SPE=57500000 LRSET=7.00e-04 WARMUP=0.05 BS=2048"

# (1) training end and validation of epoch 39 (max 90 min after the training end)
until [ -f model/$PFX/net_epoch-39_state.pt ] && ! pgrep -f "[r]un-mode train.*$PFX" > /dev/null; do sleep 120; done
log "training finished"
t0=$(date +%s)
until grep -aq "Epoch #39: Current validation" logs/full1_val.nohup || [ $(( $(date +%s) - t0 )) -gt 5400 ]; do sleep 60; done
log "validation of epoch 39: $(grep -aq 'Epoch #39: Current validation' logs/full1_val.nohup && echo done || echo 'NOT done (timeout)')"
tmux kill-window -t lepid:watchdog 2>/dev/null
pkill -f "[r]un-mode val.*$PFX"
sleep 30

# best epochs from the validation log (all restarts; the weaver best_epoch file is reset by each validation restart)
read BA BL <<< $(python3 - <<'EOF'
import re
L = open("logs/full1_val.nohup", errors="ignore").read().split("\n")
acc, loss, cur = {}, {}, None
for l in L:
    m = re.search(r"Eval Loss ([\d.]+) .*Acc ([\d.]+)", l)
    if m:
        cur = (float(m.group(1)), float(m.group(2)))
    m = re.search(r"Epoch #(\d+): Current validation", l)
    if m and cur:
        e = int(m.group(1)); loss[e], acc[e] = cur; cur = None
print(max(acc, key=acc.get), min(loss, key=loss.get))
EOF
)
log "candidates: last 39, best val accuracy $BA, lowest val loss $BL"

# (2) tests in parallel (GPU g: GPUS list starting with g keeps the ddp4 prefix, the test uses the first GPU)
tst() {  # gpu epoch
    env $COMMON GPUS=$1,$(echo 0 1 2 3 | tr ' ' '\n' | grep -v "^$1$" | paste -sd,) YAMLSUFFIX=_pqtest NWORKERS=6 SPLIT=20 \
        TESTEPOCH=$2 TESTLISTS=$TL bash -c "source run_electron_v5.sh test" > logs/full1_test_epoch$2.nohup 2>&1
    log "test epoch $2 on GPU $1: rc $? errors $(grep -c Traceback logs/full1_test_epoch$2.nohup)"
}
old() {  # gpu net yaml model
    O=$4.on_parts2024pq; mkdir -p logs/$O predict/$O
    G=$(for g in dy1 dy2 dy3 tt1 tt2 tt3; do echo -n "$g:$TL/$g.txt "; done)
    CUDA_VISIBLE_DEVICES=$1 python3 weaver/weaver/train.py --gpus 0 --network-config networks/ParT_electron_$2.py --data-config ./data/$3.yaml \
        --model-prefix model/$4/net --num-workers 6 --fetch-step 1 --data-split-num 20 --prefetch-factor 1 --batch-size 2048 --use-amp \
        --run-mode test --data-test $G --predict-output predict/$O/pred.root --log-file logs/$O/test.log > logs/$O/test.nohup 2>&1
    log "test $4 on GPU $1: rc $? errors $(grep -c Traceback logs/$O/test.nohup)"
}
B=ddp2-bs1024-lr2p50e-04.nepoch20
(tst 0 39; [ "$BL" != "$BA" ] && [ "$BL" != 39 ] && tst 0 $BL) &
([ "$BA" != 39 ] && tst 1 $BA) &
old 2 v5aux3 electron_ParT_v5aux3_oldscale_pqtest electron_ParT_v5aux3.$B.parts2024.test1 &
old 3 v5aux electron_ParT_v5aux_v3_pqtest electron_ParT_v5aux.$B.fromjules_v3.test1 &
wait
log "tests done"

# (3) ID-only training, same settings, with validation and watchdog
N=v5aux3idonly
NP=electron_ParT_$N.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1
tmux new-window -t lepid -n idonly "env GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=full1 NEPOCH=40 SPE=57500000 LRSET=7.00e-04 \
    WARMUP=0.05 NWORKERS=10 SPLIT=2000 BS=2048 bash -c 'source run_electron_v5.sh train' 2>&1 | tee -a logs/${N}_full1_train.nohup; sleep 86400"
log "ID-only training started ($NP)"
sleep 900
tmux new-window -t lepid -n idonly_val "env GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=full1 NEPOCH=40 SPE=57500000 \
    LRSET=7.00e-04 WARMUP=0.05 NWORKERS=2 WEAVER_PARQUET_CACHE=2 SPLIT=2000 BS=2048 bash -c 'source run_electron_v5.sh val' 2>&1 \
    | tee -a logs/${N}_full1_val.nohup; sleep 86400"
tmux new-window -t lepid -n idonly_wd "WD_NET=$N WD_RUNTAG=full1 bash scripts/watchdog_run.sh; sleep 86400"
log "ID-only validation and watchdog started"

# (4) plots on the CPU (light), upload
MD="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4 warmup 5% + cosine, 40 epochs x 57.5 M = 2.3 G training electron samples; restart after epoch 18, file list 89 650 -> 98 423 files)"
TD="frozen test lists $TL (batches with ids ending in 0, all class/pT folders)"
for e in 39 $BA $BL; do
    [ -d plots_electron/v5aux3_full1/final_epoch$e ] && continue
    lab=$([ $e = 39 ] && echo "last epoch 39" || echo "epoch $e (best validation $([ $e = $BA ] && echo accuracy || echo loss))")
    env LEPTON=electron PRED=predict/$PFX/epoch$e OUTDIR=$PWD/plots_electron/v5aux3_full1/final_epoch$e MODELDESC="$MD, checkpoint: $lab" \
        TESTDESC="$TD" python3 plots_electron/v5aux3_full1/make_all.py logs/$PFX > plots_electron/v5aux3_full1/final_epoch$e.out 2>&1
    env LEPTON=electron PRED=predict/$PFX/epoch$e OUTDIR=$PWD/plots_electron/v5aux3_full1/final_epoch$e/comparison/previous CMPSET=previous \
        MODELDESC="$MD, checkpoint: $lab" TESTDESC="$TD" python3 plots_electron/v5aux3_full1/compare_models.py >> plots_electron/v5aux3_full1/final_epoch$e.out 2>&1
    log "plots epoch $e: errors $(grep -c Traceback plots_electron/v5aux3_full1/final_epoch$e.out)"
    bash plots_electron/v5aux3_full1/deploy_www.sh plots_electron/v5aux3_full1/final_epoch$e final_epoch$e >> $LOG 2>&1
done
log "ALL DONE"
