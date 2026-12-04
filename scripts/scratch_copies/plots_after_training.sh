#!/bin/bash
# Comparison plots vs full1 epoch 39 after the binary training stops (trial tests run on pod b);
# loss_ladder after the binary after_run. Log: logs/trials_plots.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
LOG=logs/trials_plots.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }
log "plots_after_training started"
until ! pgrep -f "[r]un-mode train" > /dev/null; do sleep 120; done
log "binary training gone; plots start ($(( $(cat /sys/fs/cgroup/memory.current) / 1000000000 )) GB)"
for d in predict/*.on_parts2024pq; do
    python3 scripts/check_pred_branches.py $d > $d.branchcheck.out 2>&1 && log "branch check $d: OK" || log "branch check $d FAILED"
done
P=electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1; TL=data/filelists/test_parts2024pq_electron_batchX0_20261026
W=/eos/user/s/sewuchte/www/LeptonID/ParT2024_electron/v5aux3_full1/final_epoch39/comparison; C=/scratch/sewuchte/plotcache/full1
cmp() {
    O=plots_electron/v5aux3_full1/final_epoch39/comparison/$1
    env LEPTON=electron PRED=predict/$P/epoch39 OUTDIR=$PWD/$O CMPSET=$1 PLOTCACHE=$C \
        MODELDESC="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4, 40 x 57.5 M), checkpoint: last epoch 39" TESTDESC="frozen test lists $TL" \
        python3 plots_electron/v5aux3_full1/compare_models.py > $O.out 2>&1
    log "comparison $1: errors $(grep -c Traceback $O.out)"
    WWW=$W bash plots_electron/v5aux3_full1/deploy_www.sh $O $1 >> $LOG 2>&1
}
mkdir -p plots_electron/v5aux3_full1/final_epoch39/comparison
for s in architectures data_inputs seeds aux_heads; do cmp $s; done
until grep -qE "ALL DONE|ALARM" logs/after_v5aux3binary_binary.log; do sleep 120; done
log "binary after_run: $(tail -1 logs/after_v5aux3binary_binary.log)"
cmp loss_ladder
log "ALL DONE"
