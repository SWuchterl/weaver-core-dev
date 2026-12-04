#!/bin/bash
# ablation comparison full1 (epoch 39) vs norh (epoch 39), CPU. Log: logs/trials_plots.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
LOG=logs/trials_plots.log; log() { echo "$(date '+%F %T') $*" >> $LOG; }
P=electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1; TL=data/filelists/test_parts2024pq_electron_batchX0_20261026
W=/eos/user/s/sewuchte/www/LeptonID/ParT2024_electron/v5aux3_full1/final_epoch39/comparison; C=/scratch/sewuchte/plotcache/full1
O=plots_electron/v5aux3_full1/final_epoch39/comparison/ablation; mkdir -p $(dirname $O)
log "comparison ablation (full1 vs norh) started"
env LEPTON=electron PRED=predict/$P/epoch39 OUTDIR=$PWD/$O CMPSET=ablation PLOTCACHE=$C \
    MODELDESC="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4, 40 x 57.5 M), checkpoint: last epoch 39" TESTDESC="frozen test lists $TL" \
    nice python3 plots_electron/v5aux3_full1/compare_models.py > $O.out 2>&1
log "comparison ablation: errors $(grep -c Traceback $O.out)"
WWW=$W bash plots_electron/v5aux3_full1/deploy_www.sh $O ablation >> $LOG 2>&1
log "ablation ALL DONE"
