#!/bin/bash
# Comparisons for full1, one at a time, caches on /scratch (AFS quota). Log: logs/full1_tests_now.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
P=electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1; TL=data/filelists/test_parts2024pq_electron_batchX0_20261026
W=/eos/user/s/sewuchte/www/LeptonID/ParT2024_electron/v5aux3_full1; C=/scratch/sewuchte/plotcache/full1; mkdir -p $C
log() { echo "$(date '+%F %T') $*" >> logs/full1_tests_now.log; }
while kill -0 785046 2>/dev/null; do sleep 30; done
O=plots_electron/v5aux3_full1/final_epoch39
log "comparison/previous epoch 39: errors $(grep -c Traceback $O.cmp_previous.out)"
WWW=$W/final_epoch39/comparison bash plots_electron/v5aux3_full1/deploy_www.sh $O/comparison/previous previous >> logs/full1_tests_now.log 2>&1
mv $O/comparison/previous/*.parquet $C/ && log "epoch 39 comparison caches moved to $C"
O=plots_electron/v5aux3_full1/final_epoch25
env LEPTON=electron PRED=predict/$P/epoch25 OUTDIR=$PWD/$O/comparison/previous CMPSET=previous PLOTCACHE=$C \
    MODELDESC="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4, 40 x 57.5 M), checkpoint: epoch 25 (best validation)" TESTDESC="frozen test lists $TL" \
    python3 plots_electron/v5aux3_full1/compare_models.py > $O.cmp_previous.out 2>&1
log "comparison/previous epoch 25: errors $(grep -c Traceback $O.cmp_previous.out)"
WWW=$W/final_epoch25/comparison bash plots_electron/v5aux3_full1/deploy_www.sh $O/comparison/previous previous >> logs/full1_tests_now.log 2>&1
O=plots_electron/v5aux3_full1/final_epoch39/comparison/epoch39_vs_25
env LEPTON=electron PRED=predict/$P/epoch39 OUTDIR=$PWD/$O CMPSET=epochs NEWNAME="same run, epoch39 (last)" CMP_EPOCH=predict/$P/epoch25 PLOTCACHE=$C \
    MODELDESC="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4, 40 x 57.5 M), checkpoint: last epoch 39" TESTDESC="frozen test lists $TL" \
    python3 plots_electron/v5aux3_full1/compare_models.py > $O.out 2>&1
log "comparison epoch 39 vs 25: errors $(grep -c Traceback $O.out)"
WWW=$W/final_epoch39/comparison bash plots_electron/v5aux3_full1/deploy_www.sh $O epoch39_vs_25 >> logs/full1_tests_now.log 2>&1
log "ALL COMPARISONS DONE; AFS $(fs lq . | tail -1 | awk '{print $4}')"
