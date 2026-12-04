#!/bin/bash
# full1 tests while the idonly training runs (user decision B, 2026-10-27): epochs 39 and 25 in parallel on GPUs 0 / 1
# (3 workers each), then the 2 old models; memory guard: above 680 GB only the tests are stopped. Then branch check,
# plots on the CPU, upload. Log: logs/full1_tests_now.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
PFX=electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1
TL=data/filelists/test_parts2024pq_electron_batchX0_20261026
LOG=logs/full1_tests_now.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
COMMON="NET=v5aux3 DATASET=parts2024pq RUNTAG=full1 NEPOCH=40 SPE=57500000 LRSET=7.00e-04 WARMUP=0.05 BS=2048"
guard() {
    while sleep 10; do
        m=$(( $(cat /sys/fs/cgroup/memory.current) / 1000000000 ))
        if [ $m -gt 680 ]; then log "memory $m GB > 680: stopping the test processes"; pkill -f "[r]un-mode test"; fi
    done
}
guard & GP=$!
tst() {  # gpu epoch
    env $COMMON GPUS=$1,$(echo 0 1 2 3 | tr ' ' '\n' | grep -v "^$1$" | paste -sd,) YAMLSUFFIX=_pqtest NWORKERS=3 SPLIT=20 \
        TESTEPOCH=$2 TESTLISTS=$TL bash -c "source run_electron_v5.sh test" > logs/full1_test_epoch$2.nohup 2>&1
    log "test epoch $2 on GPU $1: rc $? errors $(grep -c Traceback logs/full1_test_epoch$2.nohup)"
    python3 scripts/check_pred_branches.py predict/$PFX/epoch$2 > logs/full1_branchcheck_epoch$2.out 2>&1 && log "branch check epoch $2: OK" \
        || log "branch check epoch $2 FAILED: $(tail -3 logs/full1_branchcheck_epoch$2.out | tr '\n' ' ')"
}
old() {  # gpu net yaml model
    O=$4.on_parts2024pq; mkdir -p logs/$O predict/$O
    G=$(for g in dy1 dy2 dy3 tt1 tt2 tt3; do echo -n "$g:$TL/$g.txt "; done)
    CUDA_VISIBLE_DEVICES=$1 python3 weaver/weaver/train.py --gpus 0 --network-config networks/ParT_electron_$2.py --data-config ./data/$3.yaml \
        --model-prefix model/$4/net --num-workers 3 --fetch-step 1 --data-split-num 20 --prefetch-factor 1 --batch-size 2048 --use-amp \
        --run-mode test --data-test $G --predict-output predict/$O/pred.root --log-file logs/$O/test.log > logs/$O/test.nohup 2>&1
    log "test $4 on GPU $1: rc $? errors $(grep -c Traceback logs/$O/test.nohup)"
}
plots() {  # epoch label
    MD="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4 warmup 5% + cosine, 40 epochs x 57.5 M = 2.3 G training electron samples; restart after epoch 18, file list 89 650 -> 98 423 files)"
    TD="frozen test lists $TL (batches with ids ending in 0, all class/pT folders)"
    O=plots_electron/v5aux3_full1/final_epoch$1
    env LEPTON=electron PRED=predict/$PFX/epoch$1 OUTDIR=$PWD/$O MODELDESC="$MD, checkpoint: $2" TESTDESC="$TD" \
        python3 plots_electron/v5aux3_full1/make_all.py logs/$PFX > $O.out 2>&1
    log "plots epoch $1: errors $(grep -c Traceback $O.out)"
}
cmp() {  # epoch label
    MD="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4, 40 x 57.5 M), checkpoint: $2"
    O=plots_electron/v5aux3_full1/final_epoch$1
    env LEPTON=electron PRED=predict/$PFX/epoch$1 OUTDIR=$PWD/$O/comparison/previous CMPSET=previous MODELDESC="$MD" \
        TESTDESC="frozen test lists $TL" python3 plots_electron/v5aux3_full1/compare_models.py >> $O.out 2>&1
    log "comparison epoch $1: errors $(grep -c Traceback $O.out)"
}
tst 0 39 & T1=$!
tst 1 25 & T2=$!
wait $T1 $T2
log "candidate tests done"
(plots 39 "last epoch 39" && plots 25 "epoch 25 (best validation accuracy and loss)"
 for e in 39 25; do bash plots_electron/v5aux3_full1/deploy_www.sh plots_electron/v5aux3_full1/final_epoch$e final_epoch$e >> $LOG 2>&1; done
 log "plots of the candidates uploaded") &
PL=$!
B=ddp2-bs1024-lr2p50e-04.nepoch20
old 0 v5aux3 electron_ParT_v5aux3_oldscale_pqtest electron_ParT_v5aux3.$B.parts2024.test1 & O1=$!
old 1 v5aux electron_ParT_v5aux_v3_pqtest electron_ParT_v5aux.$B.fromjules_v3.test1 & O2=$!
wait $O1 $O2
log "old-model tests done"
wait $PL
for e in 39 25; do cmp $e "$([ $e = 39 ] && echo 'last epoch 39' || echo 'epoch 25 (best validation)')"
    bash plots_electron/v5aux3_full1/deploy_www.sh plots_electron/v5aux3_full1/final_epoch$e final_epoch$e >> $LOG 2>&1; done
kill $GP
log "ALL DONE"
