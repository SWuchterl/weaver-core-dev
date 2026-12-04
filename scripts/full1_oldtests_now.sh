#!/bin/bash
# After the epoch 39 vs 25 comparison: the 2 old-model tests (GPUs 0, 1; 3 workers each; NO plot job at the same time),
# memory guard 680 GB (tests only), then comparison/previous for epochs 39 and 25, upload. Log: logs/full1_tests_now.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
PFX=electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1
TL=data/filelists/test_parts2024pq_electron_batchX0_20261026
LOG=logs/full1_tests_now.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
while pgrep -f "[c]ompare_models.py" > /dev/null || pgrep -f "[m]ake_all.py" > /dev/null; do sleep 30; done
(while sleep 10; do m=$(( $(cat /sys/fs/cgroup/memory.current) / 1000000000 )); [ $m -gt 680 ] && { log "memory $m GB > 680: stopping the test processes"; pkill -f "[r]un-mode test"; }; done) & GP=$!
old() {  # gpu net yaml model
    O=$4.on_parts2024pq; rm -f predict/$O/pred_*.root; mkdir -p logs/$O predict/$O
    G=$(for g in dy1 dy2 dy3 tt1 tt2 tt3; do echo -n "$g:$TL/$g.txt "; done)
    CUDA_VISIBLE_DEVICES=$1 python3 weaver/weaver/train.py --gpus 0 --network-config networks/ParT_electron_$2.py --data-config ./data/$3.yaml \
        --model-prefix model/$4/net --num-workers 3 --fetch-step 1 --data-split-num 20 --prefetch-factor 1 --batch-size 2048 --use-amp \
        --run-mode test --data-test $G --predict-output predict/$O/pred.root --log-file logs/$O/test.log > logs/$O/test.nohup 2>&1
    log "test $4 on GPU $1: rc $? errors $(grep -c Traceback logs/$O/test.nohup)"
    python3 scripts/check_pred_branches.py predict/$O > logs/$O/branchcheck.out 2>&1 && log "branch check $O: OK" || log "branch check $O FAILED"
}
B=ddp2-bs1024-lr2p50e-04.nepoch20
old 0 v5aux3 electron_ParT_v5aux3_oldscale_pqtest electron_ParT_v5aux3.$B.parts2024.test1 & O1=$!
old 1 v5aux electron_ParT_v5aux_v3_pqtest electron_ParT_v5aux.$B.fromjules_v3.test1 & O2=$!
wait $O1 $O2
kill $GP
log "old-model tests done (2nd try)"
for e in 39 25; do
    lab=$([ $e = 39 ] && echo 'last epoch 39' || echo 'epoch 25 (best validation)')
    O=plots_electron/v5aux3_full1/final_epoch$e
    rm -f $O/comparison/previous/compare_previous.parquet
    env LEPTON=electron PRED=predict/$PFX/epoch$e OUTDIR=$PWD/$O/comparison/previous CMPSET=previous \
        MODELDESC="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4, 40 x 57.5 M), checkpoint: $lab" TESTDESC="frozen test lists $TL" \
        python3 plots_electron/v5aux3_full1/compare_models.py > $O.cmp_previous.out 2>&1
    log "comparison/previous epoch $e: errors $(grep -c Traceback $O.cmp_previous.out)"
    WWW=/eos/user/s/sewuchte/www/LeptonID/ParT2024_electron/v5aux3_full1/final_epoch$e/comparison bash plots_electron/v5aux3_full1/deploy_www.sh \
        $O/comparison/previous previous >> $LOG 2>&1
done
log "ALL DONE (old models + comparison/previous)"
