#!/bin/bash
# Pod a (option C, user 28 Oct): wait for idonly epoch 39 + its validation -> stop idonly val/watchdog -> binary training
# + val (after 15 min) + watchdog + after_run (no 6-class plots). Runs from /scratch copies. Log: logs/chain_poda.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
log() { echo "$(date '+%F %T') $*" >> logs/chain_poda.log; }
IP=electron_ParT_v5aux3idonly.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1
log "chain started (waiting for idonly epoch 39)"
until [ -f model/$IP/net_epoch-39_state.pt ] && ! pgrep -f "[r]un-mode train.*$IP" > /dev/null; do sleep 60; done
log "idonly training finished"
t0=$(date +%s)
until grep -aq "Epoch #39: Current validation" logs/v5aux3idonly_full1_val.nohup || [ $(( $(date +%s) - t0 )) -gt 2700 ]; do sleep 30; done
log "idonly validation epoch 39: $(grep -aq 'Epoch #39: Current validation' logs/v5aux3idonly_full1_val.nohup && echo done || echo 'NOT done (timeout 45 min)')"
tmux kill-window -t lepid:idonly_wd 2>/dev/null; pkill -f "[r]un-mode val.*$IP"; sleep 30
N=v5aux3binary; T=binary
SET="GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=57500000 LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
setsid nohup env $SET NWORKERS=10 bash -c "source run_electron_v5.sh train" > logs/${N}_${T}_train.nohup 2>&1 < /dev/null &
log "binary training started"
sleep 900
setsid nohup env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c "source run_electron_v5.sh val" > logs/${N}_${T}_val.nohup 2>&1 < /dev/null &
WD_NET=$N WD_RUNTAG=$T setsid nohup bash /scratch/sewuchte/scripts/watchdog_run.sh > /dev/null 2>&1 < /dev/null &
AR_NET=$N AR_TAG=$T AR_VN=logs/${N}_${T}_val.nohup AR_WD=logs/${N}_${T}_watchdog.log AR_NOPLOTS=1 setsid nohup bash /scratch/sewuchte/scripts/after_run.sh > /dev/null 2>&1 < /dev/null &
log "binary val, watchdog and after_run started; chain done"
