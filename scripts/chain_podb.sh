#!/bin/bash
# Pod b chain: idflip after_run done -> 17 trial tests -> binary training (+ val, watchdog, after_run without 6-class plots).
# Log: logs/chain_podb.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
LOG=logs/chain_podb.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }
log "chain started"
until grep -qE "ALL DONE|ALARM" logs/after_v5aux3noreg_idflip.log; do sleep 120; done
log "idflip after_run: $(tail -1 logs/after_v5aux3noreg_idflip.log)"
until ! pgrep -f "[r]un-mode (train|val|test)" > /dev/null; do sleep 60; done

log "trial tests start"
NWORKERS=6 bash scripts/run_trials_on_parts2024pq.sh >> logs/trials_podb.log 2>&1
log "trial tests done: $(grep -c 'rc 0 errors 0' logs/trials_podb.log) of 17 with rc 0 and no errors"
until ! pgrep -f "[r]un-mode (train|val|test)" > /dev/null; do sleep 60; done

N=v5aux3binary; T=binary
PFX=electron_ParT_$N.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.$T
SET="GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=57500000 LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
setsid nohup env $SET NWORKERS=10 bash -c "source run_electron_v5.sh train" > logs/${N}_${T}_train.nohup 2>&1 < /dev/null &
log "binary training started ($PFX)"
sleep 900
setsid nohup env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c "source run_electron_v5.sh val" > logs/${N}_${T}_val.nohup 2>&1 < /dev/null &
WD_NET=$N WD_RUNTAG=$T setsid nohup bash scripts/watchdog_run.sh > /dev/null 2>&1 < /dev/null &
AR_NET=$N AR_TAG=$T AR_VN=logs/$PFX/val.log AR_WD=logs/${N}_${T}_watchdog.log AR_NOPLOTS=1 setsid nohup bash scripts/after_run.sh > /dev/null 2>&1 < /dev/null &
log "binary val, watchdog and after_run started; chain done"
