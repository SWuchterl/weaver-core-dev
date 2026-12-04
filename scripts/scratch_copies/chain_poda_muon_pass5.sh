#!/bin/bash
# Pod a (2 Nov): muon v5aux3, 5 passes over the train part (SPE 275 M x 40 epochs), validation 3 M per epoch, same split and
# test set as trial1. Training + val (after 15 min) + watchdog + after_run. Runs from /scratch copies. Log: logs/chain_poda.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
export SPEVAL=3000000  # inherited by the val and by the watchdog restarts
log() { echo "$(date '+%F %T') $*" >> logs/chain_poda.log; }
N=v5aux3; T=pass5; L=muon; S=275000000
SET="LEPTON=$L GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=$S LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
setsid nohup env $SET NWORKERS=10 bash -c "source run_electron_v5.sh train" > logs/${N}_${T}_train.nohup 2>&1 < /dev/null &
log "muon pass5 training started (SPE $S, SPEVAL $SPEVAL)"
sleep 900
setsid nohup env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c "source run_electron_v5.sh val" > logs/${N}_${T}_val.nohup 2>&1 < /dev/null &
WD_LEPTON=$L WD_SPE=$S WD_NET=$N WD_RUNTAG=$T setsid nohup bash /scratch/sewuchte/scripts/watchdog_run.sh > /dev/null 2>&1 < /dev/null &
AR_LEPTON=$L AR_NET=$N AR_TAG=$T AR_VN=logs/${N}_${T}_val.nohup AR_WD=logs/${N}_${T}_watchdog.log setsid nohup bash /scratch/sewuchte/scripts/after_run.sh > /dev/null 2>&1 < /dev/null &
log "muon pass5 val, watchdog and after_run started; chain done"
