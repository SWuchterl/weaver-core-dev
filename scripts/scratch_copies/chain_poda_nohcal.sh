#!/bin/bash
# Pod a (31 Oct): v5aux3nohcal ablation (no HCAL encoder), full1 settings: training + val (after 15 min) + watchdog + after_run
# (with plots) + val catch-up after the training. Runs from /scratch copies. Log: logs/chain_poda.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
log() { echo "$(date '+%F %T') $*" >> logs/chain_poda.log; }
N=v5aux3nohcal; T=nohcal
SET="GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=57500000 LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
setsid nohup env $SET NWORKERS=10 bash -c "source run_electron_v5.sh train" > logs/${N}_${T}_train.nohup 2>&1 < /dev/null &
log "nohcal training started"
sleep 900
setsid nohup env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c "source run_electron_v5.sh val" > logs/${N}_${T}_val.nohup 2>&1 < /dev/null &
WD_NET=$N WD_RUNTAG=$T setsid nohup bash /scratch/sewuchte/scripts/watchdog_run.sh > /dev/null 2>&1 < /dev/null &
AR_NET=$N AR_TAG=$T AR_VN=logs/${N}_${T}_val.nohup AR_WD=logs/${N}_${T}_watchdog.log setsid nohup bash /scratch/sewuchte/scripts/after_run.sh > /dev/null 2>&1 < /dev/null &
setsid nohup bash /scratch/sewuchte/scripts/val_catchup_nohcal.sh > /dev/null 2>&1 < /dev/null &
log "nohcal val, watchdog, after_run and val catch-up started; chain done"
