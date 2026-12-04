#!/bin/bash
# Pod a (30 Oct, user: muon trial run on the split as it is): wait for the norh after_run -> apply the muon patches ->
# muon v5aux3 training (SPE 47.5 M) + val (after 15 min) + watchdog + after_run. Runs from /scratch copies. Log: logs/chain_poda.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
log() { echo "$(date '+%F %T') $*" >> logs/chain_poda.log; }
log "muon chain started (waiting for the norh after_run)"
until grep -aqE "ALL DONE|ALARM" logs/after_v5aux3norh_norh.log && ! pgrep -f "[a]fter_run.sh|[v]al_catchup_norh|run-mode (test|val).*norh" > /dev/null; do sleep 120; done
log "norh after_run: $(tail -1 logs/after_v5aux3norh_norh.log | cut -c1-120)"
for p in scripts/muon_prep_patches/*.patch; do patch -p1 -s < $p || { log "ALARM: patch $p failed, muon not started"; exit 1; }; done
cp scripts/watchdog_run.sh scripts/after_run.sh /scratch/sewuchte/scripts/
log "muon patches applied, scripts copied to /scratch"
N=v5aux3; T=trial1; L=muon; S=47500000
SET="LEPTON=$L GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=$S LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
setsid nohup env $SET NWORKERS=10 bash -c "source run_electron_v5.sh train" > logs/${N}_${T}_train.nohup 2>&1 < /dev/null &
log "muon training started"
sleep 900
setsid nohup env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c "source run_electron_v5.sh val" > logs/${N}_${T}_val.nohup 2>&1 < /dev/null &
WD_LEPTON=$L WD_SPE=$S WD_NET=$N WD_RUNTAG=$T setsid nohup bash /scratch/sewuchte/scripts/watchdog_run.sh > /dev/null 2>&1 < /dev/null &
AR_LEPTON=$L AR_NET=$N AR_TAG=$T AR_VN=logs/${N}_${T}_val.nohup AR_WD=logs/${N}_${T}_watchdog.log setsid nohup bash /scratch/sewuchte/scripts/after_run.sh > /dev/null 2>&1 < /dev/null &
log "muon val, watchdog and after_run started; chain done"
