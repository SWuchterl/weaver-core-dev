#!/bin/bash
# Pod a (Dec): muon v5aux3 with GROUPSET=dzfix (less low-pT DY signal in the training), validation on the trial1 groups.
# (1) dzfix1: as trial1 (SPE 47.5 M x 40, about 1.1 passes, ~10 h); (2) after its after_run ALL DONE: dzfix12p
# (SPE 519 M x 40, about 12 passes, ~4.4 days). Run from a /scratch copy. Log: logs/chain_poda.log
# Step (2) did NOT run: chain stopped 2026-12-04 20:42 (user: BS 4096); the long run is chain_poda_muon_dzfix_long.sh
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
export SPEVAL=3000000
export GROUPSET=dzfix  # inherited by the val and by the watchdog restarts (else a restart uses the old groups)
NW=${NW:-10}; export PREFETCH=${PREFETCH:-1}
log() { echo "$(date '+%F %T') $*" >> logs/chain_poda.log; }
mkdir -p /scratch/sewuchte/scripts && cp scripts/watchdog_run.sh scripts/after_run.sh /scratch/sewuchte/scripts/
N=v5aux3; L=muon
run() {  # $1 RUNTAG, $2 SPE
    local T=$1 S=$2
    local SET="LEPTON=$L GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=$S LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
    setsid nohup env $SET NWORKERS=$NW bash -c "source run_electron_v5.sh train" > logs/${N}_${T}_train.nohup 2>&1 < /dev/null &
    log "muon $T training started (GROUPSET $GROUPSET, SPE $S, NWORKERS $NW, PREFETCH $PREFETCH)"
    sleep 900
    setsid nohup env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c "source run_electron_v5.sh val" > logs/${N}_${T}_val.nohup 2>&1 < /dev/null &
    WD_LEPTON=$L WD_SPE=$S WD_NET=$N WD_RUNTAG=$T setsid nohup bash /scratch/sewuchte/scripts/watchdog_run.sh > /dev/null 2>&1 < /dev/null &
    AR_LEPTON=$L AR_NET=$N AR_TAG=$T AR_VN=logs/${N}_${T}_val.nohup AR_WD=logs/${N}_${T}_watchdog.log setsid nohup bash /scratch/sewuchte/scripts/after_run.sh > /dev/null 2>&1 < /dev/null &
    log "muon $T val, watchdog and after_run started"
}
run dzfix1 47500000
until grep -aqE "ALL DONE|ALARM" logs/after_${N}_dzfix1.log 2>/dev/null; do sleep 300; done
grep -aq ALARM logs/after_${N}_dzfix1.log && { log "ALARM in dzfix1 after_run, dzfix12p NOT started"; exit 1; }
until ! pgrep -f "[r]un-mode (train|val|test).*dzfix1" > /dev/null; do sleep 60; done
run dzfix12p 519000000
log "chain done"
