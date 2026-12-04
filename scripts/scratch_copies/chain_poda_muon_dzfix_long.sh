#!/bin/bash
# Pod a (Dec): after the dzfix1 after_run ALL DONE: muon v5aux3 dzfix14p, GROUPSET=dzfix, BS 4096 per GPU (+22 % samples/s
# vs 2048, 48 of 80 GB), LR 9.9e-4 (7e-4 x sqrt 2), SPE 605 M x 40 = about 14 passes over 1.73 B training rows, ~4.4 days.
# Validation on the trial1 groups. Own /scratch script copies (dzfix1 still runs from /scratch/sewuchte/scripts). Log: logs/chain_poda.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
export SPEVAL=3000000
export GROUPSET=dzfix  # inherited by the val and by the watchdog restarts (else a restart uses the old groups)
log() { echo "$(date '+%F %T') $*" >> logs/chain_poda.log; }
D=/scratch/sewuchte/scripts_long; mkdir -p $D && cp scripts/watchdog_run.sh scripts/after_run.sh $D/
N=v5aux3; L=muon; T=dzfix14p; S=605000000; B=4096; LR=9.90e-04
log "muon $T waits for the dzfix1 after_run"
until grep -aqE "ALL DONE|ALARM" logs/after_${N}_dzfix1.log 2>/dev/null; do sleep 300; done
grep -aq ALARM logs/after_${N}_dzfix1.log && { log "ALARM in dzfix1 after_run, $T NOT started"; exit 1; }
until ! pgrep -f "[r]un-mode (train|val|test).*dzfix1" > /dev/null; do sleep 60; done
SET="LEPTON=$L GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=$S LRSET=$LR WARMUP=0.05 SPLIT=2000 BS=$B"
setsid nohup env $SET NWORKERS=10 bash -c "source run_electron_v5.sh train" > logs/${N}_${T}_train.nohup 2>&1 < /dev/null &
log "muon $T training started (GROUPSET $GROUPSET, BS $B, LR $LR, SPE $S)"
sleep 900
setsid nohup env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c "source run_electron_v5.sh val" > logs/${N}_${T}_val.nohup 2>&1 < /dev/null &
WD_LEPTON=$L WD_SPE=$S WD_NET=$N WD_RUNTAG=$T WD_BS=$B WD_LR=$LR setsid nohup bash $D/watchdog_run.sh > /dev/null 2>&1 < /dev/null &
AR_LEPTON=$L AR_NET=$N AR_TAG=$T AR_BS=$B AR_LR=$LR AR_SPE=$S AR_VN=logs/${N}_${T}_val.nohup AR_WD=logs/${N}_${T}_watchdog.log setsid nohup bash $D/after_run.sh > /dev/null 2>&1 < /dev/null &
log "muon $T val, watchdog and after_run started; chain done"
