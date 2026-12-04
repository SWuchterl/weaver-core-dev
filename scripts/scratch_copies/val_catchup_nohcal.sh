#!/bin/bash
# After the nohcal training: if the validation is not running and epoch 39 is not validated, restart it from the last
# validated epoch (the watchdog stops at epoch 39; after_run waits 90 min for the epoch-39 validation). Log: logs/chain_poda.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
log() { echo "$(date '+%F %T') $*" >> logs/chain_poda.log; }
N=v5aux3nohcal; T=nohcal; PFX=electron_ParT_$N.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.$T; VN=logs/${N}_${T}_val.nohup
SET="GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=57500000 LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
until [ -f model/$PFX/net_epoch-39_state.pt ] && ! pgrep -f "[r]un-mode train.*$PFX" > /dev/null; do sleep 60; done
sleep 120
if grep -aq "Epoch #39: Current validation" $VN || pgrep -f "[r]un-mode val.*$PFX" > /dev/null; then log "nohcal val catch-up: not needed"; exit 0; fi
last=$(grep -aoE "Epoch #[0-9]+: Current validation" $VN | tail -1 | grep -oE "[0-9]+")
log "nohcal val catch-up: restart from epoch $((last + 1))"
env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c 'source run_electron_v5.sh none > /dev/null; GPUS=0 NGPUS=1 _run $common $valopts --load-epoch '$last >> $VN 2>&1
