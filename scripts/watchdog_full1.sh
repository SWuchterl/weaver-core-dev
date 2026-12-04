#!/bin/bash
# Watchdog for the v5aux3 full1 training: every 5 min check training and validation; restart with autorecover (max 3)
# and the validation from the last validated epoch (2 workers, 2-file byte cache; only below 550 GB). Log: logs/full1_watchdog.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
PFX=electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1
SET="GPUS=0,1,2,3 NET=v5aux3 YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=full1 NEPOCH=40 SPE=57500000 LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
LOG=logs/full1_watchdog.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }
running() { pgrep -f "[r]un-mode $1 .*$PFX" > /dev/null || pgrep -f "[r]un-mode $1.*parts2024pq.full1" > /dev/null; }
nt=0; nv=0
log "watchdog started"
while true; do
    if [ -f model/$PFX/net_epoch-39_state.pt ]; then log "training done (epoch 39 saved), watchdog stops"; exit 0; fi
    if ! running train; then
        sleep 60
        if ! running train && [ ! -f model/$PFX/net_epoch-39_state.pt ]; then
            nt=$((nt + 1))
            log "ALARM: training not running (restart $nt of 3). Last errors: $(grep -a 'Error' logs/full1_train.nohup | grep -v isTimeError | tail -2 | tr '\n' ' ' | cut -c1-300)"
            if [ $nt -gt 3 ]; then log "ALARM: more than 3 restarts, manual action needed, watchdog stops"; exit 1; fi
            echo "RESTART by watchdog $(date)" >> logs/full1_train.nohup
            env $SET NWORKERS=10 bash -c "source run_electron_v5.sh autorecover" >> logs/full1_train.nohup 2>&1 &
            sleep 600
            continue
        fi
    fi
    if running train && ! running val; then
        mem=$(( $(cat /sys/fs/cgroup/memory.current) / 1000000000 ))
        last=$(grep -aoE "Epoch #[0-9]+: Current validation" logs/full1_val.nohup | tail -1 | grep -oE "[0-9]+")
        if [ $mem -lt 550 ] && [ -n "$last" ]; then
            nv=$((nv + 1))
            log "validation not running: restart $nv from epoch $((last + 1)) (memory $mem GB)"
            env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c 'source run_electron_v5.sh none > /dev/null; GPUS=0 NGPUS=1 _run $common $valopts --load-epoch '$last >> logs/full1_val.nohup 2>&1 &
        fi
    fi
    sleep 300
done
