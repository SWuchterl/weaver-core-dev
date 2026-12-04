#!/bin/bash
# Watchdog for one training (generic): every 5 min check training and validation; restart with autorecover (max 3)
# Usage: WD_NET=v5aux3idonly WD_RUNTAG=full1 bash scripts/watchdog_run.sh   (other settings as the full1 run)
# and the validation from the last validated epoch (2 workers, 2-file byte cache; only below 550 GB). Log: logs/full1_watchdog.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
N=${WD_NET:-v5aux3}; T=${WD_RUNTAG:-full1}; L=${WD_LEPTON:-electron}; SPE=${WD_SPE:-57500000}  # muon: WD_LEPTON=muon WD_SPE=<n>
BS=${WD_BS:-2048}; LR=${WD_LR:-7.00e-04}
PFX=${L}_ParT_$N.ddp4-bs$BS-lr$(echo $LR | tr . p).nepoch40.parts2024pq.$T
SET="LEPTON=$L GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=$SPE LRSET=$LR WARMUP=0.05 SPLIT=2000 BS=$BS"
LOG=logs/${N}_${T}_watchdog.log; TN=logs/${N}_${T}_train.nohup; VN=logs/${N}_${T}_val.nohup
log() { echo "$(date '+%F %T') $*" >> $LOG; }
running() { pgrep -f "[r]un-mode $1.*$PFX" > /dev/null; }
nt=0; nv=0
log "watchdog started"
while true; do
    if [ -f model/$PFX/net_epoch-39_state.pt ]; then log "training done (epoch 39 saved), watchdog stops"; exit 0; fi
    if ! running train; then
        sleep 60
        if ! running train && [ ! -f model/$PFX/net_epoch-39_state.pt ]; then
            nt=$((nt + 1))
            log "ALARM: training not running (restart $nt of 3). Last errors: $(grep -a 'Error' $TN | grep -v isTimeError | tail -2 | tr '\n' ' ' | cut -c1-300)"
            if [ $nt -gt 3 ]; then log "ALARM: more than 3 restarts, manual action needed, watchdog stops"; exit 1; fi
            echo "RESTART by watchdog $(date)" >> $TN
            env $SET NWORKERS=10 GPUCHECK_MIB=20000 bash -c "source run_electron_v5.sh autorecover" >> $TN 2>&1 &
            sleep 600
            continue
        fi
    fi
    if running train && ! running val; then
        mem=$(( ( $(awk '/^anon /{a=$2} /^shmem /{s=$2} END{print a+s}' /sys/fs/cgroup/memory.stat) ) / 1000000000 ))  # anon + shmem: the page cache can be freed by the kernel
        last=$(grep -aoE "Epoch #[0-9]+: Current validation" $VN | tail -1 | grep -oE "[0-9]+")
        if [ $mem -lt 550 ] && [ -n "$last" ]; then
            nv=$((nv + 1))
            log "validation not running: restart $nv from epoch $((last + 1)) (memory $mem GB)"
            env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c 'source run_electron_v5.sh none > /dev/null; GPUS=0 NGPUS=1 _run $common $valopts --load-epoch '$last >> $VN 2>&1 &
        fi
    fi
    sleep 300
done
