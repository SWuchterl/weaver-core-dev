#!/bin/bash
# After the nohcal training: validate the missing epochs on the 4 free GPUs in parallel (contiguous chunks,
# --load-epoch / --num-epochs bound each chunk), then append the outputs in epoch order to the val log, so that
# after_run (90 min limit for epoch 39) sees all epochs. Log: logs/chain_poda.log
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
log() { echo "$(date '+%F %T') $*" >> logs/chain_poda.log; }
N=v5aux3nohcal; T=nohcal; PFX=electron_ParT_$N.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.$T; VN=logs/${N}_${T}_val.nohup
SET="GPUS=0,1,2,3 NET=$N YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=$T NEPOCH=40 SPE=57500000 LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
until [ -f model/$PFX/net_epoch-39_state.pt ] && ! pgrep -f "[r]un-mode train.*$PFX" > /dev/null; do sleep 60; done
sleep 60
pkill -f "[r]un-mode val.*$PFX"; sleep 30
last=$(grep -aoE "Epoch #[0-9]+: Current validation" $VN | grep -oE "[0-9]+" | sort -n | tail -1)
first=$((last + 1)); n=$((40 - first))
[ $n -le 0 ] && { log "nohcal parallel val: nothing to do"; exit 0; }
log "nohcal parallel val: epochs $first-39 on 4 GPUs"
s=$first
for g in 0 1 2 3; do
    c=$(( (n + 3 - g) / 4 )); [ $c -le 0 ] && continue
    e=$((s + c))   # chunk = epochs s .. e-1
    env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c 'source run_electron_v5.sh none > /dev/null; GPUS='$g' NGPUS=1 _run $common $valopts --load-epoch '$((s - 1))' --num-epochs '$e > logs/${N}_${T}_valpar$g.nohup 2>&1 &
    log "nohcal parallel val: GPU $g epochs $s-$((e - 1))"
    s=$e
done
wait
for g in 0 1 2 3; do [ -f logs/${N}_${T}_valpar$g.nohup ] && cat logs/${N}_${T}_valpar$g.nohup >> $VN; done
log "nohcal parallel val done: $(grep -aoE 'Epoch #[0-9]+: Current validation' $VN | wc -l) validated epochs in $VN"
