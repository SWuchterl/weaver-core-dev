#!/bin/bash
# For pod b (no training there): ONNX export + closure of full1 epoch 39, then the comparison plots vs full1 epoch 39
# (architectures, data_inputs, seeds, aux_heads, loss_ladder without binary), upload to www.
# Run from a /scratch copy. Log on local disk (EOS FUSE refuses appends), copied to logs/ at the end.
cd /afs/cern.ch/work/s/sewuchte/private/LeptonID/TrainingCode/weaver-core-dev
export PATH=/shared/sewuchte/miniconda3/envs/weaver_new_shared/bin:$PATH
LOG=/scratch/sewuchte/podb_plots_export.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }
log "started"
P=electron_ParT_v5aux3.ddp4-bs2048-lr7p00e-04.nepoch40.parts2024pq.full1; TL=data/filelists/test_parts2024pq_electron_batchX0_20261026
mkdir -p model/$P/epoch39
CUDA_VISIBLE_DEVICES= python3 weaver/weaver/train.py --network-config networks/ParT_electron_v5aux3.py --data-config data/electron_ParT_v5aux3_pq.yaml \
    --model-prefix model/$P/net_epoch-39_state.pt --export-onnx model/$P/epoch39/model.onnx > /scratch/sewuchte/full1_export.out 2>&1
log "ONNX export full1 epoch 39: rc $?"
CUDA_VISIBLE_DEVICES= python3 scripts/onnx_closure.py networks/ParT_electron_v5aux3.py data/electron_ParT_v5aux3_pq.yaml model/$P/net_epoch-39_state.pt \
    model/$P/epoch39/model.onnx $TL/dy2.txt > /scratch/sewuchte/full1_onnx_closure.out 2>&1
log "$(grep -E '^ONNX' /scratch/sewuchte/full1_onnx_closure.out | tr '\n' ' ')"

W=/eos/user/s/sewuchte/www/LeptonID/ParT2024_electron/v5aux3_full1/final_epoch39/comparison; C=/scratch/sewuchte/plotcache/full1; mkdir -p $C
mkdir -p plots_electron/v5aux3_full1/final_epoch39/comparison
for s in architectures data_inputs seeds aux_heads loss_ladder; do
    O=plots_electron/v5aux3_full1/final_epoch39/comparison/$s
    env LEPTON=electron PRED=predict/$P/epoch39 OUTDIR=$PWD/$O CMPSET=$s PLOTCACHE=$C \
        MODELDESC="ParT v5aux3 full1 (4 GPUs x BS 2048, LR 7e-4, 40 x 57.5 M), checkpoint: last epoch 39" TESTDESC="frozen test lists $TL" \
        python3 plots_electron/v5aux3_full1/compare_models.py > /scratch/sewuchte/cmp_$s.out 2>&1
    log "comparison $s: rc $? errors $(grep -c Traceback /scratch/sewuchte/cmp_$s.out)"
    WWW=$W bash plots_electron/v5aux3_full1/deploy_www.sh $O $s >> $LOG 2>&1
done
log "ALL DONE"
cp $LOG /scratch/sewuchte/full1_export.out /scratch/sewuchte/full1_onnx_closure.out /scratch/sewuchte/cmp_*.out logs/ 2>/dev/null
