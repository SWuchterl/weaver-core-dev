# Lepton ID with ParT (electron and muon)

Training code for a Particle Transformer (ParT) lepton ID on the CMS ParTSamples2024 production.
It uses the weaver fork `SWuchterl/weaver-core`, branch `dev/part_lepton` (the link `weaver/` points to it).

## Environment
- conda env `weaver_new_shared` (torch 2.8, CUDA 12.8); the weaver fork is installed in it.
- Input: Parquet files at IIHE through XRootD,
  `root://maite.iihe.ac.be:1094//pnfs/iihe/cms/store/group/CustomNanoAODv15/ParTSamples2024/<lepton>/<sample>/<campaign>/<class>_<ptLt35|ptGe35>/`.
- `logs/`, `model/`, `predict/` are links to EOS (not in git).

## Main files
| File | Content |
|---|---|
| `run_electron_v5.sh` | Launcher for all current runs (electron and muon): `smoke`, `train`, `val`, `autorecover`, `test`, `export`. Settings by environment variables; see the header of the file. |
| `networks/ParT_<lepton>_v5aux3.py` | Current models (electron: ECAL/HCAL/ES encoders; muon: 5 classes, 3 pT targets). Other `ParT_electron_*.py`: ablations and older versions. |
| `data/<lepton>_ParT_v5aux3_pq.yaml` | Data config for training; `_pqtest.yaml` adds the observer branches for the test. |
| `data/filelists/test_parts2024pq_*` | Frozen test file lists (6 groups: dy1-3, tt1-3), so that all models use the same test events. |
| `scripts/watchdog_run.sh` | Restarts a stopped training (`autorecover`, max 3) and the validation. |
| `scripts/after_run.sh` | After a training: choose epochs from the validation, test on the frozen lists, check the outputs, ONNX export + closure, plots. |
| `scripts/scratch_copies/chain_*.sh` | Chains that start a training with validation, watchdog and after_run. Run them only from a copy on local disk (`/scratch`), because a running bash script stops when its file is replaced on AFS. |
| `scripts/v5_preprocessing.py`, `scripts/v5aux_reg_weights.py` | Input scaling and regression weights for the data configs. |
| `plots_electron/v5aux3_full1/`, `plots_muon/v5aux3_parts2024/` | Plot and comparison scripts (outputs not in git). |

## Typical use (4 GPUs)
```bash
SET="LEPTON=muon GPUS=0,1,2,3 NET=v5aux3 YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=myrun NEPOCH=40 SPE=47500000 LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
env $SET NWORKERS=10 bash -c "source run_electron_v5.sh smoke"   # 300 steps: checks files, workers and memory
env $SET NWORKERS=10 bash -c "source run_electron_v5.sh train"
env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 bash -c "source run_electron_v5.sh val"   # 2nd process, validates each checkpoint
env $SET TESTEPOCH=39 TESTLISTS=data/filelists/test_parts2024pq_muon_batchX0_20261030 YAMLSUFFIX=_pqtest bash -c "source run_electron_v5.sh test"
```
Output prefix: `<lepton>_ParT_<NET>.ddp<NGPUS>-bs<BS>-lr<LR>.nepoch<NEPOCH>.<DATASET>.<RUNTAG>`.

## Data loading (DATASET=parts2024pq)
- One weaver group per class and pT folder (muon: 10 groups, electron: 12). Each load takes 1/SPLIT of the files of each
  group, so the share of a group follows its file count.
- `GROUPSET=dzfix` (training only): fewer low-pT DY signal files (DY MLL 10-50 prompt 3 %, Z peak prompt pT < 35 GeV 30 %,
  DY->tautau tau 10 %, selected by shard number); 13 groups. The validation keeps the default groups.
- Each group needs at least NWORKERS x NGPUS files (else a worker gets no file: AssertionError).
- Split: training and validation use `event % 10 < 9` (training: first 80 % of each file, validation: last 20 %);
  test uses `event % 10 >= 9`.
- No class weights; the pT and eta dependence of the classes is kept.
