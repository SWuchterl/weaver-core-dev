# Lepton ID with ParT (electron and muon)

Training code for a Particle Transformer (ParT) lepton ID on the CMS `ParTSamples2024` production (2024 MC, Parquet).
One model per lepton flavour. The model sees the lepton and the particles, tracks, vertices (and for electrons the
calorimeter hits) around it, and gives class scores (prompt, tau, b, c, (conversion), fake) plus a pT correction.

## 1. Setup

1. **Code.** Clone this repository (branch `dev-lepton`) and the weaver fork
   [`SWuchterl/weaver-core`](https://github.com/SWuchterl/weaver-core), branch `dev/part_lepton`.
   The fork adds remote (XRootD) file globbing, frozen `.txt` file lists and a Parquet byte cache; the launcher needs it.
2. **Environment.** A conda env with python 3.10, torch 2.8 (CUDA), awkward 2, uproot 5, pyarrow, onnx, and the XRootD
   python bindings. Install the fork in it as editable: `pip install -e <weaver-core clone>`.
   The reference env is `/shared/sewuchte/miniconda3/envs/weaver_new_shared`.
3. **Link.** In this repository, `weaver` must point to the fork clone (the launcher runs `weaver/weaver/train.py`):
   `ln -sfn <weaver-core clone> weaver`.
4. **Outputs.** `logs/`, `model/`, `predict/` are created by the launcher; on the reference machine they are links to EOS
   (`/eos/user/s/sewuchte/weaverTrain/LeptonID_V2/`). Checkpoints are about 60 MB per epoch with the optimizer state.
5. **Data access.** The input is read directly from IIHE with XRootD; a valid grid proxy is necessary
   (`voms-proxy-init -voms cms`). Test: `xrdfs root://maite.iihe.ac.be:1094 ls /pnfs/iihe/cms/store/group/CustomNanoAODv15/ParTSamples2024/muon`.

## 2. Input data

- Path: `root://maite.iihe.ac.be:1094//pnfs/iihe/cms/store/group/CustomNanoAODv15/ParTSamples2024/<electron|muon>/<sample>/<campaign>/<folder>/*.parquet`
- One row = one reconstructed lepton. Files have up to 50 k rows.
- Folders: `<class>_ptLt35` and `<class>_ptGe35` (split at reco pT 35 GeV); classes `prompt tau b c fake`, for electrons
  also `conversion`. The `ambiguous_*` folders are not used. `summary/*.json` give the row counts per batch.
- Samples: tt and tt+X, single top, W, DY (to ee / mumu / tautau, MLL 10-50 and > 50), QCD (EM- or Mu-enriched).
- Truth: `Lepton_genCategory` 1-2 prompt, 3 from tau, 4-5 b hadron, 6 c hadron, 7-8 conversion / light hadron
  (electron: class `conversion`, muon: in `fake`), 9-10 fake.
- Split by event number: training and validation use `event % 10 < 9` (training: first 80 % of each file, validation:
  last 20 %); the test uses `event % 10 >= 9`. Selection: 5 < pT < 1000 GeV, |eta| < 2.5 (electron) or 2.4 (muon).

## 3. Model

| | Electron (`networks/ParT_electron_v5aux3.py`) | Muon (`networks/ParT_muon_v5aux3.py`) |
|---|---|---|
| Data config | `data/electron_ParT_v5aux3_pq.yaml` | `data/muon_ParT_v5aux3_pq.yaml` |
| Token groups (max length) | lepton (1), charged PF cands CPF (48), neutral PF NPF (24), lost tracks LT (8), secondary vertices SV (4), ECAL clusters CL (12), ECAL hits of the clusters RH (64) and other ECAL hits RHO (48), HCAL hits HH (48), preshower strips ES (128) and clusters ESC (48) | lepton (1), CPF (48), NPF (24), LT (8), SV (4) |
| Lepton features | 93 | 81 |
| Classes | prompt, tau, b, c, conversion, fake | prompt, tau, b, c, fake |
| Extra outputs | charge flip; 3 pT regressions | 3 pT regressions |
| Parameters | 5.33 M | 5.01 M |
| Reference run | `full1` (SPE 57.5 M x 40 epochs) | `trial1` (SPE 47.5 M x 40); `dzfix1`, `dzfix14p` (Dec 2026) |

- Each group has `features` (scaled inputs), `vectors` (4-vectors and positions for the pairwise features) and a `mask`.
  For electrons, small encoders first process the ECAL, HCAL and preshower hits; then all tokens go into one ParT.
- pT regression: quantiles q16 / q50 / q84 of log(gen pT / reco pT) for the dressed, bare and pre-FSR gen lepton
  (prompt leptons only). Loss = cross entropy + (electron) charge-flip BCE + 0.1 x pinball loss.
- Input scaling (`preprocess` in the yaml) was computed with `scripts/v5_preprocessing.py`; regression weights with
  `scripts/v5aux_reg_weights.py`. Run them again only if the inputs change.
- Rules: no class weights (the pT / eta dependence of the classes is wanted); no high-level inputs such as isolation or
  existing ID scores (these are only observers for comparisons).

## 4. Launcher: `run_electron_v5.sh`

All runs use this script (the name is historical; `LEPTON=muon` selects the muon files). It is sourced with settings
as environment variables and one mode: `smoke | train | val | autorecover | test | export`.

| Setting | Current value | Meaning |
|---|---|---|
| `LEPTON` | `electron` / `muon` | selects network, data config and input folder |
| `NET` | `v5aux3` | network `networks/ParT_<LEPTON>_<NET>.py`, config `data/<LEPTON>_ParT_<NET><YAMLSUFFIX>.yaml` |
| `YAMLSUFFIX` | `_pq` (train/val), `_pqtest` (test) | `_pqtest` stores more observer branches |
| `DATASET` | `parts2024pq` | the Parquet production above |
| `GPUS` | `0,1,2,3` | DDP over these GPUs (torchrun); `val` and `test` use only the first one |
| `BS` | 2048 | batch size per GPU |
| `LRSET` | `7.00e-04` | start LR (AdamW, warm-up + cosine to 0); scale with sqrt(BS) if BS changes |
| `WARMUP` | 0.05 | warm-up = 5 % of all steps |
| `NEPOCH`, `SPE` | 40, 47.5-57.5 M | epochs and training samples per epoch (all GPUs). One "epoch" is a step count, not one pass over the data: one pass over the muon training data is about 2.1 B rows (1.7 B with `dzfix`) |
| `SPEVAL` | 3 M | validation samples per epoch |
| `SPLIT` | 2000 | each load reads 1/SPLIT of the files of each group (smaller = more loads, smaller memory) |
| `NWORKERS` | 10 | data-loader workers per GPU; each group must have at least NWORKERS x NGPUS files |
| `PREFETCH` | 1 | loads prepared in advance per worker |
| `GROUPSET` | empty or `dzfix` | file groups of the training mix (see below) |
| `RUNTAG` | free | last part of the run name |
| `TESTEPOCH`, `TESTLISTS` | e.g. 39, frozen lists | test a given checkpoint on the frozen test files |

Run name: `<LEPTON>_ParT_<NET>.ddp<NGPUS>-bs<BS>-lr<LR>.nepoch<NEPOCH>.<DATASET>.<RUNTAG>`, used in `model/`, `logs/`, `predict/`.

**File groups.** One weaver group per class and pT folder (muon 10, electron 12). Each load takes the same fraction of
the files of every group, so the class mix follows the file counts (no class weights).
`GROUPSET=dzfix` (muon tests, Dec 2026) uses only part of the low-pT DY signal files in the training (DY MLL 10-50 prompt
3 %, Z-peak prompt pT < 35 GeV 30 %, DY->tautau tau 10 %), because DY has many low-pT prompt muons with a wrong primary
vertex (large |dz|) that are rare in tt. The validation always uses the default groups.

## 5. Run a training (4 GPUs)

```bash
cd <this repository>; conda activate <env>
SET="LEPTON=muon GPUS=0,1,2,3 NET=v5aux3 YAMLSUFFIX=_pq DATASET=parts2024pq RUNTAG=myrun NEPOCH=40 SPE=47500000 LRSET=7.00e-04 WARMUP=0.05 SPLIT=2000 BS=2048"
env $SET NWORKERS=10 bash -c "source run_electron_v5.sh smoke"   # 300 steps (~10 min): checks files, workers, memory
env $SET NWORKERS=10 bash -c "source run_electron_v5.sh train" > logs/myrun_train.nohup 2>&1 &
# 2nd process, start some minutes later: validates each new checkpoint on GPU 0
env $SET NWORKERS=2 WEAVER_PARQUET_CACHE=2 SPEVAL=3000000 bash -c "source run_electron_v5.sh val" > logs/myrun_val.nohup 2>&1 &
```
For the electron, use `LEPTON=electron` (reference run `full1`: SPE 57.5 M). Speed on 4 H100: about 54 k leptons/s at
BS 2048 (about 15 min per 47.5 M epoch); RAM about 350 GB. After a crash, `autorecover` continues from the last checkpoint.

**Long runs.** Use a chain from `scripts/scratch_copies/chain_*.sh` (e.g. `chain_poda_muon_dzfix.sh`): it starts the
training, the validation, `scripts/watchdog_run.sh` (restarts, max 3) and `scripts/after_run.sh` (after the last epoch:
test of the best and last epochs on the frozen test lists, output check, ONNX export, plots). Start a chain only from a
copy on local disk (`/scratch`): a bash script that runs from AFS stops when its file is replaced.
Keep the AFS / Kerberos token valid for the full run.

## 6. Test, outputs, export

```bash
env $SET YAMLSUFFIX=_pqtest NWORKERS=6 SPLIT=20 TESTEPOCH=39 \
    TESTLISTS=data/filelists/test_parts2024pq_muon_batchX0_20261030 bash -c "source run_electron_v5.sh test"
```
- Frozen test lists: `data/filelists/test_parts2024pq_<lepton>_batchX0_*` (groups dy1-3, tt1-3; all models use the same events).
- Output: `predict/<run>/epoch<N>/pred_<group>.root`, one row per lepton: `score_<class>`, regression quantiles
  `reg_<target>_q16/q50/q84`, (electron) `score_chargeflip`, and the observers (pT, eta, gen info, existing IDs such as
  `Lepton_ID_promptMVA` and PNet scores for comparisons). Prompt score for a working point: `score_prompt + score_tau`
  if taus count as signal.
- `scripts/check_pred_branches.py predict/<run>/epoch<N>` checks that all files are complete and finite.
- ONNX: `bash -c "source run_electron_v5.sh export"` with the same settings exports `net_best_epoch_state.pt`
  (`after_run.sh` exports a chosen epoch); `scripts/onnx_closure.py` compares ONNX and torch.
- Plots: `plots_electron/v5aux3_full1/make_all.py` (ROCs per pT / eta / sample, also used for muons with `LEPTON=muon`).

## 7. Practical notes

- Check the disk quota of the output area before long runs; a full quota can give exit code 0 with missing files.
- A group with fewer than NWORKERS x NGPUS files stops the start with an `AssertionError`.
- `torch.compile` reaches its recompilation limit for one part of the model (changing shapes); this is known and harmless.
- Older versions (`run_electron_v2..v4.sh`, `networks/ParT_electron_v2..v6`, ablations `v5aux3no*`) are kept for reference.
