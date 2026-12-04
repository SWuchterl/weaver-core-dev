"""CPU compute-cost benchmark for the electron ParT model variants.

Measures single-thread CPU inference time per electron, the same way the
model runs inside CMSSW (`for_inference=True`, batch size 1, 1 CPU thread).
This is a COMPUTE benchmark only. It uses random input tensors of the right
shape and does not load real data or trained weights, so it says nothing
about tagging performance (AUC, ROC, ...). See ELECTRON_RECHITS_FINDINGS.md
for the physics (AUC) comparison between the no-rechit, v1-rechit and
v2-rechit models.

Two kinds of "remove an input class" are used below, and the table marks
which one applies to each row:

  - "real": the branch is absent from the model itself (no embedding layer
    for it, fewer tokens by construction). Only possible for LT/SV on the
    no-rechit architecture (`ParticleTransformerTaggerMuon`), which already
    supports this (see muon_ParT_unwnone_noLT.yaml / _noSV.yaml).
  - "proxy": the branch's embedding layer still exists (same trained
    architecture as the production model), but it is fed 0 tokens. This
    gives the correct compute cost of dropping that class of objects from
    the sequence, but NOT the cost of a model that was re-architected
    (narrower embed dims) after removing the class. Electron's rechit
    tagger (`ParticleTransformerTaggerElectron[V2]`) requires all 5
    branches, so this is the only way to test N-1 without new model code.

Usage:  python3 benchmark_electron_compute.py [--iters 200] [--warmup 20]
"""
import argparse
import copy
import time

import torch

from weaver.utils.data.config import DataConfig
from weaver.utils.import_tools import import_module

ParT_v1 = import_module("networks/ParT.py", "ParT_v1_mod")
ParT_v2 = import_module("networks/ParT_electron_v2.py", "ParT_v2_mod")
ParT_v3 = import_module("networks/ParT_electron_v3.py", "ParT_v3_mod")
ParT_v2w = import_module("networks/ParT_electron_v2_windowed.py", "ParT_v2w_mod")

_DC_CACHE = {}


def load_dc(yaml_path):
    if yaml_path not in _DC_CACHE:
        _DC_CACHE[yaml_path] = DataConfig.load(
            yaml_path, load_observers=False, load_reweight_info=False
        )
    return _DC_CACHE[yaml_path]


def make_branch_tensors(dc, prefix, length):
    """Random (x, v, mask) for one input group, at the given sequence length."""
    feat_dim = len(dc.input_dicts[f"{prefix}_features"])
    vec_dim = len(dc.input_dicts[f"{prefix}_vectors"])
    x = torch.randn(1, feat_dim, length)
    v = torch.randn(1, vec_dim, length)
    mask = torch.ones(1, 1, length)
    return x, v, mask


def time_model(model, args, iters, warmup):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(*args)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(*args)
        t1 = time.perf_counter()
    return (t1 - t0) / iters * 1000.0  # ms per lepton


# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------
# Real production sequence lengths.
LEN_PF, LEN_LT, LEN_SV, LEN_LEP = 60, 6, 6, 1

NORH_YAML = "data/electron_ParT_unwnone.yaml"
V1_YAML = "data/electron_ParT_unwnone_withRH.yaml"
V2_YAML = "data/electron_ParT_unwnone_withRHv2.yaml"


def build_norh(pf_len=LEN_PF, lt_len=LEN_LT, sv_len=LEN_SV, drop_lt=False, drop_sv=False):
    dc = load_dc(NORH_YAML)
    kwargs = dict(for_inference=True, trim=False)
    if drop_lt:
        kwargs["lt_input_dim"] = None
    if drop_sv:
        kwargs["sv_input_dim"] = None
    model, _ = ParT_v1.get_model(dc, **kwargs)

    pf = make_branch_tensors(dc, "pf", pf_len)
    lep = make_branch_tensors(dc, "lepton", LEN_LEP)
    args = list(pf)
    if not drop_lt:
        args += list(make_branch_tensors(dc, "lt", lt_len))
    if not drop_sv:
        args += list(make_branch_tensors(dc, "sv", sv_len))
    args += list(lep)
    return model, tuple(args)


def build_v1_rechit(rh_len, pf_len=LEN_PF, lt_len=LEN_LT, sv_len=LEN_SV):
    dc = load_dc(V1_YAML)
    model, _ = ParT_v1.get_model(dc, for_inference=True, trim=False)
    pf = make_branch_tensors(dc, "pf", pf_len)
    lt = make_branch_tensors(dc, "lt", lt_len)
    sv = make_branch_tensors(dc, "sv", sv_len)
    rh = make_branch_tensors(dc, "rh", rh_len)
    lep = make_branch_tensors(dc, "lepton", LEN_LEP)
    # forward signature: pf, lt, sv, rh, lepton
    args = list(pf) + list(lt) + list(sv) + list(rh) + list(lep)
    return model, tuple(args)


def build_v2_rechit(rh_len, pf_len=LEN_PF, lt_len=LEN_LT, sv_len=LEN_SV, **model_overrides):
    dc = load_dc(V2_YAML)
    kwargs = dict(for_inference=True, trim=False)
    kwargs.update(model_overrides)
    model, _ = ParT_v2.get_model(dc, **kwargs)
    pf = make_branch_tensors(dc, "pf", pf_len)
    lt = make_branch_tensors(dc, "lt", lt_len)
    sv = make_branch_tensors(dc, "sv", sv_len)
    rh = make_branch_tensors(dc, "rh", rh_len)
    lep = make_branch_tensors(dc, "lepton", LEN_LEP)
    args = list(pf) + list(lt) + list(sv) + list(rh) + list(lep)
    return model, tuple(args)


def make_rh_tensors_clustered(dc, length):
    """Random (x, v, mask) for the rechit group, with crystal indices (v
    channels 8, 9) drawn clustered around the seed crystal (Laplace, mean
    absolute deviation ~2.5 crystals) instead of uniform-random, so a
    crystal-window pair count is physically realistic. This only matters for
    `PairEmbedV2Windowed`, which actually counts surviving pairs; the other
    variants only care about tensor shape, not these values.

    This spread is a synthetic approximation (no real ntuple read here), not
    a fit to data -- see `ELECTRON_RECHITS_FINDINGS.md` section 10 for the
    real rechit dR-to-lepton percentiles it is loosely modelled on.
    """
    x, v, mask = make_branch_tensors(dc, "rh", length)
    v[:, 8, :] = torch.distributions.Laplace(0.0, 2.5).sample((v.size(0), length)).round()
    v[:, 9, :] = torch.distributions.Laplace(0.0, 2.5).sample((v.size(0), length)).round()
    v[:, 10, :] = 1.0  # all barrel, for a clean single-region test
    return x, v, mask


def build_v2_windowed(rh_len, pf_len=LEN_PF, lt_len=LEN_LT, sv_len=LEN_SV, **model_overrides):
    dc = load_dc(V2_YAML)
    kwargs = dict(for_inference=True, trim=False)
    kwargs.update(model_overrides)
    model, _ = ParT_v2w.get_model(dc, **kwargs)
    pf = make_branch_tensors(dc, "pf", pf_len)
    lt = make_branch_tensors(dc, "lt", lt_len)
    sv = make_branch_tensors(dc, "sv", sv_len)
    rh = make_rh_tensors_clustered(dc, rh_len)
    lep = make_branch_tensors(dc, "lepton", LEN_LEP)
    args = list(pf) + list(lt) + list(sv) + list(rh) + list(lep)
    return model, tuple(args)


def build_v3_rechit(rh_len, pf_len=LEN_PF, lt_len=LEN_LT, sv_len=LEN_SV, **model_overrides):
    dc = load_dc(V2_YAML)  # v3 reuses the v2 data config (same rh_vectors layout)
    kwargs = dict(for_inference=True, trim=False)
    kwargs.update(model_overrides)
    model, _ = ParT_v3.get_model(dc, **kwargs)
    pf = make_branch_tensors(dc, "pf", pf_len)
    lt = make_branch_tensors(dc, "lt", lt_len)
    sv = make_branch_tensors(dc, "sv", sv_len)
    rh = make_branch_tensors(dc, "rh", rh_len)
    lep = make_branch_tensors(dc, "lepton", LEN_LEP)
    args = list(pf) + list(lt) + list(sv) + list(rh) + list(lep)
    return model, tuple(args)


def variants():
    v = []

    # --- no-rechit architecture (production model + real N-1 ablations) ---
    v.append(("no rechits (production)", "real", lambda: build_norh()))
    v.append(("no rechits, no LT", "real", lambda: build_norh(drop_lt=True)))
    v.append(("no rechits, no SV", "real", lambda: build_norh(drop_sv=True)))
    v.append(("no rechits, no LT+SV (PF+lepton only)", "real",
               lambda: build_norh(drop_lt=True, drop_sv=True)))
    v.append(("no rechits, no PF (proxy)", "proxy", lambda: build_norh(pf_len=0)))

    # --- v1 rechit architecture: length sweep + N-1 proxies ---
    v.append(("rechits v1, RH=200 (production)", "real", lambda: build_v1_rechit(200)))
    v.append(("rechits v1, RH=100", "real", lambda: build_v1_rechit(100)))
    v.append(("rechits v1, RH=50", "real", lambda: build_v1_rechit(50)))
    v.append(("rechits v1, RH=0 (proxy, no rechits)", "proxy", lambda: build_v1_rechit(0)))
    v.append(("rechits v1 RH=200, no PF (proxy)", "proxy",
               lambda: build_v1_rechit(200, pf_len=0)))
    v.append(("rechits v1 RH=200, no LT+SV (proxy)", "proxy",
               lambda: build_v1_rechit(200, lt_len=0, sv_len=0)))

    # --- v2 rechit architecture: length sweep, pairwise-feature ablations, N-1 proxies ---
    v.append(("rechits v2, RH=100 (production: ecal-pair+type-bias+diag-gate)",
               "real", lambda: build_v2_rechit(100)))
    v.append(("rechits v2, RH=200", "real", lambda: build_v2_rechit(200)))
    v.append(("rechits v2, RH=50", "real", lambda: build_v2_rechit(50)))
    v.append(("rechits v2, RH=0 (proxy, no rechits)", "proxy", lambda: build_v2_rechit(0)))
    v.append(("rechits v2 RH=100, no ecal pairwise feats", "real (ablation switch)",
               lambda: build_v2_rechit(100, use_ecal_pairwise=False)))
    v.append(("rechits v2 RH=100, no type bias", "real (ablation switch)",
               lambda: build_v2_rechit(100, use_type_bias=False)))
    v.append(("rechits v2 RH=100, no diag gate", "real (ablation switch)",
               lambda: build_v2_rechit(100, use_diag_gate=False)))
    v.append(("rechits v2 RH=100, none of the 3 (v1-like 4 pair feats)",
               "real (ablation switch)",
               lambda: build_v2_rechit(100, use_ecal_pairwise=False,
                                        use_type_bias=False, use_diag_gate=False)))
    v.append(("rechits v2 RH=100, no PF (proxy)", "proxy",
               lambda: build_v2_rechit(100, pf_len=0)))
    v.append(("rechits v2 RH=100, no LT+SV (proxy)", "proxy",
               lambda: build_v2_rechit(100, lt_len=0, sv_len=0)))

    # --- v3: separate local rechit encoder (Option 6, transformer variant) ---
    v.append(("rechits v3, RH=100 -> 16 clusters (production-like)",
               "real", lambda: build_v3_rechit(100)))
    v.append(("rechits v3, RH=200 -> 16 clusters", "real", lambda: build_v3_rechit(200)))
    v.append(("rechits v3, RH=100 -> 8 clusters", "real",
               lambda: build_v3_rechit(100, rh_num_clusters=8)))
    v.append(("rechits v3, RH=200 -> 8 clusters", "real",
               lambda: build_v3_rechit(200, rh_num_clusters=8)))
    v.append(("rechits v3, RH=100 -> 16 clusters, no geometry bias", "real",
               lambda: build_v3_rechit(100, rh_use_geom_bias=False)))

    # --- Option 7: windowed rechit-rechit pairs, single-stage v2 architecture ---
    v.append(("rechits v2-windowed, RH=100, window=2 (production-like)",
               "real", lambda: build_v2_windowed(100, rh_window=2)))
    v.append(("rechits v2-windowed, RH=200, window=2", "real",
               lambda: build_v2_windowed(200, rh_window=2)))
    v.append(("rechits v2-windowed, RH=100, window=5", "real",
               lambda: build_v2_windowed(100, rh_window=5)))
    v.append(("rechits v2-windowed, RH=100, window=None (= plain v2, sanity check)",
               "real", lambda: build_v2_windowed(100, rh_window=None)))

    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)

    rows = []
    for name, kind, builder in variants():
        model, fwd_args = builder()
        n_params = sum(p.numel() for p in model.parameters())
        ms = time_model(model, fwd_args, args.iters, args.warmup)
        rows.append((name, kind, n_params, ms))
        print(f"{ms:8.2f} ms/electron  {name}  [{kind}, {n_params/1e6:.2f} M params]")

    print("\n| variant | class-removal kind | params (M) | ms / electron |")
    print("|---|---|---:|---:|")
    for name, kind, n_params, ms in rows:
        print(f"| {name} | {kind} | {n_params/1e6:.2f} | {ms:.2f} |")


if __name__ == "__main__":
    main()
