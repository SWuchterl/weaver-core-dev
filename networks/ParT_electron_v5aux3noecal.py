"""v5aux3 (networks/ParT_electron_v5aux3.py, full1) as an ablation: no ECAL objects (use_ecal_encoder=False, use_cl=False).
RH, RHO and CL are not used (no CL and no halo tokens); HCAL keeps only its own query token (no per-CL HCAL vector); ES unchanged.
Same heads, losses and data (data/electron_ParT_v5aux3noecal_pq.yaml = copy of data/electron_ParT_v5aux3_pq.yaml)."""
import os

from weaver.utils.import_tools import import_module

M = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux3.py"), "ParT_electron_v5aux3noecal")


def get_model(data_config, **kwargs):
    return M.get_model(data_config, **{"use_ecal_encoder": False, "use_cl": False, **kwargs})


get_loss, get_train_fn, get_evaluate_fn = M.get_loss, M.get_train_fn, M.get_evaluate_fn
