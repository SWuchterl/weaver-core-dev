"""v5aux3 (networks/ParT_electron_v5aux3.py, full1) as an ablation: no ECAL crystal encoder (use_ecal_encoder=False).
RH and RHO are not used and the halo token is removed; CL rows enter as direct tokens (cl_in), HCAL and ES unchanged.
Same heads, losses and data (data/electron_ParT_v5aux3norh_pq.yaml = copy of data/electron_ParT_v5aux3_pq.yaml)."""
import os

from weaver.utils.import_tools import import_module

M = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux3.py"), "ParT_electron_v5aux3norh")


def get_model(data_config, **kwargs):
    return M.get_model(data_config, **{"use_ecal_encoder": False, **kwargs})


get_loss, get_train_fn, get_evaluate_fn = M.get_loss, M.get_train_fn, M.get_evaluate_fn
