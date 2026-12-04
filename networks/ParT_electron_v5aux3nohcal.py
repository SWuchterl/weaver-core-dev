"""v5aux3 (networks/ParT_electron_v5aux3.py, full1) as an ablation: no HCAL encoder (use_hcal=False).
HH hits are not used: no per-CL HCAL vector and no HCAL token; ECAL crystal encoder, CL and ES unchanged.
Same heads, losses and data (data/electron_ParT_v5aux3nohcal_pq.yaml = copy of data/electron_ParT_v5aux3_pq.yaml)."""
import os

from weaver.utils.import_tools import import_module

M = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux3.py"), "ParT_electron_v5aux3nohcal")


def get_model(data_config, **kwargs):
    return M.get_model(data_config, **{"use_hcal": False, **kwargs})


get_loss, get_train_fn, get_evaluate_fn = M.get_loss, M.get_train_fn, M.get_evaluate_fn
