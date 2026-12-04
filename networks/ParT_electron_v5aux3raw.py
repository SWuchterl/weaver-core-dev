"""Export only: v5aux3 (full1) with a second ONNX output "raw", the 16 values of the last linear layer.
"raw" = [6 class logits, 1 flip logit, 9 pT quantiles in units of REG_SCALE, not sorted]. "output" is unchanged.
Same weights and data as networks/ParT_electron_v5aux3.py (data/electron_ParT_v5aux3_pq.yaml)."""
import os

from weaver.utils.import_tools import import_module

M = import_module(os.path.join(os.path.dirname(__file__), "ParT_electron_v5aux3.py"), "ParT_electron_v5aux3raw")


def get_model(data_config, **kwargs):
    model, model_info = M.get_model(data_config, **{"raw_output": True, **kwargs})
    model_info["output_names"] = ["output", "raw"]
    model_info["dynamic_axes"]["raw"] = {0: "N"}
    return model, model_info


get_loss, get_train_fn, get_evaluate_fn = M.get_loss, M.get_train_fn, M.get_evaluate_fn
