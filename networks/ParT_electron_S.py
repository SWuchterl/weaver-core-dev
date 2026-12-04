import os
import time
from contextlib import nullcontext

import torch
import tqdm

from weaver.utils.import_tools import import_module
from weaver.utils.logger import _logger
from weaver.utils.nn.tools import evaluate_classification, get_autocast_config

S = import_module(os.path.join(os.path.dirname(__file__), "ParticleTransformerElectronS.py"), "ParTElectronS")


def get_model(data_config, **kwargs):
    groups = [g for g, _ in S.GROUPS]
    names = [f"{g}_{k}" for g in groups for k in ("features", "vectors", "mask")]
    assert list(data_config.input_names) == names, f"input groups must be {names}"
    for g in groups:
        expected = S.V2.V_DIM_RH if g in S.ECAL_VEC else S.V2.V_DIM_OTHER
        assert len(data_config.input_dicts[f"{g}_vectors"]) >= expected, g
    cfg = dict(
        num_classes=len(data_config.label_value),
        input_dims={g: len(data_config.input_dicts[f"{g}_features"]) for g in groups},
        # main stage = v2-small, as v5 and v2base
        embed_dims=[192, 256, 192],
        pair_embed_dims=[64, 64, 64],
        num_heads=8,
        num_layers=8,
        num_cls_layers=2,
        cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
        activation="gelu",
        remove_self_pair=False,
        version=3,
        trim=True,
        for_inference=False,
    )
    cfg.update(**kwargs)
    _logger.info("Model config: %s" % str(cfg))
    model = S.ParticleTransformerTaggerElectronS(**cfg)
    model_info = {
        "input_names": list(data_config.input_names),
        "input_shapes": {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        "output_names": ["softmax"],
        "dynamic_axes": {
            # the lepton is always 1 token: a dynamic axis there makes weaver trace it with 2
            **{k: ({0: "N"} if k.startswith("lepton_") else {0: "N", 2: "n_" + k.split("_")[0]}) for k in data_config.input_names},
            **{"softmax": {0: "N"}},
        },
    }
    return model, model_info


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()


# A full batch of 1024 S electrons does not fit in 93 GB (dense L x L pair tensor, L up to ~430 before trimming
# starts): gradient accumulation over micro-batches keeps 1024 electrons per GPU per optimizer step, as in the
# other runs. Measured peak (fp16, no trimming): 20 GiB per 256 electrons.
MICRO = 512


def train_accum(model, loss_func, opt, scheduler, train_loader, dev, epoch, steps_per_epoch=None, grad_scaler=None,
                tb_helper=None, extra_args=None):
    model.train()
    data_config = train_loader.dataset.config
    clip_grad_norm = getattr(opt, "_clip_grad_norm", float("inf"))
    enable_autocast, autocast_dtype = get_autocast_config(extra_args["args"])
    no_sync = getattr(model, "no_sync", None)
    total_loss, total_correct, count, num_batches, grad_norm_max = 0.0, 0, 0, 0, 0.0
    start = time.time()
    with tqdm.tqdm(train_loader) as tq:
        for X, y, _ in tq:
            inputs = [X[k].to(dev) for k in data_config.input_names]
            label = y[data_config.label_names[0]].long().to(dev)
            n = label.size(0)
            opt.zero_grad()
            loss_sum, correct = 0.0, 0
            chunks = list(range(0, n, MICRO))
            for c, lo in enumerate(chunks):
                last = c == len(chunks) - 1
                with (nullcontext() if last or no_sync is None else no_sync()):
                    with torch.autocast("cuda", enabled=enable_autocast, dtype=autocast_dtype):
                        logits = model(*[a[lo:lo + MICRO] for a in inputs])
                        lab = label[lo:lo + MICRO]
                        loss = loss_func(logits, lab) * (lab.size(0) / n)
                    (loss if grad_scaler is None else grad_scaler.scale(loss)).backward()
                loss_sum += loss.item()
                correct += (logits.argmax(1) == lab).sum().item()
            if grad_scaler is None:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm).item()
                opt.step()
            else:
                grad_scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm).item()
                grad_scaler.step(opt)
                grad_scaler.update()
            if scheduler and getattr(scheduler, "_update_per_step", False):
                scheduler.step()
            num_batches += 1
            count += n
            total_loss += loss_sum
            total_correct += correct
            grad_norm_max = max(grad_norm_max, grad_norm)
            tq.set_postfix({"lr": "%.2e" % (scheduler.get_last_lr()[0] if scheduler else opt.defaults["lr"]),
                            "Loss": "%.5f" % loss_sum, "AvgLoss": "%.5f" % (total_loss / num_batches),
                            "Acc": "%.5f" % (correct / n), "AvgAcc": "%.5f" % (total_correct / count)})
            if tb_helper:
                tb_helper.global_step += 1
                tb_helper.write_scalars([("Loss/train", loss_sum, tb_helper.global_step),
                                         ("Acc/train", correct / n, tb_helper.global_step)])
            if steps_per_epoch is not None and num_batches >= steps_per_epoch:
                break
    _logger.info("Processed %d entries in total (avg. speed %.1f entries/s)" % (count, count / (time.time() - start)))
    _logger.info("Train AvgLoss: %.5f, AvgAcc: %.5f" % (total_loss / num_batches, total_correct / count))
    _logger.info("Max Grad Norm: %.5f" % grad_norm_max)
    if dev.type == "cuda":
        _logger.info("Max CUDA memory: %.1f MB" % (torch.cuda.max_memory_allocated(dev) / 1024.0**2))
    if tb_helper:
        tb_helper.write_scalars([("Loss/train (epoch)", total_loss / num_batches, epoch),
                                 ("Acc/train (epoch)", total_correct / count, epoch)])
        tb_helper.batch_train_count += num_batches
    if scheduler and not getattr(scheduler, "_update_per_step", False):
        scheduler.step()


def get_train_fn(data_config, **kwargs):
    return train_accum


def get_evaluate_fn(data_config, **kwargs):
    return evaluate_classification
