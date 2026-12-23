"""example_GloParT3_forScouting.py plus per-candidate auxiliary tasks (main-collision pT fraction, origin, common decay vertex).

The truth comes as extra input groups (one per candidate group) after the normal inputs. It is used only in the losses.
Without these groups the model gives the same output as the base model, so test/export can use a data config without truth.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.logger import _logger
from utils.import_tools import import_module

base = import_module(os.path.join(os.path.dirname(__file__), 'example_GloParT3_forScouting.py'), 'base')
get_train_fn, get_evaluate_fn, get_save_fn = base.get_train_fn, base.get_evaluate_fn, base.get_save_fn

AUX_TASKS = ('hsfrac', 'origin', 'vertex')
NUM_ORIGIN = 6  # not matched, primary, b, b->c, c, tau (CandTruth.h)


def _masked_mean(loss, weight):
    # loss, weight: (N, ...) -> weighted mean per jet, 0 if the jet has no entry
    loss, weight = loss.flatten(1), weight.flatten(1).float()
    return (loss * weight).sum(1) / weight.sum(1).clamp(min=1e-6)


class AuxTagger(base.ParticleTransformerTagger_ncoll):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dim = kwargs['embed_dims'][-1]

        def head(n_out):
            return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, n_out))
        self.aux_hsfrac = head(1)
        self.aux_origin = head(NUM_ORIGIN)
        self.aux_vertex = head(32)
        self.aux_vertex_bias = nn.Parameter(torch.zeros(1))
        # the rare classes get more weight
        self.register_buffer('aux_origin_weight', torch.tensor([1., 1., 5., 5., 5., 5.]), persistent=False)

    def _aux_losses(self, x, charged, pt, mask, truth):
        # x: (N, P, D); charged, mask: (N, P); truth: (N, 3, P) = hsfrac, origin, vertex. Returns (N, 3)
        hsfrac, origin, vertex = truth.unbind(1)
        # soft neutral candidates have a weak truth label
        weight = mask * torch.where(charged, torch.ones_like(pt), (pt / 10).clamp(max=1))
        loss_hsfrac = _masked_mean(F.binary_cross_entropy_with_logits(
            self.aux_hsfrac(x).squeeze(-1).float(), hsfrac.clamp(0, 1), reduction='none'), weight)

        trk = mask & charged
        origin = origin.long()
        loss_origin = _masked_mean(F.cross_entropy(
            self.aux_origin(x).float().transpose(1, 2), origin, reduction='none'), trk * self.aux_origin_weight[origin])

        # pairs of matched tracks with at least one track from a displaced vertex
        q = self.aux_vertex(x).float()
        logits = torch.bmm(q, q.transpose(1, 2)) / q.shape[-1] ** 0.5 + self.aux_vertex_bias
        ok = trk & (vertex >= 0)
        pairs = ok.unsqueeze(1) & ok.unsqueeze(2) & ((vertex.unsqueeze(1) > 0) | (vertex.unsqueeze(2) > 0))
        pairs = pairs.triu(1)
        same = (vertex.unsqueeze(1) == vertex.unsqueeze(2)).float()
        loss_vertex = _masked_mean(F.binary_cross_entropy_with_logits(logits, same, reduction='none'), pairs)
        return torch.stack([loss_hsfrac, loss_origin, loss_vertex], dim=1)

    def forward(self, *args):
        n = self.num_colls
        if len(args) == 3 * n:
            return super().forward(*args)
        assert len(args) == 4 * n

        with torch.no_grad():
            x, v, mask, charged = [], [], [], []
            for i in range(n):
                # the trimmer shuffles the candidates in the training: the truth goes with the four-vectors
                vt = torch.cat([args[i * 3 + 1], args[3 * n + i]], dim=1)
                x_, vt_, mask_, _ = self.trimmers[i](args[i * 3], vt, args[i * 3 + 2])
                x.append(x_)
                v.append(vt_)
                mask.append(mask_)
                charged.append(torch.full_like(mask_, i == 0, dtype=torch.bool))
            v, truth = torch.cat(v, dim=2).split([4, 3], dim=1)
            mask, charged = torch.cat(mask, dim=2).bool(), torch.cat(charged, dim=2).squeeze(1)

        with torch.autocast('cuda', enabled=self.use_amp):
            embeds = [self.input_embed] * n if self.share_embed else self.input_embeds
            x = torch.cat([embeds[i](x[i]) for i in range(n)], dim=1)
            x, padding_mask = self.part._forward_encoder(x, v=v, mask=mask)
            output = self.part.fc(self.part._forward_aggregator(x, padding_mask))
            aux = self._aux_losses(x, charged, torch.hypot(v[:, 0], v[:, 1]), ~padding_mask, truth)
        return torch.cat([output.float(), aux], dim=1)


def get_model(data_config, **kwargs):
    kwargs.pop('aux_weights', None)
    tagger, base.ParticleTransformerTagger_ncoll = base.ParticleTransformerTagger_ncoll, AuxTagger
    try:
        return base.get_model(data_config, **kwargs)
    finally:
        base.ParticleTransformerTagger_ncoll = tagger


class AuxLoss(nn.Module):
    """Base loss plus the weighted auxiliary losses, which are the last columns of the model output."""

    def __init__(self, base_loss, weights, log_every=500):
        super().__init__()
        self.base_loss, self.weights, self.log_every = base_loss, weights, log_every
        self.sums, self.count = 0, 0

    def forward(self, input_cls, input_reg, target_cls, target_reg):
        n = len(AUX_TASKS)
        loss, monitor = self.base_loss(input_cls, input_reg[:, :-n], target_cls, target_reg)
        aux = input_reg[:, -n:].mean(0)
        # validation: keep the base loss only, so that the best epoch is comparable to trainings without auxiliary tasks
        if torch.is_grad_enabled():
            loss = loss + (aux * aux.new_tensor(self.weights)).sum()
        self.sums, self.count = self.sums + aux.detach(), self.count + 1
        if self.count == self.log_every:
            _logger.info('Aux losses (%s): %s', 'train' if torch.is_grad_enabled() else 'val',
                         ', '.join('%s %.4f' % (k, x) for k, x in zip(AUX_TASKS, (self.sums / self.count).tolist())))
            self.sums, self.count = 0, 0
        return loss, monitor


def get_loss(data_config, **kwargs):
    # -o aux_weights: weight of each auxiliary loss (hsfrac, origin, vertex)
    weights = kwargs.pop('aux_weights', (0.5, 0.5, 0.5))
    assert len(weights) == len(AUX_TASKS)
    return AuxLoss(base.get_loss(data_config, **kwargs), weights)
