import os
import torch
from weaver.utils.logger import _logger
from weaver.utils.import_tools import import_module

ParT = import_module(
    os.path.join(os.path.dirname(__file__), 'ParticleTransformer.py'), 'ParT')


def get_model(data_config, **kwargs):

    cfg = dict(
        num_classes=len(data_config.label_value),
        # network configurations
        pair_input_dim=4,
        remove_self_pair=False,
        # use_pre_norm_pair=False,
        # embed_dims=[128, 128, 128],
        # embed_dims=[192, 192, 192],
        embed_dims=[192, 256, 192],
        pair_embed_dims=[64, 64, 64],
        num_heads=8,
        num_layers=8,
        num_cls_layers=2, # v1
        # num_cls_layers=3,  # v2
        block_params=None,
        cls_block_params={'dropout': 0, 'attn_dropout': 0, 'activation_dropout': 0},
        # fc_params=[(192, 0.05, "gelu")], # v2
        activation='gelu',
        # misc
        trim=True,
        for_inference=False,
        version=3,
    )

    if 'rh_features' in data_config.input_dicts:
        # electron, with rechits
        cfg.update(
            pf_input_dim=len(data_config.input_dicts['pf_features']),
            sv_input_dim=len(data_config.input_dicts['sv_features']),
            lt_input_dim=len(data_config.input_dicts['lt_features']),
            rh_input_dim=len(data_config.input_dicts['rh_features']),
            lepton_input_dim=len(data_config.input_dicts['lepton_features']),
        )
        ParticleTransformer = ParT.ParticleTransformerTaggerElectron
    else:
        # muon
        if "lepton_features" in data_config.input_dicts:
            cfg.update(
                pf_input_dim=len(data_config.input_dicts['pf_features']),
                lepton_input_dim=len(data_config.input_dicts['lepton_features']),
            )
            # lt_features / sv_features may be dropped entirely for ablation
            # studies (e.g. muon_ParT_unwnone_noLT.yaml, _noSV.yaml); the
            # muon tagger disables the corresponding branch when its dim is
            # left unset.
            if 'lt_features' in data_config.input_dicts:
                cfg.update(lt_input_dim=len(data_config.input_dicts['lt_features']))
            if 'sv_features' in data_config.input_dicts:
                cfg.update(sv_input_dim=len(data_config.input_dicts['sv_features']))
            ParticleTransformer = ParT.ParticleTransformerTaggerMuon
        else:
            # no lepton class
            cfg.update(
                pf_input_dim=len(data_config.input_dicts['pf_features']),
                sv_input_dim=len(data_config.input_dicts['sv_features']),
                lt_input_dim=len(data_config.input_dicts['lt_features']),
            )
            ParticleTransformer = ParT.ParticleTransformerTagger

    cfg.update(**kwargs)
    _logger.info('Model config: %s' % str(cfg))

    model = ParticleTransformer(**cfg)

    model_info = {
        'input_names': list(data_config.input_names),
        'input_shapes': {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        'output_names': ['softmax'],
        'dynamic_axes': {**{k: {0: 'N', 2: 'n_' + k.split('_')[0]} for k in data_config.input_names}, **{'softmax': {0: 'N'}}},
    }

    return model, model_info


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()
