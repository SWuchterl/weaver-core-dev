"""example_ParticleTransformer2024PlusTagger_unified2.py (offline) with the auxiliary tasks of the scouting network."""
import os
from utils.import_tools import import_module

_dir = os.path.dirname(__file__)
aux = import_module(os.path.join(_dir, 'stage3/example_GloParT3_forScouting_aux.py'), 'aux')
aux.base = import_module(os.path.join(_dir, 'example_ParticleTransformer2024PlusTagger_unified2.py'), 'offline_base')

get_model, get_loss = aux.get_model, aux.get_loss
get_train_fn, get_evaluate_fn, get_save_fn = aux.base.get_train_fn, aux.base.get_evaluate_fn, aux.base.get_save_fn
