import os
import sys

# kaggle runtime extracts the archive here; local file-path agents exec from
# the extraction dir as cwd. No __file__ in either loader.
_KAGGLE_DIR = "/kaggle_simulations/agent"
_BASE = _KAGGLE_DIR if os.path.isdir(_KAGGLE_DIR) else os.getcwd()
sys.path.insert(0, _BASE)
os.environ["KFARM_WEIGHTS"] = os.path.join(_BASE, "weights.pt")
# Deterministic action selection by default (measured 2026-08-27: sampling
# cost a diffuse policy games against the STARTER bot; argmax left a sharp
# one unchanged). Read at kaggle_agent import time, so it must be set here.
# Export KFARM_DETERMINISTIC=0 to restore sampling for A/B runs.
os.environ.setdefault("KFARM_DETERMINISTIC", "1")

from kfarm.deploy.kaggle_agent import agent as _agent


def agent(obs, config):
    return _agent(obs, config)
