import argparse
from pathlib import Path
import yaml


def load_energy_config(config_path):
    with Path(config_path).open("r", encoding="utf-8-sig") as f:
        config = yaml.safe_load(f)
    return argparse.Namespace(**config["energy"])
