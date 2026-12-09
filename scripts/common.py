"""Small helpers shared by the pipeline scripts."""

import argparse
from pathlib import Path

import yaml

from src.data import load_raw, select_batteries

FIG_DIR = Path("results/figures")
TABLE_DIR = Path("results/tables")


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="config.yaml",
                        help="path to the YAML configuration file")
    return parser.parse_args()


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_selected(config):
    """Raw data -> only the batteries listed in the config, with x and SOH."""
    raw = load_raw(config["raw_data"])
    return raw, select_batteries(raw, config["batteries"])


def ensure_output_dirs():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
