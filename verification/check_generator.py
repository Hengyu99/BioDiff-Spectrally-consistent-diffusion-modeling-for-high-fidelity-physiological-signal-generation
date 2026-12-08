"""Check model-state compatibility without updating weights or requesting a dataset."""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generation"))
from Utils.io_utils import instantiate_from_config, load_yaml_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config")
parser.add_argument("checkpoint", nargs="+")
args = parser.parse_args()
model = instantiate_from_config(load_yaml_config(args.config)["model"])
failed = False
for path in args.checkpoint:
    data = torch.load(path, map_location="cpu")
    try:
        model.load_state_dict(data["model"], strict=True)
        print(path, "model OK", data["step"])
    except RuntimeError as error:
        failed = True
        print(path, error)
sys.exit(int(failed))
