"""Compare a fixed diffusion and classification example with its source outputs."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("generation", help="Generator directory relative to root")
    parser.add_argument("classification", help="Classifier directory relative to root")
    parser.add_argument("output", type=Path, help="Output NPZ for the current run")
    args = parser.parse_args()

    reference = Path(__file__).with_name("synthetic.npz")
    if not reference.is_file():
        parser.error(f"Missing the original reference fixture: {reference}")
    # np.savez appends .npz if the provided filename omits the extension.
    output = args.output if str(args.output).endswith(".npz") else Path(str(args.output) + ".npz")
    if output.resolve() == reference.resolve() or (output.exists() and output.samefile(reference)):
        parser.error("Choose a different output path to preserve the original reference fixture")

    generation = args.root.resolve() / args.generation
    sys.path[:0] = [str(generation), str(args.root.resolve() / args.classification)]
    from Utils.io_utils import load_yaml_config, instantiate_from_config
    from models.model import base_Model
    from config_files.Epilepsy_Configs import Config
    from dataloader.dataloader import Load_Dataset

    torch.set_num_threads(1)
    torch.manual_seed(123)
    config = load_yaml_config(generation / "Config/Epilepsy.yaml")
    model = instantiate_from_config(config["model"]).eval()
    x = torch.linspace(-1, 1, 356).reshape(2, 178, 1)
    t = torch.tensor([7, 41])
    noise = torch.randn_like(x)
    with torch.no_grad():
        xt = model.q_sample(x, t, noise)
        denoised = model.output(xt, t)
        loss = model._train_loss(x, t, noise=noise)
        reverse = model.p_sample(xt, 7)[0]
        dataset = Load_Dataset(dict(samples=x, labels=torch.tensor([0, 1])), Config(), "ft_1p")
        logits, _ = base_Model(Config()).eval()(dataset.x_data)

    tensors = dict(x=x, t=t, noise=noise, xt=xt, denoised=denoised, loss=loss, reverse=reverse,
                   channels=dataset.x_data, logits=logits, labels=dataset.y_data, pseudo=logits.argmax(1))
    np.savez(output, **{name: value.numpy() for name, value in tensors.items()})
    with np.load(reference) as expected, np.load(output) as actual:
        if set(expected.files) != set(actual.files):
            raise ValueError("Reference and output must contain the same fields")
        for name in expected.files:
            if np.issubdtype(expected[name].dtype, np.integer):
                np.testing.assert_array_equal(actual[name], expected[name])
            else:
                np.testing.assert_allclose(actual[name], expected[name], rtol=1e-5, atol=1e-6)
            print(name, "max_abs", np.max(np.abs(actual[name] - expected[name])))


if __name__ == "__main__":
    main()
