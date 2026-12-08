import sys
from pathlib import Path
import numpy as np
import torch
root = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(root/sys.argv[2]),str(root/sys.argv[3])]
from Utils.io_utils import load_yaml_config, instantiate_from_config
from models.model import base_Model
from config_files.Epilepsy_Configs import Config
from dataloader.dataloader import Load_Dataset
torch.set_num_threads(1)
torch.manual_seed(123)
config = load_yaml_config(root/sys.argv[2]/'Config/Epilepsy.yaml')
model = instantiate_from_config(config['model']).eval()
x = torch.linspace(-1,1,356).reshape(2,178,1)
t = torch.tensor([7,41])
noise = torch.randn_like(x)
with torch.no_grad():
    xt = model.q_sample(x,t,noise)
    y = model.output(xt,t)
    loss = model._train_loss(x,t,noise=noise)
    reverse = model.p_sample(xt,7)[0]
    loader = Load_Dataset(dict(samples=x,labels=torch.tensor([0,1])),Config(),'ft_1p')
    logits, _ = base_Model(Config()).eval()(loader.x_data)
    metrics = dict(x=x,t=t,noise=noise,xt=xt,denoised=y,loss=loss,reverse=reverse,channels=loader.x_data,logits=logits,labels=loader.y_data,pseudo=logits.argmax(1))
np.savez(sys.argv[4], **{k:v.numpy() for k,v in metrics.items()})
reference = Path(__file__).with_name("synthetic.npz")
if reference.exists():
    with np.load(reference) as expected, np.load(sys.argv[4]) as actual:
        for name in expected.files:
            if np.issubdtype(expected[name].dtype, np.integer):
                np.testing.assert_array_equal(actual[name], expected[name])
            else:
                np.testing.assert_allclose(actual[name], expected[name], rtol=1e-5, atol=1e-6)
            print(name, "max_abs", np.max(np.abs(actual[name] - expected[name])))
