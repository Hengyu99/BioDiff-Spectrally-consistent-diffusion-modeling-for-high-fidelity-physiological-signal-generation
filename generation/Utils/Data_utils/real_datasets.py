import os
import torch
import numpy as np

from scipy import io
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset
from Models.interpretable_diffusion.model_utils import normalize_to_neg_one_to_one, unnormalize_to_zero_to_one
from Models.AE import Autoencoder
from Utils.masking_utils import noise_mask


class _SingleClassDataset(Dataset):
    """One MAT class per run. The denoiser receives (batch, time, feature)."""

    uses_autoencoder = False

    def __init__(
        self,
        name,
        data_root,
        window=None,
        proportion=0.8,
        save2npy=True,
        neg_one_to_one=True,
        seed=123,
        period='train',
        output_dir='./OUTPUT',
        predict_length=None,
        missing_ratio=None,
        style='separate',
        distribution='geometric',
        mean_mask_length=3,
        mat_file=None,
        class_key=None,
        ae_weights="AE.pth",
        ae_device=None,
    ):
        super().__init__()
        assert period in ['train', 'test'], 'period must be train or test.'

        self.auto_norm = neg_one_to_one
        self.dir = os.path.join(output_dir, 'samples')
        os.makedirs(self.dir, exist_ok=True)
        self.pred_len, self.missing_ratio = predict_length, missing_ratio
        self.style, self.distribution, self.mean_mask_length = style, distribution, mean_mask_length

        # YAML retains window and proportion for compatibility. The MAT array
        # supplies the actual length and contains the entire selected class.
        key = self.default_class if class_key is None else class_key
        options = {"ae_weights": ae_weights, "ae_device": ae_device} if self.uses_autoencoder else {}
        self.rawdata, self.scaler = self.read_data(data_root, mat_file, key, **options)
        self.window, self.var_num = self.rawdata.shape[1], self.rawdata.shape[2]

        self.period, self.save2npy = period, save2npy
        self.samples = self.normalize(self.rawdata)
        self.sample_num = self.samples.shape[0]

        if period == 'test':
            if missing_ratio is not None:
                self.masking = self.mask_data(seed)
            elif predict_length is not None:
                masks = np.ones(self.samples.shape)
                masks[:, -predict_length:, :] = 0
                self.masking = masks.astype(bool)
            else:
                raise NotImplementedError()

    def normalize(self, sq):
        d = self.__normalize(sq.reshape(-1, self.var_num))
        data = d.reshape(-1, self.window, self.var_num)
        if self.save2npy:
            np.save(os.path.join(self.dir, f"{self.prefix}_ground_truth_{self.window}_{self.period}.npy"), sq)

            saved = unnormalize_to_zero_to_one(data) if self.auto_norm else data
            np.save(os.path.join(self.dir, f"{self.prefix}_norm_truth_{self.window}_{self.period}.npy"), saved)

        return data

    def __normalize(self, rawdata):
        data = self.scaler.transform(rawdata)
        if self.auto_norm:
            data = normalize_to_neg_one_to_one(data)
        return data

    def unnormalize(self, sq):
        d = self.__unnormalize(sq.reshape(-1, self.var_num))
        return d.reshape(-1, self.window, self.var_num)

    def __unnormalize(self, data):
        if self.auto_norm:
            data = unnormalize_to_zero_to_one(data)
        return self.scaler.inverse_transform(data)

    def mask_data(self, seed=2023):
        masks = np.ones_like(self.samples)
        # Store the state of the RNG to restore later.
        st0 = np.random.get_state()
        np.random.seed(seed)

        for idx in range(self.samples.shape[0]):
            x = self.samples[idx, :, :]  # (seq_length, feat_dim) array
            mask = noise_mask(x, self.missing_ratio, self.mean_mask_length, self.style,
                              self.distribution)  # (seq_length, feat_dim) boolean array
            masks[idx, :, :] = mask

        if self.save2npy:
            np.save(os.path.join(self.dir, f"{self.prefix}_masking_{self.window}.npy"), masks)

        # Restore RNG.
        np.random.set_state(st0)
        return masks.astype(bool)

    def __getitem__(self, ind):
        if self.period == 'test':
            x = self.samples[ind, :, :]  # (seq_length, feat_dim) array
            m = self.masking[ind, :, :]  # (seq_length, feat_dim) boolean array
            return torch.from_numpy(x).float(), torch.from_numpy(m)
        x = self.samples[ind, :, :]  # (seq_length, feat_dim) array
        return torch.from_numpy(x).float()

    def __len__(self):
        return self.sample_num

    @classmethod
    def read_data(cls, filepath, mat_file, class_key):
        path = mat_file or os.path.join(filepath, cls.mat_name)
        data = io.loadmat(path)[class_key]
        print("data shape: ", data.shape)
        scaler = MinMaxScaler().fit(data.reshape(-1, 1))
        return data.reshape(len(data), -1, 1), scaler


class EpilepsyDataset(_SingleClassDataset):
    prefix = "epilepsy"
    mat_name = "pseudo_100p_epilepsy.mat"
    default_class = "Epilepsy"


class ECGDataset(_SingleClassDataset):
    prefix = "ECG"
    mat_name = "pseudo_100p_ecg.mat"
    default_class = "Q"


class SleepEDFDataset(_SingleClassDataset):
    prefix = "SleepEDF"
    default_class = "W"
    uses_autoencoder = True

    @staticmethod
    def read_data(filepath, mat_file, class_key, ae_weights, ae_device=None):
        path = mat_file or os.path.join(filepath, "pseudo_100p_SleepEDF.mat")
        data = io.loadmat(path)[class_key]
        print("data shape: ", data.shape)
        # Map waveform epochs (N, 1, 3000) to latent features (N, 128).
        device = ae_device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = Autoencoder(1, 128, 128, data.shape[-1]).to(device)
        model.load_state_dict(torch.load(ae_weights, map_location=device))
        model.eval()
        with torch.no_grad():
            data_tensor = torch.tensor(data, dtype=torch.float32).to(device)
            features = model.encoder(data_tensor).cpu().numpy()

        scaler = MinMaxScaler().fit(features.reshape(-1, 1))
        return features.reshape(len(features), -1, 1), scaler
