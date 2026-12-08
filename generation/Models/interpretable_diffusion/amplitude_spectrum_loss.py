"""Amplitude-Spectrum Loss as used by the BioDiff training configurations."""
import torch
import torch.nn.functional as F
from einops import reduce

from Models.interpretable_diffusion.model_utils import extract


def weighted_focal_l1_loss(inputs, targets, weights=None, activate='sigmoid', beta=.3, gamma=1.3,reduction=''):
    loss = F.l1_loss(inputs, targets, reduction='none')
    loss *= (torch.tanh(beta * torch.abs(inputs - targets))) ** gamma if activate == 'tanh' else \
        (2 * torch.sigmoid(beta * torch.abs(inputs - targets)) - 1) ** gamma
    if weights is not None:
        loss *= weights.expand_as(loss)
    return loss


def amplitude_spectrum_loss(prediction, target, t, loss_weight, *, loss_fn,
                            loss_args, use_ff, ff_weight):
    """Reduce time and Fourier errors of clean signals [B,L,C] to a scalar.

    The focal-L1 configuration is ASL. The L1 and L2 ablations reuse the
    reduction with their own elementwise criterion. FFT uses forward
    normalization and compares real and imaginary components separately.
    """
    loss = loss_fn(prediction, target, **loss_args)
    if use_ff:
        pred_fft = torch.fft.fft(prediction.transpose(1, 2), norm="forward").transpose(1, 2)
        target_fft = torch.fft.fft(target.transpose(1, 2), norm="forward").transpose(1, 2)
        real_loss = loss_fn(pred_fft.real, target_fft.real, **loss_args)
        imag_loss = loss_fn(pred_fft.imag, target_fft.imag, **loss_args)
        loss += ff_weight * (real_loss + imag_loss)

    loss = reduce(loss, 'b ... -> b (...)', 'mean')
    loss = loss * extract(loss_weight, t, loss.shape)
    return loss.mean()
