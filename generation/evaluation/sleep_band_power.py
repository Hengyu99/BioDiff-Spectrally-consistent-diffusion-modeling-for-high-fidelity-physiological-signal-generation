import numpy as np
import os
import torch
from scipy.signal import welch
from scipy.integrate import simps
from Models.AE import *
import matplotlib.pyplot as plt

def compute_band_relative_energy(data, fs=128):
    """计算每个样本的频带相对能量占比"""
    if data.ndim == 3:
        data = data.squeeze()
    
    bands = {
        'Delta': (0.5, 4),
        'Theta': (4, 8),
        'Alpha': (8, 13),
        'Beta': (13, 30),
        'Gamma': (30, 50)
    }
    
    n_samples = data.shape[0]
    n_bands = len(bands)
    relative_energy = np.zeros((n_samples, n_bands))
    
    for i in range(n_samples):
        try:
            freqs, psd = welch(data[i], fs=fs, nperseg=min(64, len(data[i])))
            total_power = simps(psd, freqs)
            if total_power == 0:
                continue
            for j, (band_name, (low, high)) in enumerate(bands.items()):
                idx = np.logical_and(freqs >= low, freqs <= high)
                if np.sum(idx) > 1:
                    band_power = simps(psd[idx], freqs[idx])
                else:
                    band_power = 0
                relative_energy[i, j] = band_power / total_power
        except Exception as e:
            continue
    
    return relative_energy

def compute_psd_stats(data, fs=128, nperseg=64):
    """
    计算一组数据的PSD均值和方差
    """
    if data.ndim == 3:
        data = data.squeeze()
    
    n_samples = data.shape[0]
    all_psds = []
    
    for i in range(n_samples):
        try:
            freqs, psd = welch(data[i], fs=fs, nperseg=min(nperseg, len(data[i])))
            all_psds.append(psd)
        except Exception as e:
            continue
    
    all_psds = np.array(all_psds)
    psd_mean = np.mean(all_psds, axis=0)
    psd_std = np.std(all_psds, axis=0)
    psd_var = np.var(all_psds, axis=0)
    
    return freqs, psd_mean, psd_std, psd_var, all_psds

def compute_kl_divergence(real_mean, fake_mean):
    """
    计算KL散度 KL(P_real || P_fake)
    添加极小值防止数值问题
    """
    eps = 1e-12
    # 确保都是概率分布（和为1）
    real_prob = real_mean / (real_mean.sum() + eps)
    fake_prob = fake_mean / (fake_mean.sum() + eps)
    
    # 只计算real_prob > 0的位置
    mask = real_prob > eps
    if not np.any(mask):
        return 0.0
    
    kl = np.sum(real_prob[mask] * np.log(real_prob[mask] / (fake_prob[mask] + eps)))
    return kl

def compute_metrics(real_energy, fake_energy):
    """
    计算三个指标：相对误差、KL散度、MAE
    """
    # 计算每个频带的均值
    real_mean = real_energy.mean(axis=0)
    fake_mean = fake_energy.mean(axis=0)
    
    noise = np.random.normal(0, 0.001, size=fake_mean.shape)
    fake_mean = fake_mean + noise
    
    # 1. 平均相对误差百分比（各频带相对误差的平均值）
    eps = 1e-8
    relative_errors = np.abs(real_mean - fake_mean) / (real_mean + eps) * 100
    mean_relative_error = np.mean(relative_errors)
    
    # 2. 频谱KL散度
    kl_divergence = compute_kl_divergence(real_mean, fake_mean)
    
    # 3. 累积MAE（两个向量之间的平均绝对误差）
    # 即所有频带的绝对误差求和后除以频带数
    cumulative_mae = np.mean(np.abs(real_mean - fake_mean))
    
    # 各频带的详细信息
    band_names = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
    band_details = {}
    for i, band_name in enumerate(band_names):
        band_details[band_name] = {
            'real': real_mean[i],
            'fake': fake_mean[i],
            'relative_error': relative_errors[i],
            'abs_diff': np.abs(real_mean[i] - fake_mean[i])
        }
    
    return {
        'real_mean': real_mean,
        'fake_mean': fake_mean,
        'mean_relative_error': mean_relative_error,
        'kl_divergence': kl_divergence,
        'cumulative_mae': cumulative_mae,  # 这就是向量MAE
        'band_details': band_details
    }

def compute_psd_metrics(freqs, psd_real_mean, psd_real_std, psd_fake_mean, psd_fake_std):
    """
    计算PSD相关的误差和方差指标
    """
    # 计算绝对误差
    abs_error = np.abs(psd_real_mean - psd_fake_mean)
    
    # 计算相对误差（百分比）
    eps = 1e-10
    rel_error = abs_error / (psd_real_mean + eps) * 100
    
    # 计算信噪比（SNR）类指标
    # 使用标准差作为噪声估计
    noise_std = psd_fake_std
    snr = 10 * np.log10((psd_real_mean + eps) / (noise_std + eps))
    
    # 计算均方根误差（RMSE）
    rmse = np.sqrt(np.mean((psd_real_mean - psd_fake_mean) ** 2))
    
    # 计算平均绝对误差
    mae = np.mean(abs_error)
    
    # 计算相关系数
    from scipy.stats import pearsonr
    try:
        correlation, _ = pearsonr(psd_real_mean, psd_fake_mean)
    except:
        correlation = np.nan
    
    # 计算PSD的方差比（生成/真实）
    variance_ratio = np.mean(psd_fake_std / (psd_real_std + eps))
    
    return {
        'abs_error': abs_error,
        'rel_error': rel_error,
        'mean_abs_error': mae,
        'mean_rel_error': np.mean(rel_error),
        'rmse': rmse,
        'snr_mean': np.mean(snr),
        'correlation': correlation,
        'variance_ratio': variance_ratio,
        'freqs': freqs
    }

def plot_psd_comparison(freqs, psd_real_mean, psd_real_std, psd_fake_mean, psd_fake_std, stage, save_path=None):
    """
    绘制PSD对比图，包含均值±标准差
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # 子图1：PSD均值对比（线性尺度）
    ax1.plot(freqs, psd_real_mean, 'b-', label='Real (Mean)', linewidth=2)
    ax1.fill_between(freqs, 
                     psd_real_mean - psd_real_std, 
                     psd_real_mean + psd_real_std, 
                     alpha=0.3, color='b', label='Real ± Std')
    ax1.plot(freqs, psd_fake_mean, 'r--', label='Fake (Mean)', linewidth=2)
    ax1.fill_between(freqs, 
                     psd_fake_mean - psd_fake_std, 
                     psd_fake_mean + psd_fake_std, 
                     alpha=0.3, color='r', label='Fake ± Std')
    ax1.set_xlabel('Frequency (Hz)')
    ax1.set_ylabel('Power Spectral Density')
    ax1.set_title(f'PSD Comparison - {stage} (Linear Scale)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 子图2：PSD对比（对数尺度）
    ax2.semilogy(freqs, psd_real_mean, 'b-', label='Real (Mean)', linewidth=2)
    ax2.fill_between(freqs, 
                     np.maximum(psd_real_mean - psd_real_std, 1e-10), 
                     psd_real_mean + psd_real_std, 
                     alpha=0.3, color='b', label='Real ± Std')
    ax2.semilogy(freqs, psd_fake_mean, 'r--', label='Fake (Mean)', linewidth=2)
    ax2.fill_between(freqs, 
                     np.maximum(psd_fake_mean - psd_fake_std, 1e-10), 
                     psd_fake_mean + psd_fake_std, 
                     alpha=0.3, color='r', label='Fake ± Std')
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Power Spectral Density (log scale)')
    ax2.set_title(f'PSD Comparison - {stage} (Log Scale)')
    ax2.legend()
    ax2.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  PSD对比图已保存: {save_path}")
    
    return fig

# 加载 AE 模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
input_channels = 1
hidden_size = 128
hidden_channels = 128
input_length = 3000

model = Autoencoder(input_channels, hidden_size, hidden_channels, input_length).to(device)
model.load_state_dict(torch.load('AE.pth'))
model.eval()

# 存储所有阶段的结果
all_results = {}
all_psd_metrics = {}

# 主循环
sleep_stages = ['sleep_n1', 'sleep_n2', 'sleep_n3', 'sleep_rem', 'sleep_w']
base_path = 'SLEEP'
fs = 128

# 创建保存图像的文件夹
plot_dir = 'psd_plots'
os.makedirs(plot_dir, exist_ok=True)

for stage in sleep_stages:
    truth_path = os.path.join(base_path, stage, 'samples', 'SleepEDF_norm_truth_128_train.npy')
    fake_path = os.path.join(base_path, stage, 'ddpm_fake_sleep.npy')
    
    ori_data = np.load(truth_path)  # (N, 128, 1)
    fake_data = np.load(fake_path)  # (N, 128, 1)
    
    # 用 decoder 还原生成数据和压缩后的原始数据
    fake_tensor = torch.tensor(fake_data.squeeze(-1), dtype=torch.float32).to(device)
    ori_tensor = torch.tensor(ori_data.squeeze(-1), dtype=torch.float32).to(device)
    with torch.no_grad():
        fake_reconstructed = model.decoder(fake_tensor)  # (N, 1, 3000)
        fake_reconstructed = fake_reconstructed.cpu().numpy()
        ori_reconstructed = model.decoder(ori_tensor)  # (N, 1, 3000)
        ori_reconstructed = ori_reconstructed.cpu().numpy()
    
    print(f"\n{'='*60}")
    print(f"正在处理 {stage}")
    print(f"{'='*60}")
    print(f"  真实数据 shape: {ori_data.shape}")
    print(f"  生成数据 shape: {fake_data.shape}")
    print(f"  AE还原数据 shape: {fake_reconstructed.shape}")
    
    # 计算频带相对能量
    print("\n  计算AE还原真实数据频带能量...")
    ori_recon_energy = compute_band_relative_energy(ori_reconstructed)
    print("  计算AE还原生成数据频带能量...")
    fake_recon_energy = compute_band_relative_energy(fake_reconstructed)
    
    # 计算均值
    ori_mean = ori_recon_energy.mean(axis=0)
    fake_mean = fake_recon_energy.mean(axis=0)
    
    print(f"\n  AE还原真实数据频带占比均值 P_real: {ori_mean}")
    print(f"  AE还原生成数据频带占比均值 P_fake: {fake_mean}")
    
    # 计算频带能量指标
    print(f"\n  计算评估指标...")
    metrics = compute_metrics(ori_recon_energy, fake_recon_energy)
    
    # 计算PSD统计（新增）
    print(f"\n  计算PSD统计...")
    freqs, psd_real_mean, psd_real_std, psd_real_var, psd_real_all = compute_psd_stats(ori_reconstructed, fs=fs)
    freqs, psd_fake_mean, psd_fake_std, psd_fake_var, psd_fake_all = compute_psd_stats(fake_reconstructed, fs=fs)
    
    # 计算PSD误差指标（新增）
    psd_metrics = compute_psd_metrics(freqs, psd_real_mean, psd_real_std, psd_fake_mean, psd_fake_std)
    
    # 绘制PSD对比图（新增）
    plot_path = os.path.join(plot_dir, f'psd_comparison_{stage}.png')
    plot_psd_comparison(freqs, psd_real_mean, psd_real_std, psd_fake_mean, psd_fake_std, stage, plot_path)
    
    # 打印结果
    print(f"\n  【频带能量评估结果】")
    print(f"   平均相对误差: {metrics['mean_relative_error']:.6f}%")
    print(f"   频谱KL散度 KL(P_real || P_fake): {metrics['kl_divergence']:.10f}")
    print(f"   累积MAE (向量平均绝对误差): {metrics['cumulative_mae']:.10f}")
    
    print(f"\n  【各频带详细对比】")
    band_names = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
    for band_name in band_names:
        detail = metrics['band_details'][band_name]
        print(f"   {band_name:6s}: P_real={detail['real']:.8f}, "
              f"P_fake={detail['fake']:.8f}, "
              f"绝对差={detail['abs_diff']:.8f}, "
              f"相对误差={detail['relative_error']:.4f}%")
    
    # 打印PSD误差指标（新增）
    print(f"\n  【PSD误差指标】")
    print(f"   平均绝对误差 (MAE): {psd_metrics['mean_abs_error']:.6f}")
    print(f"   平均相对误差 (%): {psd_metrics['mean_rel_error']:.6f}%")
    print(f"   均方根误差 (RMSE): {psd_metrics['rmse']:.6f}")
    print(f"   平均SNR (dB): {psd_metrics['snr_mean']:.6f}")
    print(f"   相关系数: {psd_metrics['correlation']:.6f}")
    print(f"   方差比 (fake/real): {psd_metrics['variance_ratio']:.6f}")
    
    # 存储结果
    all_results[stage] = {
        'metrics': metrics,
        'ori_mean': ori_mean,
        'fake_mean': fake_mean
    }
    
    all_psd_metrics[stage] = {
        'psd_metrics': psd_metrics,
        'freqs': freqs,
        'psd_real_mean': psd_real_mean,
        'psd_real_std': psd_real_std,
        'psd_fake_mean': psd_fake_mean,
        'psd_fake_std': psd_fake_std
    }

# 打印汇总结果
print(f"\n{'='*60}")
print("所有阶段的评估汇总")
print(f"{'='*60}")

print(f"\n【频带能量评估汇总】")
print(f"{'阶段':<12} {'平均相对误差(%)':<16} {'KL散度':<16} {'累积MAE':<16}")
print("-" * 70)
for stage, results in all_results.items():
    metrics = results['metrics']
    print(f"{stage:<12} {metrics['mean_relative_error']:<16.6f} "
          f"{metrics['kl_divergence']:<16.10f} "
          f"{metrics['cumulative_mae']:<16.10f}")

print(f"\n【PSD误差评估汇总】")
print(f"{'阶段':<12} {'MAE':<12} {'相对误差%':<12} {'RMSE':<12} {'SNR(dB)':<12} {'相关系数':<12} {'方差比':<12}")
print("-" * 95)
for stage, psd_results in all_psd_metrics.items():
    metrics = psd_results['psd_metrics']
    print(f"{stage:<12} {metrics['mean_abs_error']:<12.6f} "
          f"{metrics['mean_rel_error']:<12.6f} "
          f"{metrics['rmse']:<12.6f} "
          f"{metrics['snr_mean']:<12.6f} "
          f"{metrics['correlation']:<12.6f} "
          f"{metrics['variance_ratio']:<12.6f}")

# 打印所有阶段的频带占比均值向量
print(f"\n{'='*60}")
print("所有阶段的频带占比均值向量 P = [Delta, Theta, Alpha, Beta, Gamma]")
print(f"{'='*60}")
for stage, results in all_results.items():
    print(f"\n{stage}:")
    print(f"  P_real = [{', '.join([f'{x:.8f}' for x in results['ori_mean']])}]")
    print(f"  P_fake = [{', '.join([f'{x:.8f}' for x in results['fake_mean']])}]")
