import os
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import pearsonr
import pandas as pd

# ===================== 配置 =====================
ROOT_DIR = 'ECG'
CLASSES = ['N', 'S', 'V', 'F', 'Q']
FS = 360
WINDOW_MS = 100

results = []

def preprocess_data(data):
    """将3D数据转换为2D (n_samples, length)"""
    if data.ndim == 3:
        # 情况1: (n, 1, 300) -> squeeze -> (n, 300)
        if data.shape[1] == 1:
            data = data.squeeze(axis=1)
        # 情况2: (n, 300, 1) -> squeeze -> (n, 300)
        elif data.shape[2] == 1:
            data = data.squeeze(axis=-1)
        else:
            # 情况3: (n, 300, channels) -> 取第一个通道
            data = data[:, :, 0]
    return data

def extract_qrs_template(signal, fs=360, half_win=100):
    """提取R峰周围固定窗口的QRS模板"""
    # 确保输入是1D
    if isinstance(signal, np.ndarray) and signal.ndim > 1:
        signal = signal.flatten()
    
    half_len = int(half_win * fs / 1000)
    
    # 调整参数: 如果信号已经归一化到[-1,1]，height=0.1太低了，改为0.3
    peaks, _ = find_peaks(np.abs(signal), height=0.3, distance=int(0.2*fs))
    if len(peaks) == 0:
        # 如果没找到，降低阈值再试一次
        peaks, _ = find_peaks(np.abs(signal), height=0.1, distance=int(0.15*fs))
        if len(peaks) == 0:
            return None
    r_idx = peaks[np.argmax(np.abs(signal[peaks]))]
    
    if r_idx < half_len or r_idx > len(signal) - half_len:
        return None
    return signal[r_idx - half_len : r_idx + half_len]

def compute_qrs_width(signal, fs=360):
    """估算QRS宽度"""
    if isinstance(signal, np.ndarray) and signal.ndim > 1:
        signal = signal.flatten()
    
    peaks, _ = find_peaks(np.abs(signal), height=0.1, distance=int(0.2*fs))
    if len(peaks) == 0:
        return 0
    r_idx = peaks[np.argmax(np.abs(signal[peaks]))]
    left = r_idx - 1
    right = r_idx + 1
    while left > 0 and signal[left] * signal[r_idx] > 0:
        left -= 1
    while right < len(signal)-1 and signal[right] * signal[r_idx] > 0:
        right += 1
    return right - left

# ===================== 主循环 =====================
for cls in CLASSES:
    print(f"Processing class {cls}...")
    
    real_path = os.path.join(ROOT_DIR, f'ECG_{cls}', 'samples', 'ECG_norm_truth_300_train.npy')
    fake_path = os.path.join(ROOT_DIR, f'ECG_{cls}', 'ddpm_fake_ecg.npy')
    
    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        print(f"  Skipping {cls}: files not found.")
        continue
    
    real_data = np.load(real_path)
    fake_data = np.load(fake_path)
    
    # ===== 关键修复：预处理数据维度 =====
    real_data = preprocess_data(real_data)
    fake_data = preprocess_data(fake_data)
    
    print(f"  real_data shape: {real_data.shape}, fake_data shape: {fake_data.shape}")
    
    n_samples = min(len(real_data), len(fake_data))
    real_data = real_data[:n_samples]
    fake_data = fake_data[:n_samples]
    
    real_templates = []
    fake_templates = []
    real_widths = []
    fake_widths = []
    
    for i in range(n_samples):
        rt = extract_qrs_template(real_data[i])
        ft = extract_qrs_template(fake_data[i])
        if rt is not None and ft is not None and len(rt) == len(ft):
            real_templates.append(rt)
            fake_templates.append(ft)
            real_widths.append(compute_qrs_width(real_data[i]))
            fake_widths.append(compute_qrs_width(fake_data[i]))
    
    if len(real_templates) == 0:
        print(f"  {cls}: No valid templates extracted.")
        continue
    
    real_templates = np.array(real_templates)
    fake_templates = np.array(fake_templates)
    
    avg_real = np.mean(real_templates, axis=0)
    avg_fake = np.mean(fake_templates, axis=0)
    
    corr, _ = pearsonr(avg_real, avg_fake)
    
    avg_width_real = np.mean(real_widths)
    avg_width_fake = np.mean(fake_widths)
    width_error = abs(avg_width_real - avg_width_fake) / avg_width_real if avg_width_real > 0 else 0
    
    amp_real = np.max(np.abs(avg_real))
    amp_fake = np.max(np.abs(avg_fake))
    amp_error = abs(amp_real - amp_fake) / amp_real if amp_real > 0 else 0
    
    results.append({
        'Class': cls,
        'N_Samples': n_samples,
        'QRS_Similarity': corr,
        'QRS_Width_Error(%)': width_error * 100,
        'Amplitude_Error(%)': amp_error * 100
    })
    
    print(f"  {cls}: Similarity={corr:.4f}, WidthErr={width_error*100:.2f}%, AmpErr={amp_error*100:.2f}%")
    
    # 可选：保存模板对比图
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        plt.plot(avg_real, label='Real', color='black', linewidth=2)
        plt.plot(avg_fake, label='BioDiff', color='red', linestyle='--', linewidth=2)
        plt.legend(fontsize=12)
        plt.title(f'QRS Template: {cls} class', fontsize=14)
        plt.xlabel('Time (samples)', fontsize=12)
        plt.ylabel('Amplitude', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'qrs_comparison_{cls}.png', dpi=150)
        plt.close()
        print(f"  Saved plot: qrs_comparison_{cls}.png")
    except:
        pass

# ===================== 输出结果 =====================
df = pd.DataFrame(results)
print("\n" + "="*60)
print("ECG Pathological Preservation by Class")
print("="*60)
print(df.to_string(index=False))
df.to_csv('ecg_pathology_results.csv', index=False)
print("\nResults saved to ecg_pathology_results.csv")
