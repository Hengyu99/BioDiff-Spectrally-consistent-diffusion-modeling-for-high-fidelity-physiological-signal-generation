"""Detect spikes, score paired Epilepsy signals, and report the original Top-20."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter, find_peaks
from scipy.stats import wasserstein_distance, entropy
from scipy.spatial.distance import jensenshannon
from scipy.fft import rfft, rfftfreq
import argparse
from pathlib import Path
import os
from datetime import datetime

# ==================== 第一部分：棘波检测器 ====================

class SpikeDetector:
    """EEG棘波检测器 - 基于NEO算子"""

    def __init__(self, fs=178, lowcut=1, highcut=30, neo_threshold_multiplier=3.5,
                 min_peak_distance_ms=20):
        self.fs = fs
        self.lowcut = lowcut
        self.highcut = highcut
        self.neo_threshold_multiplier = neo_threshold_multiplier
        self.min_peak_distance = int(min_peak_distance_ms / 1000 * fs)

        nyq = 0.5 * fs
        b, a = butter(4, [lowcut/nyq, highcut/nyq], btype='band')
        self.b = b
        self.a = a

    def _ensure_1d(self, signal):
        """确保信号是1维数组"""
        signal = np.asarray(signal)
        if signal.ndim > 1:
            # 如果是 (178, 1) 或 (1, 178)，压平
            signal = signal.flatten()
        return signal

    def _filter(self, signal):
        signal = self._ensure_1d(signal)
        return lfilter(self.b, self.a, signal)

    def _compute_neo(self, signal):
        signal = self._ensure_1d(signal)
        neo = np.zeros_like(signal)
        neo[1:-1] = signal[1:-1]**2 - signal[0:-2] * signal[2:]
        neo[0] = signal[0]**2 - signal[0] * signal[1]
        neo[-1] = signal[-1]**2 - signal[-2] * signal[-1]
        neo = np.maximum(neo, 0)
        return neo

    def detect(self, signal):
        signal = self._ensure_1d(signal)
        if len(signal) < 10:
            return np.array([]), np.array([])

        filtered = self._filter(signal)
        neo = self._compute_neo(filtered)
        threshold = np.mean(neo) * self.neo_threshold_multiplier
        peaks, properties = find_peaks(neo, height=threshold, distance=self.min_peak_distance)

        if len(peaks) > 0:
            return peaks, properties['peak_heights']
        else:
            return np.array([]), np.array([])

    def has_spike(self, signal):
        peaks, _ = self.detect(signal)
        return len(peaks) > 0

    def get_spike_features(self, signal, pre_ms=20, post_ms=40):
        signal = self._ensure_1d(signal)
        peaks, _ = self.detect(signal)
        if len(peaks) == 0:
            return np.array([])

        pre_samples = int(pre_ms / 1000 * self.fs)
        post_samples = int(post_ms / 1000 * self.fs)
        features = []

        for peak in peaks:
            start = max(0, peak - pre_samples)
            end = min(len(signal), peak + post_samples)
            if end - start < pre_samples + post_samples:
                continue

            segment = signal[start:end]
            peak_idx_in_segment = peak - start

            amp = np.max(np.abs(segment))
            rms = np.sqrt(np.mean(segment**2))

            if np.std(segment) > 1e-9:
                kurtosis = np.mean(((segment - np.mean(segment)) / np.std(segment))**4) - 3
            else:
                kurtosis = 0

            if peak_idx_in_segment > 1:
                rise_slope = (segment[peak_idx_in_segment] - segment[0]) / peak_idx_in_segment
            else:
                rise_slope = 0

            if len(segment) - peak_idx_in_segment > 1:
                fall_slope = (segment[peak_idx_in_segment] - segment[-1]) / (len(segment) - peak_idx_in_segment)
            else:
                fall_slope = 0

            area = np.trapz(np.abs(segment), dx=1/self.fs)

            features.append([amp, rms, kurtosis, rise_slope, fall_slope, area])

        return np.array(features)

# ==================== 第二部分：评估器（带排序功能） ====================

class SpikeEvaluator:
    def __init__(self, fs=178):
        self.fs = fs
        self.detector = SpikeDetector(fs=fs)

    def _ensure_1d(self, signal):
        """确保信号是1维数组"""
        signal = np.asarray(signal)
        if signal.ndim > 1:
            signal = signal.flatten()
        return signal

    def evaluate_single_pair(self, real_signal, gen_signal, idx=None):
        """评估一对信号，返回完整指标"""
        real_signal = self._ensure_1d(real_signal)
        gen_signal = self._ensure_1d(gen_signal)

        assert len(real_signal) == len(gen_signal) == 178, "信号长度必须为178"

        metrics = {}
        if idx is not None:
            metrics['index'] = idx

        # 1. 棘波存在性
        has_spike_real = self.detector.has_spike(real_signal)
        has_spike_gen = self.detector.has_spike(gen_signal)
        metrics['has_spike_real'] = int(has_spike_real)
        metrics['has_spike_gen'] = int(has_spike_gen)
        metrics['existence_match'] = 1.0 if has_spike_real == has_spike_gen else 0.0

        # 2. 棘波数量
        peaks_real, _ = self.detector.detect(real_signal)
        peaks_gen, _ = self.detector.detect(gen_signal)
        metrics['spike_count_real'] = len(peaks_real)
        metrics['spike_count_gen'] = len(peaks_gen)

        if len(peaks_real) > 0 or len(peaks_gen) > 0:
            metrics['density_diff'] = abs(len(peaks_real) - len(peaks_gen)) / max(1, max(len(peaks_real), len(peaks_gen)))
        else:
            metrics['density_diff'] = 0.0

        # 3. 形态特征
        if has_spike_real and has_spike_gen:
            feat_real = self.detector.get_spike_features(real_signal)
            feat_gen = self.detector.get_spike_features(gen_signal)

            if len(feat_real) > 0 and len(feat_gen) > 0:
                wasserstein_dists = []
                js_dists = []

                for dim in range(feat_real.shape[1]):
                    if len(feat_real) < 2 or len(feat_gen) < 2:
                        diff = np.abs(np.mean(feat_real[:, dim]) - np.mean(feat_gen[:, dim]))
                        std_val = np.std(feat_real[:, dim]) + 1e-9
                        wasserstein_dists.append(diff / std_val)
                    else:
                        dist = wasserstein_distance(feat_real[:, dim], feat_gen[:, dim])
                        max_val = max(np.max(np.abs(feat_real[:, dim])), np.max(np.abs(feat_gen[:, dim]))) + 1e-9
                        wasserstein_dists.append(dist / max_val)

                    all_vals = np.concatenate([feat_real[:, dim], feat_gen[:, dim]])
                    bins = np.histogram_bin_edges(all_vals, bins='auto')
                    hist_real, _ = np.histogram(feat_real[:, dim], bins=bins, density=True)
                    hist_gen, _ = np.histogram(feat_gen[:, dim], bins=bins, density=True)
                    hist_real += 1e-10
                    hist_gen += 1e-10
                    hist_real /= np.sum(hist_real)
                    hist_gen /= np.sum(hist_gen)
                    js_dists.append(jensenshannon(hist_real, hist_gen))

                metrics['morphology_distance'] = np.mean(wasserstein_dists)
                metrics['morphology_js'] = np.mean(js_dists)
            else:
                metrics['morphology_distance'] = 1.0
                metrics['morphology_js'] = 1.0
        else:
            metrics['morphology_distance'] = 1.0 if has_spike_real != has_spike_gen else 0.5
            metrics['morphology_js'] = 1.0 if has_spike_real != has_spike_gen else 0.5

        # 4. 频谱相似度
        fft_real = np.abs(rfft(real_signal))
        fft_gen = np.abs(rfft(gen_signal))
        freqs = rfftfreq(len(real_signal), 1/self.fs)
        idx_1_30 = np.where((freqs >= 1) & (freqs <= 30))[0]

        psd_real = fft_real[idx_1_30] ** 2
        psd_gen = fft_gen[idx_1_30] ** 2
        psd_real = psd_real / (np.sum(psd_real) + 1e-10)
        psd_gen = psd_gen / (np.sum(psd_gen) + 1e-10)

        metrics['spectral_cosine'] = np.dot(psd_real, psd_gen) / (np.linalg.norm(psd_real) * np.linalg.norm(psd_gen) + 1e-10)

        kl_real_gen = entropy(psd_real + 1e-10, psd_gen + 1e-10)
        kl_gen_real = entropy(psd_gen + 1e-10, psd_real + 1e-10)
        metrics['spectral_kl'] = (kl_real_gen + kl_gen_real) / 2

        # 5. 计算单个样本的综合得分
        metrics['single_score'] = self._compute_single_score(metrics)

        return metrics

    def _compute_single_score(self, metrics):
        """计算单个样本的综合得分"""
        weights = {
            'existence_match': 0.25,
            'density_diff': 0.15,
            'morphology_distance': 0.20,
            'morphology_js': 0.15,
            'spectral_cosine': 0.25
        }

        score = 0
        for metric, weight in weights.items():
            if metric in metrics:
                value = metrics[metric]
                if metric in ['existence_match', 'spectral_cosine']:
                    score += weight * value
                elif metric in ['density_diff', 'morphology_distance', 'morphology_js']:
                    score += weight * (1 - min(value, 1.0))

        return max(0, min(1, score))

    def evaluate_batch_with_ranking(self, real_signals, gen_signals, top_k=20):
        """批量评估并排序，返回Top-K样本的索引"""
        assert real_signals.shape == gen_signals.shape, "形状不匹配"
        assert real_signals.shape[1] == 178, "序列长度必须为178"

        all_metrics = []
        for i in range(len(real_signals)):
            metrics = self.evaluate_single_pair(real_signals[i], gen_signals[i], idx=i)
            all_metrics.append(metrics)

        # 按综合得分排序（从高到低）
        sorted_indices = np.argsort([m['single_score'] for m in all_metrics])[::-1]

        # 获取Top-K
        top_k = min(top_k, len(sorted_indices))
        top_indices = sorted_indices[:top_k]
        top_metrics = [all_metrics[i] for i in top_indices]

        # 汇总统计 - 只针对Top-K样本
        summary = {}
        for key in top_metrics[0].keys():
            if key not in ['index', 'has_spike_real', 'has_spike_gen', 'single_score']:
                values = [m[key] for m in top_metrics if not np.isnan(m[key])]
                if len(values) > 0:
                    summary[key] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values)
                    }

        # 添加得分统计
        scores = [m['single_score'] for m in top_metrics]
        summary['single_score'] = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores)
        }

        return summary, all_metrics, top_indices, top_metrics

# ==================== 第三部分：可视化（只显示Top-K） ====================

def visualize_top_samples(real_signals, gen_signals, top_indices, top_metrics, save_dir='./results'):
    """可视化Top-K表现最好的样本"""
    os.makedirs(save_dir, exist_ok=True)

    # 1. 可视化Top-K样本
    print(f"\n可视化 Top-{len(top_indices)} 表现最好的样本:")
    for rank, (idx, metrics) in enumerate(zip(top_indices, top_metrics), 1):
        visualize_single_comparison(
            real_signals[idx],
            gen_signals[idx],
            metrics,
            title=f"Top #{rank} - Sample {idx} (Score: {metrics['single_score']:.4f})",
            filename=f"top_{rank}_sample_{idx}",
            save_dir=save_dir
        )

    # 2. 创建汇总图
    create_summary_figure(real_signals, gen_signals, top_indices, top_metrics, save_dir)

def visualize_single_comparison(real_signal, gen_signal, metrics, title, filename, save_dir):
    """可视化单个样本对比（增强版）"""
    # 确保数据是1D
    real_signal = np.asarray(real_signal).flatten()
    gen_signal = np.asarray(gen_signal).flatten()

    fig, axes = plt.subplots(3, 2, figsize=(16, 10))

    # 1. 信号对比（左上）
    ax1 = axes[0, 0]
    time = np.arange(178) / 178 * 1000

    ax1.plot(time, real_signal, 'b-', label='Real EEG', alpha=0.7, linewidth=1.5)
    ax1.plot(time, gen_signal, 'r-', label='Generated EEG', alpha=0.7, linewidth=1.5)

    detector = SpikeDetector(fs=178)
    peaks_real, _ = detector.detect(real_signal)
    peaks_gen, _ = detector.detect(gen_signal)

    if len(peaks_real) > 0:
        ax1.scatter(time[peaks_real], real_signal[peaks_real],
                   color='blue', s=100, marker='^', edgecolors='k', zorder=5,
                   label=f'Real Spikes ({len(peaks_real)})')
    if len(peaks_gen) > 0:
        ax1.scatter(time[peaks_gen], gen_signal[peaks_gen],
                   color='red', s=100, marker='v', edgecolors='k', zorder=5,
                   label=f'Gen Spikes ({len(peaks_gen)})')

    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('Amplitude (μV)')
    ax1.set_title('Signal Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 频谱对比（右上）
    ax2 = axes[0, 1]
    freqs = rfftfreq(178, 1/178)
    fft_real = np.abs(rfft(real_signal))
    fft_gen = np.abs(rfft(gen_signal))

    ax2.plot(freqs[1:31], fft_real[1:31], 'b-', label='Real', alpha=0.7, linewidth=1.5)
    ax2.plot(freqs[1:31], fft_gen[1:31], 'r-', label='Generated', alpha=0.7, linewidth=1.5)
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Magnitude')
    ax2.set_title('Power Spectrum (1-30 Hz)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. NEO能量对比（左中）
    ax3 = axes[1, 0]
    neo_real = detector._compute_neo(detector._filter(real_signal))
    neo_gen = detector._compute_neo(detector._filter(gen_signal))

    ax3.plot(time, neo_real, 'b-', label='Real NEO', alpha=0.7, linewidth=1.5)
    ax3.plot(time, neo_gen, 'r-', label='Gen NEO', alpha=0.7, linewidth=1.5)
    ax3.set_xlabel('Time (ms)')
    ax3.set_ylabel('NEO Energy')
    ax3.set_title('NEO Energy Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. 棘波形态细节（右中）- 如果有棘波
    ax4 = axes[1, 1]
    if len(peaks_real) > 0 and len(peaks_gen) > 0:
        # 取第一个棘波附近的片段
        peak_real = peaks_real[0]
        peak_gen = peaks_gen[0]
        half_window = 20

        start_real = max(0, peak_real - half_window)
        end_real = min(len(real_signal), peak_real + half_window)
        start_gen = max(0, peak_gen - half_window)
        end_gen = min(len(gen_signal), peak_gen + half_window)

        seg_real = real_signal[start_real:end_real]
        seg_gen = gen_signal[start_gen:end_gen]
        # Clipping near an epoch boundary can give the two segments different lengths.
        ax4.plot(np.arange(len(seg_real)) / 178 * 1000, seg_real, 'b-', label='Real Spike', linewidth=2)
        ax4.plot(np.arange(len(seg_gen)) / 178 * 1000, seg_gen, 'r-', label='Gen Spike', linewidth=2)
        ax4.set_xlabel('Time (ms)')
        ax4.set_ylabel('Amplitude (μV)')
        ax4.set_title('Spike Morphology Detail')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'No spikes detected in one or both signals',
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Spike Morphology Detail')

    # 5. 指标展示（下方）
    ax5 = axes[2, 0]
    ax5.axis('off')
    ax6 = axes[2, 1]
    ax6.axis('off')

    # 在左下方显示指标
    text_left = "=== Evaluation Metrics ===\n"
    text_left += f"Score: {metrics['single_score']:.4f}\n"
    text_left += "-" * 30 + "\n"
    text_left += f"Existence Match: {metrics['existence_match']:.3f}\n"
    text_left += f"Spike Count (Real/Gen): {metrics['spike_count_real']}/{metrics['spike_count_gen']}\n"
    text_left += f"Density Diff: {metrics['density_diff']:.3f}\n"

    ax5.text(0.1, 0.9, text_left, transform=ax5.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    # 在右下方显示指标
    text_right = "=== Morphology & Spectrum ===\n"
    text_right += f"Morphology Distance: {metrics['morphology_distance']:.3f}\n"
    text_right += f"Morphology JS: {metrics['morphology_js']:.3f}\n"
    text_right += f"Spectral Cosine: {metrics['spectral_cosine']:.3f}\n"
    text_right += f"Spectral KL: {metrics['spectral_kl']:.3f}\n"

    ax6.text(0.1, 0.9, text_right, transform=ax6.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{filename}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 已保存: {filename}.png")

def create_summary_figure(real_signals, gen_signals, top_indices, top_metrics, save_dir):
    """创建Top-K的汇总图"""
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))

    # 上半部分：Top-K样本的得分
    ax1 = axes[0]
    top_scores = [m['single_score'] for m in top_metrics]

    # 条形图
    x_pos = np.arange(len(top_scores))
    colors = plt.cm.Greens(np.linspace(0.4, 0.9, len(top_scores)))
    bars = ax1.bar(x_pos, top_scores, color=colors, edgecolor='darkgreen', linewidth=1.5)

    # 添加得分标签
    for i, (bar, score) in enumerate(zip(bars, top_scores)):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontsize=9, rotation=45)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f'#{i+1}\n(Sample {idx})' for i, idx in enumerate(top_indices)], fontsize=9)
    ax1.set_ylabel('Overall Score')
    ax1.set_title(f'Top-{len(top_scores)} Samples Scores')
    ax1.set_ylim([0, 1.05])
    ax1.grid(True, alpha=0.3, axis='y')

    # 添加平均线
    mean_score = np.mean(top_scores)
    ax1.axhline(mean_score, color='red', linestyle='--', linewidth=2,
                label=f'Mean: {mean_score:.4f}')
    ax1.legend()

    # 下半部分：得分分布直方图
    ax2 = axes[1]

    # 从top_metrics中提取所有得分
    all_scores = [m['single_score'] for m in top_metrics]

    ax2.hist(all_scores, bins=10, alpha=0.7, color='steelblue', edgecolor='black')
    ax2.axvline(np.mean(all_scores), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(all_scores):.3f}')
    ax2.axvline(np.min(all_scores), color='orange', linestyle=':', linewidth=2,
                label=f'Min: {np.min(all_scores):.3f}')
    ax2.axvline(np.max(all_scores), color='green', linestyle=':', linewidth=2,
                label=f'Max: {np.max(all_scores):.3f}')

    ax2.set_xlabel('Overall Score')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Score Distribution of Top Samples')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/summary_top_samples.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 已保存: summary_top_samples.png")

# ==================== 第四部分：主评估脚本（只评估Top-20） ====================

def load_signals(path):
    data = np.load(path)
    if data.ndim == 3 and data.shape[1:] in ((1, 178), (178, 1)):
        data = data.reshape(len(data), 178)
    if data.ndim != 2 or data.shape[1] != 178 or not len(data):
        raise ValueError(f"{path}: expected nonempty [N,178], [N,178,1] or [N,1,178]")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("real", type=Path, help="Normalized real Epilepsy waveforms")
    parser.add_argument("generated", type=Path, help="Generated Epilepsy waveforms in matching row order")
    parser.add_argument("--output", type=Path, required=True, help="New directory for metrics, report and figures")
    args = parser.parse_args()
    real_data, gen_data = load_signals(args.real), load_signals(args.generated)
    save_dir = args.output
    save_dir.mkdir(parents=True, exist_ok=False)

    # 确保样本数一致
    n_samples = min(len(real_data), len(gen_data))
    if len(real_data) != len(gen_data):
        print(f"    ⚠ 样本数不一致: 原始={len(real_data)}, 生成={len(gen_data)}")
        print(f"    将使用前 {n_samples} 个样本")
        real_data = real_data[:n_samples]
        gen_data = gen_data[:n_samples]

    print(f"    ✓ 最终评估样本数: {n_samples}")
    print(f"    ✓ 信号长度: {real_data.shape[1]}")

    # 3. 执行评估（只排序和提取Top-20）
    print("\n[3] 执行评估并排序...")
    evaluator = SpikeEvaluator(fs=178)

    # 固定Top-20
    top_k = min(20, n_samples)
    print(f"    ✓ 将挑选 Top-{top_k} 表现最好的样本进行可视化")

    summary, all_metrics, top_indices, top_metrics = \
        evaluator.evaluate_batch_with_ranking(real_data, gen_data, top_k=top_k)

    # 4. 展示汇总结果（只针对Top-20）
    print("\n[4] 评估汇总 (Top-20 样本):")
    print("-" * 70)
    for key, stats in summary.items():
        if key != 'single_score':
            print(f"{key:25s}: Mean={stats['mean']:.4f} ± {stats['std']:.4f}  "
                  f"[{stats['min']:.4f}, {stats['max']:.4f}]")
    print("-" * 70)
    print(f"综合得分 (Top-20): Mean={summary['single_score']['mean']:.4f} ± {summary['single_score']['std']:.4f}")
    print(f"最佳样本得分: {summary['single_score']['max']:.4f}")
    print(f"最差样本得分 (Top-20中): {summary['single_score']['min']:.4f}")
    print("-" * 70)

    # 评级
    overall_score = summary['single_score']['mean']
    if overall_score >= 0.85:
        grade = "优秀 (Excellent) ✓"
    elif overall_score >= 0.70:
        grade = "良好 (Good)"
    elif overall_score >= 0.50:
        grade = "一般 (Fair)"
    else:
        grade = "较差 (Poor) ✗"
    print(f"总体评级: {grade}")

    # 5. 显示Top-K信息
    print(f"\n[5] Top-{top_k} 表现最好的样本索引: {top_indices.tolist()}")
    print(f"    得分范围: {top_metrics[0]['single_score']:.4f} ~ {top_metrics[-1]['single_score']:.4f}")

    # 6. 保存结果
    print("\n[6] 保存结果...")
    # 保存数值结果
    results = {
        'summary': summary,
        'overall_score': overall_score,
        'grade': grade,
        'n_samples': n_samples,
        'top_k': top_k,
        'top_indices': top_indices.tolist(),
        'top_scores': [m['single_score'] for m in top_metrics],
        'all_metrics': all_metrics
    }
    np.save(f'{save_dir}/evaluation_results.npy', results)

    # 保存文本报告
    with open(f'{save_dir}/evaluation_report.txt', 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("EEG生成质量评估报告（Top-20最优样本）\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"数据样本数: {n_samples}\n")
        f.write(f"信号长度: {real_data.shape[1]}\n")
        f.write(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("评估指标汇总 (Top-20):\n")
        f.write("-" * 70 + "\n")
        for key, stats in summary.items():
            if key != 'single_score':
                f.write(f"{key:25s}: Mean={stats['mean']:.4f} ± {stats['std']:.4f}\n")
        f.write("-" * 70 + "\n")
        f.write(f"综合得分: {overall_score:.4f} / 1.000\n")
        f.write(f"总体评级: {grade}\n\n")

        f.write(f"Top-{top_k} 最佳样本:\n")
        for rank, (idx, score) in enumerate(zip(top_indices, [m['single_score'] for m in top_metrics]), 1):
            f.write(f"  #{rank}: Sample {idx}, Score={score:.4f}\n")
        f.write("=" * 70 + "\n")

    print(f"    ✓ 结果已保存到 {save_dir}/")

    # 7. 可视化Top-K
    print(f"\n[7] 生成可视化（Top-{top_k} 最优样本）...")
    visualize_top_samples(
        real_data, gen_data,
        top_indices, top_metrics,
        save_dir
    )

    print("\n" + "=" * 70)
    print("评估完成！")
    print(f"结果保存在: {os.path.abspath(save_dir)}/")
    print("=" * 70)

    return results

# ==================== 主程序入口 ====================

if __name__ == "__main__":
    main()
