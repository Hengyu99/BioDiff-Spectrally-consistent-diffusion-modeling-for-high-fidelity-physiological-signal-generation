import os
import numpy as np
import pandas as pd
import pywt
import wfdb
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader

def denoise(data):
    """小波去噪预处理"""
    coeffs = pywt.wavedec(data=data, wavelet='db5', level=9)
    cA9, cD9, cD8, cD7, cD6, cD5, cD4, cD3, cD2, cD1 = coeffs
    threshold = (np.median(np.abs(cD1)) / 0.6745) * (np.sqrt(2 * np.log(len(cD1))))
    cD1.fill(0)
    cD2.fill(0)
    for i in range(1, len(coeffs)-2):
        coeffs[i] = pywt.threshold(coeffs[i], threshold)
    return pywt.waverec(coeffs=coeffs, wavelet='db5')

def load_ecg_data(data_path, test_ratio=0.2):
    """加载MIT-BIH心电数据并进行预处理（AAMI标准分类）"""
    # AAMI标准分类组别
    aami_classes = ['N', 'S', 'V', 'F', 'Q']
    # MIT-BIH符号到AAMI类别的映射字典（根据最新表格修正）
    symbol_to_aami = {
        # N组: N, L, R, e, j
        'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
        # SVEB组: A, a, S, x
        'A': 'S', 'a': 'S', 'x': 'S', 'j': 'S',
        # VEB组: V, E, l
        'V': 'V', 'E': 'V', '!': 'V',
        # F组: F, f
        'F': 'F', 
        # Q组: Q
        'Q': 'Q', 'f': 'Q'
    }
    
    record_numbers = ['100', '101', '103', '105', '106', '107', '108', '109', 
                     '111', '112', '113', '114', '115', '116', '117', '119', 
                     '121', '122', '123', '124', '200', '201', '202', '203', 
                     '205', '208', '210', '212', '213', '214', '215', '217', 
                     '219', '220', '221', '222', '223', '228', '230', '231', 
                     '232', '233', '234']
    
    X_data, Y_data = [], []
    
    for num in record_numbers:
        # 读取心电数据
        record = wfdb.rdrecord(f'{data_path}/{num}', channel_names=['MLII'])
        raw_data = record.p_signal.flatten()
        denoised_data = denoise(raw_data)
        
        # 读取标注
        annotation = wfdb.rdann(f'{data_path}/{num}', 'atr')
        r_locations = annotation.sample
        r_classes = annotation.symbol
        
        # 提取有效心跳片段
        start, end = 10, 5
        for i in range(start, len(r_classes)-end):
            symbol = r_classes[i].strip().upper()  # 清理符号并统一为大写
            aami_group = symbol_to_aami.get(symbol, None)
            
            if aami_group and aami_group in aami_classes:
                label = aami_classes.index(aami_group)
                segment = denoised_data[r_locations[i]-100 : r_locations[i]+200]
                X_data.append(segment)
                Y_data.append(label)
    
    # 转换为numpy数组并打乱
    X = np.array(X_data).reshape(-1, 300)
    Y = np.array(Y_data)
    indices = np.random.permutation(len(X))
    X, Y = X[indices], Y[indices]
    
    return X, Y

# ==================== 数据集保存和切分方式 (来自第一个代码) ====================
def prepare_datasets(X, Y, output_dir, percs=[1, 5, 10]):
    """准备训练集、验证集、测试集，并保存为.pt文件"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 数据标准化
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X.reshape(-1, 300)).reshape(-1, 1, 300)
    
    # 划分训练集、验证集、测试集 (80/10/10)
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42)
    
    # 保存完整数据集
    def save_as_pt(X_data, Y_data, filename):
        torch.save({
            'samples': torch.from_numpy(X_data).float(),
            'labels': torch.from_numpy(Y_data).long()
        }, os.path.join(output_dir, filename))
    
    save_as_pt(X_train, Y_train, "train_100perc.pt")
    save_as_pt(X_val, Y_val, "val_100perc.pt")
    save_as_pt(X_test, Y_test, "test_100perc.pt")
    
    # 保存不同比例的子训练集
    for perc in percs:
        num_samples = int(len(X_train) * perc / 100)
        indices = np.random.permutation(len(X_train))[:num_samples]
        save_as_pt(X_train[indices], Y_train[indices], f"train_{perc}perc.pt")
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 1. 加载和预处理心电数据
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="mit-bih-arrhythmia-database-1.0.0")
    parser.add_argument("--output", default="../../data/ECG")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)
    MITBIH_PATH = args.input
    OUTPUT_DIR = args.output
    
    X, Y = load_ecg_data(MITBIH_PATH)
    
    # 2. 准备并保存数据集
    X_train, Y_train, X_val, Y_val, X_test, Y_test = prepare_datasets(X, Y, OUTPUT_DIR)