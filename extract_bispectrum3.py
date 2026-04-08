import numpy as np
import os
import librosa
from scipy.signal import stft
from scipy.stats import entropy
import cv2
from scipy.signal import wiener

def denoise_signal(signal):
    return wiener(signal)

def generate_tfem(signal, fs=1000, nperseg=256, noverlap=192, win_size=5, stride=3, target_size=(256, 256)):
    """
    生成时频熵图(TFEM)特征
    参数:
        signal: 心音信号(1D数组)
        fs: 采样率(Hz)
        nperseg: STFT分段长度
        noverlap: STFT重叠长度
        win_size: 熵计算窗口大小(时间帧数)
        stride: 熵计算滑动步长
        target_size: 输出图像尺寸
    返回:
        tfem: 时频熵图(2D数组)
    """
    # 1. 短时傅里叶变换
    f, t, Zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
    
    # 2. 计算时频矩阵能量 (避免负值)
    power = np.abs(Zxx)**2 + 1e-10
    
    # 3. 滑动窗计算信息熵
    n_freq, n_time = power.shape
    n_windows = (n_time - win_size) // stride + 1
    tfem = np.zeros((n_freq, n_windows))
    
    for i in range(n_windows):
        start = i * stride
        end = start + win_size
        
        # 对每个频率带计算时间窗内的信息熵
        for j in range(n_freq):
            window = power[j, start:end]
            window_norm = window / (window.sum() + 1e-10)  # 归一化
            tfem[j, i] = entropy(window_norm)
    
    # 4. 归一化和缩放
    tfem = (tfem - tfem.min()) / (tfem.max() - tfem.min() + 1e-10)
    tfem = (tfem * 255).astype(np.uint8)  # 转换为0-255灰度图
    
    # 5. 调整尺寸匹配目标大小
    tfem_resized = cv2.resize(tfem, target_size, interpolation=cv2.INTER_AREA)
    
    return tfem_resized

def get_tfem_features(file_folder, class_list, data_num=2000):
    """
    批量生成时频熵图特征
    参数:
        file_folder: 心音文件目录
        class_list: 类别列表
        data_num: 每类最大样本数
    返回:
        tfem_dataset: 时频熵图数据集(4D数组)
    """
    tfem_dataset = np.zeros((1, 256, 256, 1))
    
    for class_nam in class_list:
        path = os.path.join(file_folder, class_nam)
        all_files = [f for f in os.listdir(path) if f.endswith('.wav')][:data_num]
        
        for i, name in enumerate(all_files):
            file_path = os.path.join(path, name)
            
            try:
                # 加载心音信号
                sig, sr = librosa.load(file_path, sr=1000)
                sig = denoise_signal(sig)
                # 生成时频熵图
                tfem = generate_tfem(sig)
                
                # 重塑为模型输入格式
                tfem = tfem.reshape((256, 256, 1))
                tfem_dataset = np.vstack((tfem_dataset, np.array([tfem])))
                
                print(f"{class_nam} TFEM num: {i+1}/{len(all_files)}")
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
    
    # 移除初始化用的第一个元素
    tfem_dataset = np.delete(tfem_dataset, 0, 0)
    return tfem_dataset

import matplotlib.pyplot as plt
# 可视化函数
def plot_tfem(tfem_matrix, title="Time-Frequency Entropy Map"):
    """
    可视化时频熵图
    参数:
        tfem_matrix: 时频熵矩阵(2D)
        title: 图像标题
    """
    plt.figure(figsize=(8, 6), dpi=100)
    plt.imshow(tfem_matrix, cmap='viridis', aspect='auto', origin='lower')
    plt.colorbar(label='Entropy Value')
    plt.title(title)
    plt.xlabel('Time Window Index')
    plt.ylabel('Frequency Bin')
    plt.tight_layout()
    plt.show()

# 示例使用
if __name__ == "__main__":
    # 示例参数 - 实际使用时替换为您的数据路径
    file_folder = '../../project/databases/database_1000'
    class_name = ['N', 'AS', 'MS', 'MR', 'MVP']
    
    # 生成时频熵图特征
    tfem_dataset = get_tfem_features(file_folder, class_name, data_num=10)
    
    # 可视化第一个样本
    if len(tfem_dataset) > 0:
        plot_tfem(tfem_dataset[0].squeeze(), "Sample TFEM Visualization")
        print(f"TFEM dataset shape: {tfem_dataset.shape}")