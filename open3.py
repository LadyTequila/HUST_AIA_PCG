import librosa
import matplotlib.pyplot as plt
from scipy import signal
import numpy as np
import os
import shutil
import cv2
from scipy.stats import entropy
from scipy.signal import stft
import time

def plot_signal(audio_data, title=None):
    """绘制音频信号波形"""
    plt.figure(figsize=(12, 3.5), dpi=300)
    plt.plot(audio_data, linewidth=1)
    plt.title(title, fontsize=16)
    plt.tick_params(labelsize=12)
    plt.grid()
    plt.show()

def band_pass_filter(original_signal, order, fc1, fc2, fs):
    '''带通滤波器'''
    b, a = signal.butter(N=order, Wn=[2*fc1/fs, 2*fc2/fs], btype='bandpass')
    new_signal = signal.lfilter(b, a, original_signal)
    return new_signal

def process_audio(audio_path, target_sr=1000):
    """处理音频文件：加载、滤波、下采样"""
    audio_data, fs = librosa.load(audio_path, sr=None)
    audio_data = band_pass_filter(audio_data, 2, 25, 400, fs)
    
    # 下采样
    import samplerate
    down_sample_audio_data = samplerate.resample(audio_data.T, target_sr / fs, converter_type='sinc_best').T
    return down_sample_audio_data, target_sr

def generate_tfem(signal, fs=1000, nperseg=256, noverlap=192, win_size=5, stride=3, target_size=(256, 256)):
    """
    生成时频熵图(TFEM)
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

def save_tfem_image(tfem_matrix, save_path, cmap='viridis'):
    """保存时频熵图为图像文件"""
    plt.figure(figsize=(4, 4), dpi=300)
    plt.imshow(tfem_matrix, cmap=cmap, aspect='auto', origin='lower')
    plt.axis('off')  # 关闭坐标轴
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()

def plot_tfem(tfem_matrix, title="Time-Frequency Entropy Map", cmap='viridis'):
    """可视化时频熵图"""
    plt.figure(figsize=(8, 6), dpi=100)
    plt.imshow(tfem_matrix, cmap=cmap, aspect='auto', origin='lower')
    plt.colorbar(label='Entropy Value')
    plt.title(title)
    plt.xlabel('Time Window Index')
    plt.ylabel('Frequency Bin')
    plt.tight_layout()
    plt.show()

def main():
    # 配置参数
    database_path = 'databases/database1'
    output_dir = 'tfem_images'
    classes = ['AS', 'MR', 'MS', 'MVP', 'N']
    samples_per_class = 10
    cmap = 'viridis'  # 使用的颜色映射：'viridis', 'plasma', 'inferno', 'magma', 'cividis'
    
    # 创建输出目录
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    # 为每个类别创建子目录
    for cls in classes:
        os.makedirs(os.path.join(output_dir, cls))
    
    # 处理每个类别的样本
    for cls in classes:
        print(f"\nProcessing class: {cls}")
        class_path = os.path.join(database_path, cls)
        
        # 获取类别下所有音频文件
        audio_files = [f for f in os.listdir(class_path) 
                      if f.endswith('.wav') or f.endswith('.mp3')]
        
        # 随机选择样本（如果文件数多于所需样本数）
        if len(audio_files) > samples_per_class:
            import random
            audio_files = random.sample(audio_files, samples_per_class)
        
        # 处理每个音频文件
        for i, audio_file in enumerate(audio_files[:samples_per_class]):
            audio_path = os.path.join(class_path, audio_file)
            save_path = os.path.join(output_dir, cls, os.path.splitext(audio_file)[0] + '.png')
            
            try:
                start_time = time.time()
                
                # 处理音频
                processed_audio, fs = process_audio(audio_path)
                
                # 生成时频熵图
                tfem = generate_tfem(processed_audio, fs=fs)
                
                # 保存图像
                save_tfem_image(tfem, save_path, cmap=cmap)
                
                process_time = time.time() - start_time
                print(f"  Saved {i+1}/{len(audio_files[:samples_per_class])}: {audio_file} "
                      f"({process_time:.2f} seconds)")
                
                # 为第一个样本显示信号和特征图
                if i == 0:
                    plot_signal(processed_audio, title=f'Processed Audio: {cls}')
                    plot_tfem(tfem, title=f'TFEM for {cls} ({audio_file})', cmap=cmap)
                    
            except Exception as e:
                print(f"Error processing {audio_file}: {str(e)}")
    
    print(f"\nAll TFEM images saved to: {output_dir}")
    print(f"Total images generated: {len(classes) * samples_per_class}")

if __name__ == "__main__":
    main()