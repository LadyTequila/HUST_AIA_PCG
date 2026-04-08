import librosa
import matplotlib.pyplot as plt
from scipy import signal
import numpy as np
import os
import shutil
from extract_bispectrum2 import GasfFeatureExtractor, plot_gasf

def plot_signal(audio_data, title=None):
    plt.figure(figsize=(12, 3.5), dpi=300)
    plt.plot(audio_data, linewidth=1)
    plt.title(title, fontsize=16)
    plt.tick_params(labelsize=12)
    plt.grid()
    plt.show()

def band_pass_filter(original_signal, order, fc1, fc2, fs):
    '''
    中值滤波器
    :param original_signal: 音频数据
    :param order: 滤波器阶数
    :param fc1: 截止频率
    :param fc2: 截止频率
    :param fs: 音频采样率
    :return: 滤波后的音频数据
    '''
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
    return down_sample_audio_data, fs

def save_gasf_image(gasf_matrix, save_path):
    """保存GASF特征图为图像文件"""
    plt.figure(figsize=(4, 4), dpi=300)
    plt.imshow(gasf_matrix[:, :, 0], cmap='jet', origin='lower')
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()

def main():
    # 配置参数
    database_path = 'databases/database1'
    output_dir = 'gasf_images'
    classes = ['AS', 'MR', 'MS', 'MVP', 'N']
    samples_per_class = 10
    
    # 创建输出目录
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    # 为每个类别创建子目录
    for cls in classes:
        os.makedirs(os.path.join(output_dir, cls))
    
    # 创建GASF特征提取器
    gasf_extractor = GasfFeatureExtractor(max_len=256)
    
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
            
            try:
                # 处理音频
                processed_audio, orig_fs = process_audio(audio_path)
                
                # 提取GASF特征
                gasf_matrix = gasf_extractor.extract_gasf(audio_path, sr=1000)
                gasf_matrix = gasf_matrix.reshape((256, 256, 1))
                
                # 保存特征图
                save_path = os.path.join(output_dir, cls, f"{os.path.splitext(audio_file)[0]}.png")
                save_gasf_image(gasf_matrix, save_path)
                
                print(f"  Saved {i+1}/{len(audio_files[:samples_per_class])}: {audio_file}")
                
                # 为第一个样本显示信号和特征图
                if i == 0:
                    plot_signal(processed_audio, title=f'Processed Audio: {cls}')
                    plot_gasf(gasf_matrix)
                    
            except Exception as e:
                print(f"Error processing {audio_file}: {str(e)}")
    
    print(f"\nAll GASF images saved to: {output_dir}")

if __name__ == "__main__":
    main()