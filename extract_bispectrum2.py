import os
import numpy as np
import librosa
from sklearn.preprocessing import MinMaxScaler
from scipy.signal import wiener

def denoise_signal(signal):
    return wiener(signal)

class GasfFeatureExtractor:
    def __init__(self, max_len=256, feature_range=(-1, 1)):
        """
        初始化GASF特征提取器
        
        参数:
            max_len: 音频截取/填充后的长度
            feature_range: 缩放特征的范围
        """
        self.max_len = max_len
        self.feature_range = feature_range
        self.scaler = MinMaxScaler(feature_range=feature_range)
    
    def __process_audio(self, audio):
        """处理音频信号：截取或填充到固定长度"""
        if len(audio) > self.max_len:
            return audio[:self.max_len]
        elif len(audio) < self.max_len:
            return np.pad(audio, (0, self.max_len - len(audio)), 'constant')
        return audio
    
    def __compute_gasf(self, s):
        """计算GASF矩阵"""
        s_scaled = self.scaler.fit_transform(s.reshape(-1, 1)).flatten()
        s_cos = s_scaled
        s_sin = np.sqrt(np.clip(1 - s_cos**2, 0, 1))
        return np.outer(s_cos, s_cos) - np.outer(s_sin, s_sin)
    
    def extract_gasf(self, file_path, sr=1000):
        """
        从音频文件中提取GASF特征
        
        参数:
            file_path: 音频文件路径
            sr: 采样率
            
        返回:
            gasf_matrix: GASF特征矩阵 (max_len, max_len)
        """
        # 加载音频文件
        sig, _ = librosa.load(file_path, sr=sr)
        sig = denoise_signal(sig)
        # 预处理音频
        processed_sig = self.__process_audio(sig)
        
        # 计算GASF
        gasf_matrix = self.__compute_gasf(processed_sig)
        
        # 归一化到0-255范围
        gasf_matrix = 255 * (gasf_matrix - np.min(gasf_matrix)) / (
            np.max(gasf_matrix) - np.min(gasf_matrix) + 1e-8)
        
        return gasf_matrix

def get_all_filenames(file_dir):
    """获取目录下所有文件名"""
    return [f for f in os.listdir(file_dir) if os.path.isfile(os.path.join(file_dir, f))]

def get_gasf_dataset(file_folder, class_list, data_num=2000, max_len=256):
    """
    生成GASF特征数据集
    
    参数:
        file_folder: 根目录
        class_list: 类别列表
        data_num: 每类样本数
        max_len: 音频最大长度
        
    返回:
        dataset: GASF特征数据集 (n_samples, max_len, max_len, 1)
    """
    extractor = GasfFeatureExtractor(max_len=max_len)
    dataset = np.zeros((1, max_len, max_len, 1))
    
    for class_name in class_list:
        class_path = os.path.join(file_folder, class_name)
        if not os.path.isdir(class_path):
            continue
            
        all_files = get_all_filenames(class_path)
        print(f"Processing class: {class_name} ({len(all_files)} files)")
        
        for i, file_name in enumerate(all_files[:data_num]):
            file_path = os.path.join(class_path, file_name)
            
            try:
                gasf_matrix = extractor.extract_gasf(file_path)
                gasf_matrix = gasf_matrix.reshape((max_len, max_len, 1))
                dataset = np.vstack((dataset, [gasf_matrix]))
                
                if (i + 1) % 100 == 0:
                    print(f"Processed {i+1}/{min(len(all_files), data_num)} files")
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
    
    # 移除初始化的第一个空样本
    dataset = dataset[1:]
    print(f"Dataset shape: {dataset.shape}")
    return dataset

def plot_gasf(gasf_matrix):
    """可视化GASF矩阵"""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(4, 4), dpi=300)
    plt.imshow(gasf_matrix[:, :, 0], cmap='jet', origin='lower')
    plt.axis('off')
    plt.colorbar()
    plt.title('GASF Representation')
    plt.show()

# 使用示例
if __name__ == "__main__":
    # 配置参数
    file_folder = '../../project/databases/database_1000'
    class_names = ['N', 'AS', 'MS', 'MR', 'MVP']
    
    # 生成GASF数据集
    gasf_dataset = get_gasf_dataset(
        file_folder=file_folder,
        class_list=class_names,
        data_num=10,  # 每类样本数
        max_len=256   # 音频长度/GASF图像尺寸
    )
    
    # 可视化第一个样本
    if len(gasf_dataset) > 0:
        plot_gasf(gasf_dataset[0])