import numpy as np
import os
import glob
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from extract_bispectrum import get_bi_spectrum
from extract_bispectrum2 import get_gasf_dataset
from extract_bispectrum3 import get_tfem_features

# 设置中文显示
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

def load_or_extract_features(file_folder, feature_dir, feature_name, extract_function, segment_length=14000):
    """
    加载或提取特征
    
    参数:
    file_folder: 数据集路径
    feature_dir: 特征保存目录
    feature_name: 特征名称
    extract_function: 特征提取函数
    segment_length: 音频片段长度
    
    返回:
    features: 特征数组
    labels: 标签数组
    """
    # 确保特征目录存在
    os.makedirs(feature_dir, exist_ok=True)
    
    # 特征文件路径
    feature_path = os.path.join(feature_dir, f'{feature_name}_features.npy')
    label_path = os.path.join(feature_dir, f'{feature_name}_labels.npy')
    
    # 检查是否存在预计算的特征文件
    if os.path.exists(feature_path) and os.path.exists(label_path):
        print(f"加载预计算的{feature_name}特征...")
        features = np.load(feature_path)
        labels = np.load(label_path)
    else:
        print(f"执行{feature_name}特征提取...")
        
        # 获取实际样本数量
        normal_count = len(glob.glob(os.path.join(file_folder, 'normal', '*')))
        abnormal_count = len(glob.glob(os.path.join(file_folder, 'abnormal', '*')))
        total_count = normal_count + abnormal_count
        
        print(f"实际样本数量: 正常={normal_count}, 异常={abnormal_count}, 总计={total_count}")
        
        # 提取特征
        features = extract_function(file_folder, ['normal', 'abnormal'], segment_length)
        
        # 生成标签 (0=正常, 1=异常)
        labels = np.concatenate([
            np.zeros(normal_count),   # 正常样本标签=0
            np.ones(abnormal_count)   # 异常样本标签=1
        ])
        
        # 保存特征数据
        np.save(feature_path, features)
        np.save(label_path, labels)
        print(f"{feature_name}特征数据已保存至: {feature_path} 和 {label_path}")
    
    return features, labels

def load_base_model(model_path):
    """加载基础模型"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    return keras.models.load_model(model_path)

def predict_with_model(model, features):
    """使用模型进行预测"""
    return model.predict(features)

def create_meta_features(file_folder, feature_dir, model_paths, random_state=42):
    """
    创建元特征
    
    参数:
    file_folder: 数据集路径
    feature_dir: 特征保存目录
    model_paths: 基础模型路径列表
    random_state: 随机种子
    
    返回:
    meta_features: 元特征矩阵
    labels: 标签数组
    """
    # 加载或提取三种特征
    features_spectrum, labels_spectrum = load_or_extract_features(
        file_folder, feature_dir, 'bispectrum', get_bi_spectrum)
    
    features_gasf, labels_gasf = load_or_extract_features(
        file_folder, feature_dir, 'gasf', get_gasf_dataset)
    
    features_tfem, labels_tfem = load_or_extract_features(
        file_folder, feature_dir, 'tfem', get_tfem_features)
    
    # 确保所有特征对应的标签一致
    if not (np.array_equal(labels_spectrum, labels_gasf) and 
            np.array_equal(labels_spectrum, labels_tfem)):
        raise ValueError("不同特征提取方法的标签不一致!")
    
    # 加载基础模型
    model_spectrum = load_base_model(model_paths[0])
    model_gasf = load_base_model(model_paths[1])
    model_tfem = load_base_model(model_paths[2])
    
    # 使用基础模型进行预测
    pred_spectrum = predict_with_model(model_spectrum, features_spectrum)
    pred_gasf = predict_with_model(model_gasf, features_gasf)
    pred_tfem = predict_with_model(model_tfem, features_tfem)
    
    # 创建元特征矩阵 (只取异常类别的概率)
    meta_features = np.column_stack((
        pred_spectrum[:, 1],
        pred_gasf[:, 1],
        pred_tfem[:, 1]
    ))
    
    print(f"元特征矩阵形状: {meta_features.shape}")
    return meta_features, labels_spectrum

def train_meta_model(X, y, result_dir):
    """
    训练元模型并评估
    
    参数:
    X: 元特征
    y: 标签
    result_dir: 结果保存目录
    """
    # 划分训练集和测试集 (80%训练, 20%测试)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"元训练集: {X_train.shape[0]} 样本, 元测试集: {X_test.shape[0]} 样本")
    
    # 训练元模型 (使用带正则化的逻辑回归)
    meta_model = LogisticRegression(
        penalty='l2', 
        C=0.1, 
        solver='liblinear',
        max_iter=1000,
        random_state=42
    )
    
    meta_model.fit(X_train, y_train)
    
    # 评估元模型
    y_pred = meta_model.predict(X_test)
    y_pred_proba = meta_model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    print("\nStacking集成模型性能:")
    print(f"准确率: {acc:.4f}")
    print(f"AUC: {auc_score:.4f}")
    
    # 可视化结果
    visualize_results(y_test, y_pred, y_pred_proba, result_dir)
    
    # 保存元模型
    model_path = os.path.join(result_dir, 'stacking_meta_model.pkl')
    joblib.dump(meta_model, model_path)
    print(f"元模型已保存至: {model_path}")
    
    # 保存预测结果
    np.save(os.path.join(result_dir, 'stacking_predictions.npy'), y_pred_proba)
    np.save(os.path.join(result_dir, 'stacking_labels.npy'), y_test)
    
    return meta_model, acc, auc_score

def visualize_results(y_true, y_pred, y_pred_proba, result_dir):
    """
    可视化结果并保存
    
    参数:
    y_true: 真实标签
    y_pred: 预测标签
    y_pred_proba: 预测概率
    result_dir: 结果保存目录
    """
    class_names = ['正常', '异常']
    
    # 创建结果目录
    os.makedirs(result_dir, exist_ok=True)
    
    # 混淆矩阵
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, 'confusion_matrix.png'))
    plt.close()
    print(f"混淆矩阵已保存至: {os.path.join(result_dir, 'confusion_matrix.png')}")
    
    # ROC曲线
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC曲线 (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正率 (FPR)')
    plt.ylabel('真正率 (TPR)')
    plt.title('受试者工作特征曲线 (ROC)')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, 'roc_curve.png'))
    plt.close()
    print(f"ROC曲线已保存至: {os.path.join(result_dir, 'roc_curve.png')}")
    
    # 分类报告
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=class_names,
        digits=4
    )
    
    report_path = os.path.join(result_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write("Stacking集成模型评估报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
        f.write("\n\n混淆矩阵:\n")
        f.write(np.array2string(cm))
    
    print(f"分类报告已保存至: {report_path}")

def main():
    # 配置参数
    file_folder = 'databases/database_two_categories'
    feature_dir = 'precomputed_features'
    result_dir = 'result/result_stacking'
    
    # 基础模型路径
    model_paths = [
        'model/h5_file/model_2_cheeky.h5',          # 二阶谱模型
        'model/h5_file/model_2_gasf.h5',           # GASF模型 (注意: 实际路径可能不同)
        'model/h5_file/model_2_tfem.h5'       # TFEM模型
    ]
    
    # 创建元特征
    print("="*50)
    print("开始创建元特征")
    print("="*50)
    
    meta_features, labels = create_meta_features(
        file_folder, feature_dir, model_paths
    )
    
    # 训练元模型
    print("\n" + "="*50)
    print("开始训练元模型")
    print("="*50)
    
    meta_model, acc, auc_score = train_meta_model(
        meta_features, labels, result_dir
    )
    
    # 特征重要性分析
    if hasattr(meta_model, 'coef_'):
        coef = meta_model.coef_[0]
        feature_names = ['二阶谱概率', 'GASF概率', 'TFEM概率']
        
        # 保存特征重要性
        importance_path = os.path.join(result_dir, 'feature_importance.txt')
        with open(importance_path, 'w') as f:
            f.write("元特征重要性(逻辑回归系数):\n")
            f.write("=" * 50 + "\n")
            for name, weight in zip(feature_names, coef):
                f.write(f"{name:<15}: {weight:.4f}\n")
        
        print(f"特征重要性已保存至: {importance_path}")
        
        # 可视化特征重要性
        plt.figure(figsize=(10, 6))
        sorted_idx = np.argsort(np.abs(coef))[::-1]
        sorted_names = [feature_names[i] for i in sorted_idx]
        sorted_coef = coef[sorted_idx]
        
        colors = ['green' if c > 0 else 'red' for c in sorted_coef]
        plt.barh(sorted_names, np.abs(sorted_coef), color=colors)
        plt.xlabel('特征重要性 (绝对值)')
        plt.title('元特征重要性分析')
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, 'feature_importance.png'))
        plt.close()
        print(f"特征重要性可视化已保存至: {os.path.join(result_dir, 'feature_importance.png')}")
    
    print("\nStacking集成流程完成!")
    print(f"所有结果已保存至: {result_dir}")

if __name__ == '__main__':
    main()