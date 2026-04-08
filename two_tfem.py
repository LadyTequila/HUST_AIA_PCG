import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
import seaborn as sns
from model.model_2_categories2 import build_model
from extract_bispectrum import get_bi_spectrum
from extract_bispectrum3 import get_tfem_features
from tensorflow import keras
plt.rcParams['font.family'] = 'SimHei'

def cal_acc(label, prediction):
    """计算准确率"""
    num = 0
    N = len(label)
    for i in range(N):
        pred = np.argmax(prediction[i])
        if label[i] == pred:
            num += 1
    return num / N

def shuffle_data_label(data, label):
    """同步打乱数据和标签"""
    indices = np.arange(len(data))
    np.random.shuffle(indices)
    return data[indices], label[indices]

def generate_label(normal_count, abnormal_count):
    """生成标签"""
    label = np.concatenate([
        np.zeros(normal_count),   # 正常样本标签=0
        np.ones(abnormal_count)   # 异常样本标签=1
    ])
    return label

def plot_training_history(history, save_path):
    """绘制训练历史曲线"""
    plt.figure(figsize=(12, 5))
    
    # 绘制准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='训练准确率')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='验证准确率')
    plt.title('模型准确率')
    plt.ylabel('准确率')
    plt.xlabel('轮次')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 绘制损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='训练损失')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('模型损失')
    plt.ylabel('损失')
    plt.xlabel('轮次')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"训练历史图已保存至: {save_path}")

def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"混淆矩阵已保存至: {save_path}")

def plot_roc_curve(y_true, y_scores, class_names, save_path):
    """绘制ROC曲线"""
    # 计算ROC曲线和AUC
    fpr, tpr, _ = roc_curve(y_true, y_scores)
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
    plt.savefig(save_path)
    plt.close()
    print(f"ROC曲线已保存至: {save_path}")
    return roc_auc

def plot_precision_recall_curve(y_true, y_scores, class_names, save_path):
    """绘制精确率-召回率曲线"""
    # 计算精确率-召回率曲线
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkgreen', lw=2)
    plt.xlabel('召回率')
    plt.ylabel('精确率')
    plt.title('精确率-召回率曲线')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"精确率-召回率曲线已保存至: {save_path}")

def save_classification_report(y_true, y_pred, class_names, save_path):
    """保存分类报告"""
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=class_names,
        digits=4
    )
    
    with open(save_path, 'w') as f:
        f.write("二分类模型评估报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
        f.write("\n\n混淆矩阵:\n")
        cm = confusion_matrix(y_true, y_pred)
        f.write(np.array2string(cm))
    
    print(f"分类报告已保存至: {save_path}")
    return report

if __name__ == '__main__':
    np.random.seed(0)
    file_folder = 'databases/database_two_categories'
    class_names = ['正常', '异常']
    
    # 定义特征保存路径
    feature_dir = 'precomputed_features'
    os.makedirs(feature_dir, exist_ok=True)
    feature_path = os.path.join(feature_dir, 'tfem_features.npy')
    label_path = os.path.join(feature_dir, 'tfem_labels.npy')
    
    # 1. 检查是否存在预计算的特征文件
    if os.path.exists(feature_path) and os.path.exists(label_path):
        print("加载预计算的特征数据...")
        dataset = np.load(feature_path)
        label = np.load(label_path)
    else:
        print("执行特征提取...")
        # 获取实际样本数量
        normal_count = len(glob.glob(os.path.join(file_folder, 'normal', '*')))
        abnormal_count = len(glob.glob(os.path.join(file_folder, 'abnormal', '*')))
        total_count = normal_count + abnormal_count
        
        print(f"实际样本数量: 正常={normal_count}, 异常={abnormal_count}, 总计={total_count}")
        
        # 提取特征并保存
        dataset = get_tfem_features(file_folder, ['normal', 'abnormal'], 14000)
        label = generate_label(normal_count, abnormal_count)
        
        # 保存特征数据
        np.save(feature_path, dataset)
        np.save(label_path, label)
        print(f"特征数据已保存至: {feature_path} 和 {label_path}")
    
    # 3. 检查数据一致性
    if len(dataset) != len(label):
        print(f"警告: 数据({len(dataset)})和标签({len(label)})数量不匹配! 将调整标签数量。")
        min_length = min(len(dataset), len(label))
        dataset = dataset[:min_length]
        label = label[:min_length]
    
    print(f"处理后数据量: {len(dataset)} 样本")
    
    # 4. 正确划分数据集 (80% 训练, 20% 测试)
    img_data, label = shuffle_data_label(dataset, label)
    
    split_idx = int(0.8 * len(img_data))
    train_data = img_data[:split_idx]
    test_data = img_data[split_idx:]
    train_label = label[:split_idx]
    test_label = label[split_idx:]
    
    print(f"训练集: {len(train_data)} 样本, 测试集: {len(test_data)} 样本")
    
    # 5. 创建结果目录
    result_dir = 'result/result_2_tfem'
    os.makedirs(result_dir, exist_ok=True)
    
    # 6. 训练模型
    num_epochs = 80
    batch_size = 64
    model = build_model()
    
    # 添加自适应学习率和早停机制
    # 学习率调度器：当验证损失停滞时降低学习率
    lr_scheduler = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',   # 监控验证损失
        factor=0.5,           # 学习率降低因子
        patience=5,           # 等待epochs数
        min_lr=1e-6,          # 学习率下限
        verbose=1             # 显示调整信息
    )
    
    # 早停机制：当验证损失不再改善时停止训练
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',   # 监控验证损失
        patience=15,          # 等待epochs数
        restore_best_weights=True,  # 恢复最佳模型权重
        verbose=1             # 显示停止信息
    )
    
    # 添加验证集
    history = model.fit(
        train_data, 
        train_label,
        epochs=num_epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=1,
        # 添加回调函数
        callbacks=[lr_scheduler, early_stopping]
    )
    
    # 7. 保存模型
    model_dir = 'model/h5_file'
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'model_2_tfem.h5')
    model.save(model_path)
    print(f"模型已保存至: {model_path}")
    
    # 8. 预测测试集
    test_predictions = model.predict(test_data)
    
    # 9. 保存结果
    np.save(os.path.join(result_dir, 'pred.npy'), test_predictions)
    np.save(os.path.join(result_dir, 'label.npy'), test_label)
    
    # 10. 计算准确率
    acc = cal_acc(test_label, test_predictions)
    print(f"测试准确率: {acc:.4f}")
    
    # 11. 可视化结果
    # 训练历史
    history_path = os.path.join(result_dir, 'training_history.png')
    plot_training_history(history, history_path)
    
    # 混淆矩阵
    y_pred = np.argmax(test_predictions, axis=1)
    cm_path = os.path.join(result_dir, 'confusion_matrix.png')
    plot_confusion_matrix(test_label, y_pred, class_names, cm_path)
    
    # ROC曲线
    y_scores = test_predictions[:, 1]  # 异常类别的概率
    roc_path = os.path.join(result_dir, 'roc_curve.png')
    auc_score = plot_roc_curve(test_label, y_scores, class_names, roc_path)
    
    # 精确率-召回率曲线
    pr_path = os.path.join(result_dir, 'precision_recall_curve.png')
    plot_precision_recall_curve(test_label, y_scores, class_names, pr_path)
    
    # 分类报告
    report_path = os.path.join(result_dir, 'classification_report.txt')
    report = save_classification_report(test_label, y_pred, class_names, report_path)
    
    # 12. 打印分类报告和AUC
    print("\n分类报告:")
    print(report)
    print(f"ROC AUC分数: {auc_score:.4f}")
    
    # 13. 保存重要指标摘要
    # 记录实际训练轮次（可能因早停而提前结束）
    actual_epochs = len(history.history['loss'])
    with open(os.path.join(result_dir, 'summary.txt'), 'w') as f:
        f.write(f"测试准确率: {acc:.4f}\n")
        f.write(f"ROC AUC分数: {auc_score:.4f}\n")
        f.write(f"训练轮次: {actual_epochs}/{num_epochs}\n")
        f.write(f"批量大小: {batch_size}\n")
        f.write(f"训练样本数: {len(train_data)}\n")
        f.write(f"测试样本数: {len(test_data)}\n")
        f.write("\n训练终止原因:\n")
        if actual_epochs < num_epochs:
            f.write("早停机制触发 (验证损失不再改善)\n")
        else:
            f.write("完成全部训练轮次\n")
    
    print("所有可视化结果和评估报告已保存至", result_dir)