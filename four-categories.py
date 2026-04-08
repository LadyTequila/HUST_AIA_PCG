import numpy as np
import os
import glob
from model.model_4_categories import build_model_with_transfer
from extract_bispectrum import get_bi_spectrum
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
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

def generate_label(class_counts):
    """根据各类别样本数量生成标签"""
    label = []
    for class_idx, count in enumerate(class_counts):
        label.extend([class_idx] * count)
    return np.array(label)

def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """绘制并保存混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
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

def plot_training_history(history, save_path):
    """绘制并保存训练历史"""
    plt.figure(figsize=(12, 6))
    
    # 绘制准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='训练准确率')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='验证准确率')
    plt.title('训练准确率')
    plt.ylabel('准确率')
    plt.xlabel('轮次')
    plt.legend()
    
    # 绘制损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='训练损失')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('训练损失')
    plt.ylabel('损失')
    plt.xlabel('轮次')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"训练历史图已保存至: {save_path}")

def save_classification_report(y_true, y_pred, class_names, save_path):
    """保存分类报告"""
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=class_names,
        digits=4
    )
    
    with open(save_path, 'w') as f:
        f.write(report)
    print(f"分类报告已保存至: {save_path}")

if __name__ == '__main__':
    np.random.seed(0)
    file_folder = 'databases/database_four_categories'
    class_names = ['AS', 'MS', 'MR', 'MVP']
    
    # 1. 获取各类别的实际样本数量
    class_counts = []
    for class_name in class_names:
        class_dir = os.path.join(file_folder, class_name)
        if not os.path.exists(class_dir):
            print(f"警告: 目录 '{class_dir}' 不存在!")
            class_counts.append(0)
        else:
            count = len(glob.glob(os.path.join(class_dir, '*')))
            class_counts.append(count)
            print(f"类别 '{class_name}' 样本数量: {count}")
    
    total_count = sum(class_counts)
    print(f"总样本数量: {total_count}")
    
    # 2. 获取数据并生成匹配的标签
    dataset = get_bi_spectrum(file_folder, class_names)
    label = generate_label(class_counts)
    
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
    result_dir = 'result/result_4'
    os.makedirs(result_dir, exist_ok=True)
    
    # 6. 使用迁移学习构建模型
    num_epochs = 12
    batch_size = 16
    
    # 修改：使用迁移学习方法构建模型
    pretrained_model_path = 'model/h5_file/model_2_cheeky.h5'  # 二分类模型路径
    model = build_model_with_transfer(pretrained_model_path)
    
    # 打印模型结构
    model.summary()
    
    # 添加验证集
    val_split = 0.2
    history = model.fit(
        train_data, 
        train_label,
        epochs=num_epochs,
        batch_size=batch_size,
        validation_split=val_split,
        verbose=1
    )
    
    # 7. 保存模型
    model_dir = 'model/h5_file'
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'model_4_transfer.h5')
    model.save(model_path)
    print(f"迁移学习模型已保存至: {model_path}")
    
    # 8. 预测测试集
    test_predictions = model.predict(test_data)
    
    # 9. 保存结果
    np.save(os.path.join(result_dir, 'pred.npy'), test_predictions)
    np.save(os.path.join(result_dir, 'label.npy'), test_label)
    
    # 10. 计算准确率
    acc = cal_acc(test_label, test_predictions)
    print(f"测试准确率: {acc:.4f}")
    
    # 11. 可视化结果
    # 混淆矩阵
    y_pred = np.argmax(test_predictions, axis=1)
    cm_path = os.path.join(result_dir, 'confusion_matrix.png')
    plot_confusion_matrix(test_label, y_pred, class_names, cm_path)
    
    # 训练历史
    history_path = os.path.join(result_dir, 'training_history.png')
    plot_training_history(history, history_path)
    
    # 分类报告
    report_path = os.path.join(result_dir, 'classification_report.txt')
    save_classification_report(test_label, y_pred, class_names, report_path)
    
    # 12. 打印分类报告
    print("\n分类报告:")
    print(classification_report(test_label, y_pred, target_names=class_names, digits=4))