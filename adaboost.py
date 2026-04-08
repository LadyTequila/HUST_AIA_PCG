import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
import seaborn as sns
from extract_bispectrum import get_bi_spectrum
from tensorflow import keras
from model.model_2_categories import build_model
from sklearn.utils import resample
import joblib
import time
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
    plt.plot(history.history['accuracy'], label='training-accuracy')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='testing-accuracy')
    plt.title('accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epochs')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 绘制损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='training-loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='testing-loss')
    plt.title('loss')
    plt.ylabel('loss')
    plt.xlabel('epochs')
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
    plt.xlabel('Prediction')
    plt.ylabel('Real')
    plt.title('Confusion_matrix')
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
    plt.xlabel('(FPR)')
    plt.ylabel('(TPR)')
    plt.title('(ROC)')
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
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-recall curves')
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

class EnhancedAdaBoostCNN:
    """增强版AdaBoost集成CNN分类器"""
    def __init__(self, n_estimators=8, learning_rate=0.0003, batch_size=32, epochs=40):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.models = []
        self.alphas = []
        self.min_class_size = None
        
    def fit(self, X, y):
        # 分离正常和异常样本
        normal_indices = np.where(y == 0)[0]
        abnormal_indices = np.where(y == 1)[0]
        
        # 确定最小类别样本量
        n_normal = len(normal_indices)
        n_abnormal = len(abnormal_indices)
        self.min_class_size = min(n_normal, n_abnormal)
        print(f"最小类别样本量: {self.min_class_size} (正常: {n_normal}, 异常: {n_abnormal})")
        
        # 初始化样本权重
        n_samples = len(y)
        weights = np.ones(n_samples) / n_samples
        
        # 创建AdaBoost模型
        for i in range(self.n_estimators):
            start_time = time.time()
            print(f"\n训练第 {i+1}/{self.n_estimators} 个弱分类器...")
            
            # 1. 根据权重抽样 - 确保每个子集包含相同数量的正常和异常样本
            # 从正常样本中抽样
            selected_normal = resample(
                normal_indices,
                replace=True,  # 有放回抽样
                n_samples=self.min_class_size,
                random_state=i + 42
            )
            
            # 从异常样本中抽样
            selected_abnormal = resample(
                abnormal_indices,
                replace=True,  # 有放回抽样
                n_samples=self.min_class_size,
                random_state=i + 42
            )
            
            # 合并抽样索引
            selected_indices = np.concatenate([selected_normal, selected_abnormal])
            np.random.shuffle(selected_indices)
            
            # 创建训练子集
            X_subset = X[selected_indices]
            y_subset = y[selected_indices]
            weights_subset = weights[selected_indices]
            
            # 2. 训练更强的弱分类器
            model = build_model()
            
            # 优化器配置
            optimizer = keras.optimizers.Adam(
                learning_rate=self.learning_rate,
                beta_1=0.9,
                beta_2=0.999,
                epsilon=1e-07
            )
            
            model.compile(
                optimizer=optimizer,
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # 添加早停和学习率调度回调
            early_stopping = keras.callbacks.EarlyStopping(
                monitor='loss',
                patience=6,
                restore_best_weights=True,
                verbose=1
            )
            
            lr_scheduler = keras.callbacks.ReduceLROnPlateau(
                monitor='loss',
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1
            )
            
            # 使用样本权重训练模型
            history = model.fit(
                X_subset, 
                y_subset,
                sample_weight=weights_subset,
                epochs=self.epochs,
                batch_size=self.batch_size,
                callbacks=[early_stopping, lr_scheduler],
                verbose=1
            )
            
            # 3. 在完整训练集上预测
            y_pred = model.predict(X, verbose=0)
            y_pred_labels = np.argmax(y_pred, axis=1)
            
            # 4. 计算加权错误率
            incorrect = (y_pred_labels != y)
            weighted_error = np.sum(weights[incorrect]) / np.sum(weights)
            
            # 如果错误率大于0.5，则丢弃该分类器
            if weighted_error > 0.5:
                print(f"弱分类器 {i+1} 错误率过高 ({weighted_error:.4f})，将被丢弃")
                continue
                
            # 5. 计算分类器权重
            alpha = 0.5 * np.log((1 - weighted_error) / max(weighted_error, 1e-10))
            self.alphas.append(alpha)
            self.models.append(model)
            
            print(f"弱分类器 {i+1} 加权错误率: {weighted_error:.4f}, 权重: {alpha:.4f}")
            
            # 6. 更新样本权重
            weights[incorrect] *= np.exp(alpha)
            
            # 归一化权重
            weights /= np.sum(weights)
            
            # 保存中间模型
            model.save(f'model/h5_file/adaboost_strong_model_{i+1}.h5')
            
            elapsed_time = time.time() - start_time
            print(f"弱分类器 {i+1} 训练完成，耗时: {elapsed_time:.2f}秒")
        
        return self
    
    def predict_proba(self, X):
        # 初始化概率累加器
        proba_sum = np.zeros((X.shape[0], 2))
        total_alpha = sum(self.alphas)
        
        if total_alpha == 0:
            # 防止除零错误
            total_alpha = 1e-10
        
        # 累加每个模型的加权预测
        for alpha, model in zip(self.alphas, self.models):
            pred = model.predict(X, verbose=0)
            proba_sum += alpha * pred
        
        # 归一化概率
        proba_sum /= total_alpha
        return proba_sum
    
    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def save(self, path):
        """保存AdaBoost模型"""
        model_info = {
            'n_estimators': self.n_estimators,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'alphas': self.alphas,
            'min_class_size': self.min_class_size,
            'model_paths': [f'model/h5_file/adaboost_strong_model_{i+1}.h5' 
                            for i in range(len(self.models))]
        }
        joblib.dump(model_info, path)
        print(f"AdaBoost模型已保存至: {path}")
    
    @classmethod
    def load(cls, path):
        """加载AdaBoost模型"""
        model_info = joblib.load(path)
        adaboost = cls(
            n_estimators=model_info['n_estimators'],
            learning_rate=model_info['learning_rate'],
            batch_size=model_info['batch_size'],
            epochs=model_info['epochs']
        )
        adaboost.alphas = model_info['alphas']
        adaboost.min_class_size = model_info['min_class_size']
        adaboost.models = []
        
        # 加载每个弱分类器
        for model_path in model_info['model_paths']:
            model = keras.models.load_model(model_path)
            adaboost.models.append(model)
        
        return adaboost

if __name__ == '__main__':
    np.random.seed(42)  # 设置随机种子以确保可重复性
    file_folder = 'databases/database_two_categories'
    class_names = ['正常', '异常']
    
    # 定义特征保存路径
    feature_dir = 'precomputed_features'
    os.makedirs(feature_dir, exist_ok=True)
    feature_path = os.path.join(feature_dir, 'bispectrum_features.npy')
    label_path = os.path.join(feature_dir, 'bispectrum_labels.npy')

    # 1. 检查是否存在预计算的特征文件
    if os.path.exists(feature_path) and os.path.exists(label_path):
        print("加载预计算的特征数据...")
        dataset = np.load(feature_path)
        label = np.load(label_path)
        # 获取样本数量
        normal_count = np.sum(label == 0)
        abnormal_count = np.sum(label == 1)
        total_count = normal_count + abnormal_count
        print(f"加载特征数据: 正常={normal_count}, 异常={abnormal_count}, 总计={total_count}")
    else:
        print("执行特征提取...")
        # 获取实际样本数量
        normal_count = len(glob.glob(os.path.join(file_folder, 'normal', '*')))
        abnormal_count = len(glob.glob(os.path.join(file_folder, 'abnormal', '*')))
        total_count = normal_count + abnormal_count
        
        print(f"实际样本数量: 正常={normal_count}, 异常={abnormal_count}, 总计={total_count}")
        
        # 提取特征并保存
        dataset = get_bi_spectrum(file_folder, ['normal', 'abnormal'], 14000)
        label = generate_label(normal_count, abnormal_count)
        
        # 保存特征数据
        np.save(feature_path, dataset)
        np.save(label_path, label)
        print(f"特征数据已保存至: {feature_path} 和 {label_path}")
    
    # 2. 检查数据一致性
    if len(dataset) != len(label):
        print(f"警告: 数据({len(dataset)})和标签({len(label)})数量不匹配! 将调整标签数量。")
        min_length = min(len(dataset), len(label))
        dataset = dataset[:min_length]
        label = label[:min_length]
    
    print(f"处理后数据量: {len(dataset)} 样本")
    
    # 3. 正确划分数据集 (80% 训练, 20% 测试)
    img_data, label = shuffle_data_label(dataset, label)
    
    split_idx = int(0.8 * len(img_data))
    train_data = img_data[:split_idx]
    test_data = img_data[split_idx:]
    train_label = label[:split_idx]
    test_label = label[split_idx:]
    
    print(f"训练集: {len(train_data)} 样本, 测试集: {len(test_data)} 样本")
    
    # 4. 创建结果目录
    result_dir = 'result/result_adaboost_improved'
    os.makedirs(result_dir, exist_ok=True)
    
    # 5. 创建并训练增强版AdaBoost集成模型
    adaboost = EnhancedAdaBoostCNN(
        n_estimators=6,        # 增加弱分类器数量
        learning_rate=0.0003,  # 更小的学习率
        batch_size=32,         # 较小的批量大小
        epochs=50              # 每个弱分类器训练50轮（但会早停）
    )
    
    adaboost.fit(train_data, train_label)
    
    # 保存AdaBoost模型
    model_dir = 'model/h5_file'
    os.makedirs(model_dir, exist_ok=True)
    adaboost_path = os.path.join(model_dir, 'adaboost_strong_model.pkl')
    adaboost.save(adaboost_path)
    
    # 6. 预测测试集
    test_predictions = adaboost.predict_proba(test_data)
    test_pred_labels = adaboost.predict(test_data)
    
    # 7. 保存结果
    np.save(os.path.join(result_dir, 'pred.npy'), test_predictions)
    np.save(os.path.join(result_dir, 'label.npy'), test_label)
    
    # 8. 计算准确率
    acc = cal_acc(test_label, test_predictions)
    print(f"测试准确率: {acc:.4f}")
    
    # 9. 可视化结果
    # 混淆矩阵
    cm_path = os.path.join(result_dir, 'confusion_matrix.png')
    plot_confusion_matrix(test_label, test_pred_labels, class_names, cm_path)
    
    # ROC曲线
    y_scores = test_predictions[:, 1]  # 异常类别的概率
    roc_path = os.path.join(result_dir, 'roc_curve.png')
    auc_score = plot_roc_curve(test_label, y_scores, class_names, roc_path)
    
    # 精确率-召回率曲线
    pr_path = os.path.join(result_dir, 'precision_recall_curve.png')
    plot_precision_recall_curve(test_label, y_scores, class_names, pr_path)
    
    # 分类报告
    report_path = os.path.join(result_dir, 'classification_report.txt')
    report = save_classification_report(test_label, test_pred_labels, class_names, report_path)
    
    # 10. 打印分类报告和AUC
    print("\n分类报告:")
    print(report)
    print(f"ROC AUC分数: {auc_score:.4f}")
    
    # 11. 分析异常样本分类效果
    # 提取异常样本的预测结果
    abnormal_indices = np.where(test_label == 1)[0]
    abnormal_predictions = test_pred_labels[abnormal_indices]
    abnormal_accuracy = np.mean(abnormal_predictions == 1)
    
    print(f"\n异常样本分类准确率: {abnormal_accuracy:.4f}")
    print(f"正常样本数量: {normal_count}, 异常样本数量: {abnormal_count}")
    
    # 12. 保存重要指标摘要
    with open(os.path.join(result_dir, 'summary.txt'), 'w') as f:
        f.write(f"测试准确率: {acc:.4f}\n")
        f.write(f"ROC AUC分数: {auc_score:.4f}\n")
        f.write(f"异常样本准确率: {abnormal_accuracy:.4f}\n")
        f.write(f"弱分类器数量: {len(adaboost.models)}\n")
        f.write(f"每个分类器最大训练轮次: {adaboost.epochs}\n")
        f.write(f"批量大小: {adaboost.batch_size}\n")
        f.write(f"学习率: {adaboost.learning_rate}\n")
        f.write(f"训练样本数: {len(train_data)}\n")
        f.write(f"测试样本数: {len(test_data)}\n")
        f.write(f"正常样本数: {normal_count}\n")
        f.write(f"异常样本数: {abnormal_count}\n")
        f.write(f"AdaBoost集成方法: 平衡抽样 + 权重调整 + 早停机制\n")
        f.write(f"基分类器结构: 6层CNN + 注意力机制 + Dropout\n")
    
    print("所有可视化结果和评估报告已保存至", result_dir)
    
    # 13. 保存每个弱分类器的性能
    with open(os.path.join(result_dir, 'weak_classifiers.txt'), 'w') as f:
        f.write("弱分类器性能:\n")
        f.write("=" * 50 + "\n")
        for i, (model, alpha) in enumerate(zip(adaboost.models, adaboost.alphas)):
            # 评估当前弱分类器在测试集上的表现
            weak_pred = model.predict(test_data, verbose=0)
            weak_pred_labels = np.argmax(weak_pred, axis=1)
            weak_acc = np.mean(weak_pred_labels == test_label)
            
            # 计算异常样本准确率
            weak_abnormal_acc = np.mean(weak_pred_labels[abnormal_indices] == 1)
            
            f.write(f"弱分类器 #{i+1}:\n")
            f.write(f"  权重: {alpha:.4f}\n")
            f.write(f"  整体准确率: {weak_acc:.4f}\n")
            f.write(f"  异常样本准确率: {weak_abnormal_acc:.4f}\n")
            f.write(f"  模型路径: model/h5_file/adaboost_strong_model_{i+1}.h5\n")
            f.write("-" * 50 + "\n")
    
    print("弱分类器性能报告已保存")