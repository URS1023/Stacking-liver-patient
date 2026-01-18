import warnings
import os
import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor
from models import BaseModels, StackingModel, cross_validate_stacking, WeightedAveragingModel
from utils import (
    plot_feature_importance, plot_roc_curve, plot_confusion_matrix,
    plot_cv_results, save_results, analyze_predictions
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 忽略所有警告
warnings.filterwarnings('ignore')

def check_data_distribution(y):
    """检查数据分布"""
    unique, counts = np.unique(y, return_counts=True)
    print("\n数据集类别分布:")
    for cls, count in zip(unique, counts):
        print(f"类别 {cls}: {count} 个样本")
    
    # 检查类别不平衡
    if len(unique) < 2:
        raise ValueError("数据集中只包含一个类别，无法进行训练")
    
    # 计算类别比例
    class_ratio = counts[1] / counts[0] if len(counts) > 1 else 0
    print(f"类别比例 (正类/负类): {class_ratio:.2f}")
    
    return class_ratio

def main():
    # 加载数据
    preprocessor = DataPreprocessor()
    data = preprocessor.load_data("indian_liver_patient.csv")
    if data is None:
        return
    
    # 清洗数据
    data = preprocessor.clean_data(data)
    
    # 准备训练数据
    processed_data = preprocessor.prepare_data(data)
    
    # 获取处理后的数据
    X_train = processed_data['X_train']
    X_test = processed_data['X_test']
    y_train = processed_data['y_train']
    y_test = processed_data['y_test']
    feature_names = processed_data['feature_names']
    
    # ========== Stacking模型 ==========
    print("\n【Stacking模型】")
    model = StackingModel()
    print("\n开始训练Stacking模型...")
    model.fit(X_train, y_train)
    print("\n进行预测...")
    y_pred = model.predict(X_test)
    print("\n模型评估结果：")
    print(f"准确率: {accuracy_score(y_test, y_pred):.4f}")
    print("\n分类报告：")
    print(classification_report(y_test, y_pred))
    
    # ========== 加权平均融合模型 ==========
    print("\n【加权平均融合模型】")
    # 你可以自定义权重，比如[0.2,0.2,0.2,0.2,0.1,0.05,0.025,0.025]，权重之和为1
    weights = [0.2,0.2,0.2,0.2,0.1,0.05,0.025,0.025]
    wa_model = WeightedAveragingModel(weights=weights)
    print("\n开始训练加权平均模型...")
    wa_model.fit(X_train, y_train)
    print("\n进行预测...")
    wa_pred = wa_model.predict(X_test)
    print("\n模型评估结果：")
    print(f"准确率: {accuracy_score(y_test, wa_pred):.4f}")
    print("\n分类报告：")
    print(classification_report(y_test, wa_pred))
    
    # 绘制混淆矩阵
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.show()
    
    # 交叉验证
    print("\n进行加权平均模型交叉验证...")
    wa_cv_scores = cross_val_score(wa_model, X_train, y_train, cv=5)
    print(f"加权平均模型交叉验证分数: {wa_cv_scores.mean():.4f} (+/- {wa_cv_scores.std() * 2:.4f})")

if __name__ == "__main__":
    main() 