import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, confusion_matrix

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def plot_feature_importance(importance_df, top_n=10):
    """绘制特征重要性图"""
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=importance_df.head(top_n))
    plt.title(f'Top {top_n} 特征重要性')
    plt.xlabel('重要性')
    plt.ylabel('特征')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()

def plot_roc_curve(y_true, y_pred_proba):
    """绘制ROC曲线"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = np.trapz(tpr, fpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'AUC = {auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('假正率')
    plt.ylabel('真正率')
    plt.title('ROC曲线')
    plt.legend()
    plt.tight_layout()
    plt.savefig('roc_curve.png')
    plt.close()

def plot_confusion_matrix(y_true, y_pred):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()

def plot_cv_results(cv_scores):
    """绘制交叉验证结果"""
    metrics = list(cv_scores.keys())
    scores = list(cv_scores.values())
    
    plt.figure(figsize=(10, 6))
    plt.bar(metrics, scores)
    plt.title('交叉验证结果')
    plt.xlabel('评估指标')
    plt.ylabel('分数')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('cv_results.png')
    plt.close()

def save_results(metrics, cv_scores, feature_importance):
    """保存结果到文件"""
    # 保存评估指标
    with open('results.txt', 'w', encoding='utf-8') as f:
        f.write('模型评估指标：\n')
        for metric, score in metrics.items():
            f.write(f'{metric}: {score:.4f}\n')
        
        f.write('\n交叉验证结果：\n')
        for metric, score in cv_scores.items():
            f.write(f'{metric}: {score:.4f}\n')
    
    # 保存特征重要性
    feature_importance.to_csv('feature_importance.csv', index=False)

def analyze_predictions(y_true, y_pred, y_pred_proba, feature_names, X):
    """分析预测结果"""
    # 创建结果DataFrame
    results = pd.DataFrame({
        '真实标签': y_true,
        '预测标签': y_pred,
        '预测概率': y_pred_proba
    })
    
    # 添加特征值
    for i, name in enumerate(feature_names):
        results[name] = X[:, i]
    
    # 分析错误预测
    errors = results[results['真实标签'] != results['预测标签']]
    
    # 保存错误分析结果
    errors.to_csv('error_analysis.csv', index=False)
    
    return errors 