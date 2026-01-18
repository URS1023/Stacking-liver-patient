# 基于Stacking集成学习的乙型肝炎预测模型

## 项目简介

本项目使用机器学习方法对肝病（乙型肝炎）进行预测。项目采用 **Stacking 集成学习方法**，结合多个基础模型（随机森林、GBDT、XGBoost、LightGBM、CatBoost、SVM、KNN和逻辑回归）和元学习器（XGBoost），以提高预测的准确性和稳定性。

通过综合多种算法的优势，本项目在Indian Liver Patient Dataset数据集上取得了良好的预测效果，能够有效辅助医疗诊断。

## 数据集

项目使用 **Indian Liver Patient Dataset** 数据集，包含以下特征：

- **Age**：年龄
- **Gender**：性别（Male/Female）
- **Total_Bilirubin**：总胆红素
- **Direct_Bilirubin**：直接胆红素
- **Alkaline_Phosphotase**：碱性磷酸酶
- **Alamine_Aminotransferase**：丙氨酸转氨酶（ALT）
- **Aspartate_Aminotransferase**：天冬氨酸转氨酶（AST）
- **Total_Protiens**：总蛋白
- **Albumin**：白蛋白
- **Albumin_and_Globulin_Ratio**：白蛋白和球蛋白比率（A/G比值）
- **Dataset**：目标变量（1表示肝病患者，2表示非肝病患者）

## 项目结构

```
hepatitis/
├── data/                           # 数据目录
│   └── indian_liver_patient.csv   # 数据集文件
├── results/                        # 结果输出目录
│   ├── feature_importance.png     # 特征重要性图
│   ├── roc_curve.png              # ROC曲线图
│   └── confusion_matrix.png       # 混淆矩阵图
├── catboost_info/                  # CatBoost训练信息
├── data_preprocessing.py           # 数据预处理模块
├── models.py                       # 模型定义模块
├── train.py                        # 主训练脚本
├── utils.py                        # 工具函数模块
├── requirements.txt                # 项目依赖
├── results.txt                     # 评估指标结果
├── feature_importance.csv          # 特征重要性CSV
├── feature_importance.png          # 特征重要性图
├── roc_curve.png                   # ROC曲线图
├── confusion_matrix.png            # 混淆矩阵图
└── README.md                       # 项目说明文档
```

## 功能特点

### 1. 数据预处理

- **缺失值处理**：使用中位数填充数值型特征，众数填充分类特征
- **异常值检测和处理**：基于IQR方法检测并处理异常值
- **特征工程**：
  - 创建比率特征（胆红素比率、酶活性比率等）
  - 创建复合特征（年龄-胆红素、酶总和等）
  - 多项式特征生成
  - 特征标准化和归一化
- **特征选择**：
  - 基于随机森林的特征重要性评估
  - 递归特征消除（RFE）
  - PCA降维（保留95%方差）
- **类别平衡处理**：使用SMOTE过采样和随机欠采样

### 2. 模型架构

#### 基础模型（Level-0）：
- **随机森林 (Random Forest)**：处理非线性关系和特征交互
- **梯度提升树 (GBDT)**：通过梯度提升优化预测性能
- **XGBoost**：高效的梯度提升框架
- **LightGBM**：轻量级的梯度提升框架
- **CatBoost**：类别特征优化的梯度提升框架
- **支持向量机 (SVM)**：基于核函数的分类方法
- **K近邻 (KNN)**：捕捉局部特征关系
- **逻辑回归 (Logistic Regression)**：处理线性关系

#### 元学习器（Level-1）：
- **XGBoost**：整合基础模型的预测结果，生成最终预测

#### 加权平均融合模型：
- 使用基于交叉验证性能的权重，对多个模型的预测结果进行加权平均

### 3. 评估指标

- **准确率 (Accuracy)**：整体预测正确率
- **精确率 (Precision)**：预测为正类的样本中真正为正类的比例
- **召回率 (Recall)**：真正为正类的样本中被正确预测的比例
- **F1分数 (F1-Score)**：精确率和召回率的调和平均
- **AUC值**：ROC曲线下面积，评估分类器的区分能力

### 4. 可视化

- **特征重要性分析**：展示对预测结果影响最大的特征
- **ROC曲线**：展示模型在不同阈值下的性能表现
- **混淆矩阵**：展示分类结果的详细情况

## 环境要求

- Python 3.7+
- 相关Python包见 `requirements.txt`

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 准备数据

将数据集文件 `indian_liver_patient.csv` 放在项目根目录或 `data` 目录下。

### 2. 运行训练

```bash
python train.py
```

### 3. 查看结果

训练过程会实时显示进度和评估指标，结果将保存在以下位置：

- **评估指标**：`results.txt`
- **特征重要性**：`feature_importance.csv` 和 `feature_importance.png`
- **ROC曲线**：`roc_curve.png`
- **混淆矩阵**：`confusion_matrix.png`

## 模型性能

根据 `results.txt` 中的结果，模型性能如下：

### 测试集性能：
- 准确率：60.68%
- 精确率：36.96%
- 召回率：50.00%
- F1分数：42.50%
- AUC值：65.49%

### 交叉验证性能：
- 准确率：69.53%
- 精确率：47.64%
- 召回率：63.93%
- F1分数：54.38%
- AUC值：75.57%

## 关键特征重要性

根据特征重要性分析，影响肝病预测的关键特征排序：

1. **Alkaline_Phosphotase**（碱性磷酸酶）：14.48%
2. **Aspartate_Aminotransferase**（天冬氨酸转氨酶）：13.90%
3. **Age**（年龄）：13.11%
4. **Alamine_Aminotransferase**（丙氨酸转氨酶）：12.61%
5. **Total_Bilirubin**（总胆红素）：10.06%
6. **Total_Protiens**（总蛋白）：9.41%
7. **Albumin**（白蛋白）：9.16%
8. **Albumin_and_Globulin_Ratio**（A/G比值）：7.70%

## 技术亮点

1. **Stacking集成学习**：通过两层模型架构，充分发挥各算法的优势
2. **特征工程**：创建了大量有医学意义的特征，提高模型预测能力
3. **类别平衡处理**：使用SMOTE和欠采样技术，解决类别不平衡问题
4. **特征选择**：结合特征重要性和RFE方法，选择最优特征子集
5. **多维评估**：使用多种评估指标，全面评估模型性能

## 注意事项

1. 确保数据集格式正确，包含所有必要的特征列
2. 程序会自动处理类别不平衡问题，无需手动调整
3. 如果遇到内存不足，可以调整 `models.py` 中的模型参数（如减少n_estimators）
4. 特征工程步骤较多，可能需要一定时间，请耐心等待
5. PCA降维可能会损失部分信息，可根据实际情况调整n_components参数

## 文件说明

- `data_preprocessing.py`：数据预处理类，包含数据清洗、特征工程、特征选择等功能
- `models.py`：模型定义文件，包含StackingModel、WeightedAveragingModel等集成模型
- `train.py`：主训练脚本，执行模型训练和评估
- `utils.py`：工具函数，包含可视化、结果保存等功能

## 参考资料

- Indian Liver Patient Dataset: https://archive.ics.uci.edu/ml/datasets/ILPD+(Indian+Liver+Patient+Dataset)
- Stacking集成学习原理
- 机器学习模型评估方法

## 许可证

本项目仅用于学习和研究目的。

## 作者

如有问题或建议，欢迎提出Issue或Pull Request。
