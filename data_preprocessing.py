import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures, RobustScaler
from sklearn.feature_selection import SelectFromModel, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA

class DataPreprocessor:
    def __init__(self):
        self.scaler = RobustScaler()  # 使用RobustScaler替代StandardScaler
        self.target_column = 'Dataset'
        self.label_encoders = {}
        self.poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
        self.feature_selector = None
        self.pca = PCA(n_components=0.95)  # 保留95%的方差
        
    def load_data(self, file_path):
        """加载数据文件"""
        try:
            data = pd.read_csv(file_path)
            print(f"成功加载数据，形状为: {data.shape}")
            print("\n目标变量原始值分布：")
            print(data[self.target_column].value_counts())
            return data
        except Exception as e:
            print(f"加载数据时出错: {str(e)}")
            return None
    
    def clean_data(self, data):
        """数据清洗"""
        # 检查缺失值
        missing_values = data.isnull().sum()
        print("\n缺失值统计：")
        print(missing_values[missing_values > 0])
        
        # 处理数值型列的缺失值
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col != self.target_column:  # 不处理目标列
                # 使用中位数填充缺失值
                data[col] = data[col].fillna(data[col].median())
        
        # 处理分类列的缺失值
        categorical_columns = data.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            data[col] = data[col].fillna(data[col].mode()[0])
        
        # 处理异常值
        for column in numeric_columns:
            if column != self.target_column:  # 不处理目标列
                Q1 = data[column].quantile(0.25)
                Q3 = data[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                data[column] = data[column].clip(lower_bound, upper_bound)
        
        return data
    
    def create_features(self, data):
        """创建新特征"""
        # 创建比率特征
        if 'Total_Bilirubin' in data.columns and 'Direct_Bilirubin' in data.columns:
            data['Bilirubin_Ratio'] = data['Direct_Bilirubin'] / data['Total_Bilirubin']
            # 添加新的比率特征
            data['Bilirubin_Total_Ratio'] = data['Total_Bilirubin'] / data['Total_Bilirubin'].mean()
            data['Direct_Total_Ratio'] = data['Direct_Bilirubin'] / data['Total_Bilirubin'].mean()
        
        if 'Albumin' in data.columns and 'Total_Protiens' in data.columns:
            data['Albumin_Total_Ratio'] = data['Albumin'] / data['Total_Protiens']
            # 添加新的比率特征
            data['Albumin_Total_Proteins_Ratio'] = data['Albumin'] / data['Total_Protiens'].mean()
            data['Total_Proteins_Albumin_Ratio'] = data['Total_Protiens'] / data['Albumin'].mean()
        
        # 创建年龄分组（使用数值编码）
        if 'Age' in data.columns:
            # 将年龄转换为数值型
            data['Age'] = pd.to_numeric(data['Age'], errors='coerce')
            # 使用数值型标签
            data['Age_Group'] = pd.cut(data['Age'], 
                                     bins=[0, 30, 40, 50, 60, 100], 
                                     labels=[0, 1, 2, 3, 4],
                                     include_lowest=True)
            # 确保转换为float类型
            data['Age_Group'] = data['Age_Group'].astype(float)
            # 添加年龄相关特征
            data['Age_Squared'] = data['Age'] ** 2
            data['Age_Cubed'] = data['Age'] ** 3
        
        # 创建酶活性比率
        if all(col in data.columns for col in ['Alamine_Aminotransferase', 'Aspartate_Aminotransferase']):
            data['Enzyme_Ratio'] = data['Alamine_Aminotransferase'] / data['Aspartate_Aminotransferase']
            # 添加新的酶相关特征
            data['Enzyme_Sum'] = data['Alamine_Aminotransferase'] + data['Aspartate_Aminotransferase']
            data['Enzyme_Diff'] = abs(data['Alamine_Aminotransferase'] - data['Aspartate_Aminotransferase'])
            data['Enzyme_Product'] = data['Alamine_Aminotransferase'] * data['Aspartate_Aminotransferase']
        
        # 创建复合特征
        if all(col in data.columns for col in ['Total_Bilirubin', 'Alkaline_Phosphotase']):
            data['Bilirubin_Phosphotase'] = data['Total_Bilirubin'] * data['Alkaline_Phosphotase']
            # 添加新的复合特征
            data['Bilirubin_Phosphotase_Ratio'] = data['Total_Bilirubin'] / data['Alkaline_Phosphotase']
            data['Bilirubin_Phosphotase_Sum'] = data['Total_Bilirubin'] + data['Alkaline_Phosphotase']
        
        # 创建年龄相关的复合特征
        if 'Age' in data.columns:
            if 'Total_Bilirubin' in data.columns:
                data['Age_Bilirubin'] = data['Age'] * data['Total_Bilirubin']
                data['Age_Bilirubin_Ratio'] = data['Age'] / data['Total_Bilirubin']
            if 'Alkaline_Phosphotase' in data.columns:
                data['Age_Phosphotase'] = data['Age'] * data['Alkaline_Phosphotase']
                data['Age_Phosphotase_Ratio'] = data['Age'] / data['Alkaline_Phosphotase']
            if 'Albumin' in data.columns:
                data['Age_Albumin'] = data['Age'] * data['Albumin']
                data['Age_Albumin_Ratio'] = data['Age'] / data['Albumin']
        
        # 创建性别编码（如果是分类特征）
        if 'Gender' in data.columns:
            data['Gender'] = (data['Gender'] == 'Male').astype(int)
            # 添加性别相关的复合特征
            if 'Age' in data.columns:
                data['Gender_Age'] = data['Gender'] * data['Age']
            if 'Total_Bilirubin' in data.columns:
                data['Gender_Bilirubin'] = data['Gender'] * data['Total_Bilirubin']
        
        # 创建多变量复合特征
        if all(col in data.columns for col in ['Total_Bilirubin', 'Albumin', 'Age']):
            data['Bilirubin_Albumin_Age'] = data['Total_Bilirubin'] * data['Albumin'] * data['Age']
            data['Bilirubin_Albumin_Ratio'] = data['Total_Bilirubin'] / data['Albumin']
        
        # 确保所有特征都是数值型
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col != self.target_column:  # 不处理目标列
                data[col] = pd.to_numeric(data[col], errors='coerce')
                # 使用中位数填充可能的NaN值
                data[col] = data[col].fillna(data[col].median())
                # 添加标准化特征
                data[f'{col}_normalized'] = (data[col] - data[col].mean()) / data[col].std()
        
        return data
    
    def encode_categorical_features(self, data):
        """对分类特征进行编码"""
        categorical_columns = data.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != self.target_column:  # 不编码目标列
                self.label_encoders[col] = LabelEncoder()
                data[col] = self.label_encoders[col].fit_transform(data[col].astype(str))
        
        # 编码目标列
        self.label_encoders[self.target_column] = LabelEncoder()
        data[self.target_column] = self.label_encoders[self.target_column].fit_transform(data[self.target_column].astype(str))
        
        print("\n目标变量编码后分布：")
        print(data[self.target_column].value_counts())
        
        return data
    
    def validate_features(self, X):
        """验证特征是否都是数值型的"""
        for col in X.columns:
            try:
                X[col] = pd.to_numeric(X[col], errors='raise')
            except Exception as e:
                print(f"警告：特征 {col} 无法转换为数值型: {str(e)}")
                # 如果是分类特征，使用标签编码
                if X[col].dtype == 'object':
                    X[col] = LabelEncoder().fit_transform(X[col].astype(str))
                else:
                    raise ValueError(f"特征 {col} 既不是数值型也不是分类特征")
        return X
    
    def prepare_data(self, data):
        """准备训练数据"""
        # 创建新特征
        data = self.create_features(data)
        
        # 对分类特征进行编码
        data = self.encode_categorical_features(data)
        
        # 分离特征和目标
        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]
        
        # 验证并转换特征
        X = self.validate_features(X)
        
        # 使用递归特征消除进行特征选择
        from sklearn.feature_selection import RFE
        from sklearn.ensemble import RandomForestClassifier
        
        # 首先使用随机森林进行特征重要性评估
        rf = RandomForestClassifier(n_estimators=200, random_state=42)
        rf.fit(X, y)
        
        # 获取特征重要性
        importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        })
        importance = importance.sort_values('importance', ascending=False)
        
        # 只保留重要性大于平均值的特征
        threshold = importance['importance'].mean()
        selected_features = importance[importance['importance'] > threshold]['feature'].tolist()
        X_selected = X[selected_features]
        
        print("\n选择的特征：")
        print(selected_features)
        
        # 使用RFE进一步选择特征
        rfe = RFE(
            estimator=RandomForestClassifier(n_estimators=100, random_state=42),
            n_features_to_select=min(10, len(selected_features)),
            step=1
        )
        X_rfe = rfe.fit_transform(X_selected, y)
        selected_features = X_selected.columns[rfe.support_].tolist()
        
        print("\n最终选择的特征：")
        print(selected_features)
        
        # 应用多项式特征
        X_poly = self.poly.fit_transform(X_rfe)
        
        # 应用PCA
        X_pca = self.pca.fit_transform(X_poly)
        
        # 检查目标变量的分布
        print("\n训练集目标变量分布：")
        print(y.value_counts())
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X_pca, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': selected_features
        }
    
    def get_feature_importance(self, data):
        """获取特征重要性"""
        # 创建新特征
        data = self.create_features(data)
        
        # 对分类特征进行编码
        data = self.encode_categorical_features(data)
        
        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]
        
        # 验证并转换特征
        X = self.validate_features(X)
        
        rf = RandomForestClassifier(n_estimators=200, random_state=42)
        rf.fit(X, y)
        
        importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        })
        importance = importance.sort_values('importance', ascending=False)
        
        return importance

if __name__ == "__main__":
    # 测试数据预处理
    preprocessor = DataPreprocessor()
    data = preprocessor.load_data("indian_liver_patient.csv")
    if data is not None:
        data = preprocessor.clean_data(data)
        processed_data = preprocessor.prepare_data(data)
        print("\n数据预处理完成！") 