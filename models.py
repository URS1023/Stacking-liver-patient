import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

# 忽略警告
warnings.filterwarnings('ignore')

class BaseModels:
    def __init__(self):
        # 初始化基础模型
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            'xgboost': XGBClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=5,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            ),
            'lightgbm': LGBMClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=5,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1  # 关闭警告信息
            ),
            'catboost': CatBoostClassifier(
                iterations=200,
                learning_rate=0.1,
                depth=5,
                random_seed=42,
                verbose=False
            ),
            'svm': SVC(
                C=1.0,
                kernel='rbf',
                probability=True,
                random_state=42
            ),
            'knn': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance'
            ),
            'logistic_regression': LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42
            )
        }
        
        # 初始化重采样策略
        self.resampler = SMOTE(
            sampling_strategy=0.8,
            random_state=42
        )
        self.undersampler = RandomUnderSampler(
            sampling_strategy=0.9,
            random_state=42
        )
    
    def auto_tune(self, X, y):
        """自动调参"""
        # 定义参数网格
        param_grids = {
            'xgboost': {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
                'subsample': [0.8, 0.9],
                'colsample_bytree': [0.8, 0.9]
            },
            'lightgbm': {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
                'num_leaves': [31, 63],
                'subsample': [0.8, 0.9],
                'colsample_bytree': [0.8, 0.9]
            },
            'catboost': {
                'iterations': [100, 200],
                'depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
                'subsample': [0.8, 0.9],
                'colsample_bylevel': [0.8, 0.9]
            }
        }
        
        # 对每个模型进行网格搜索
        for model_name, param_grid in param_grids.items():
            print(f"\n开始调参 {model_name}...")
            model = self.models[model_name]
            grid_search = GridSearchCV(
                model,
                param_grid,
                cv=5,
                scoring='accuracy',
                n_jobs=-1
            )
            grid_search.fit(X, y)
            print(f"最佳参数: {grid_search.best_params_}")
            print(f"最佳得分: {grid_search.best_score_:.4f}")
            self.models[model_name] = grid_search.best_estimator_

    def train(self, X_train, y_train):
        """训练所有基础模型"""
        trained_models = {}
        for name, model in self.models.items():
            print(f"训练 {name} 模型...")
            try:
                X_resampled, y_resampled = self.resampler.fit_resample(X_train, y_train)
            except ValueError as e:
                print(f"警告：重采样失败，使用原始数据训练 {name} 模型")
                X_resampled, y_resampled = X_train, y_train
            
            model.fit(X_resampled, y_resampled)
            trained_models[name] = model
        return trained_models
    
    def predict(self, models, X):
        """使用所有模型进行预测"""
        predictions = {}
        for name, model in models.items():
            predictions[name] = model.predict_proba(X)[:, 1]
        return predictions

class StackingModel:
    def __init__(self, base_models=None, meta_model=None):
        self.base_models = base_models or [
            ('random_forest', RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)),
            ('gradient_boosting', GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)),
            ('xgboost', XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)),
            ('lightgbm', LGBMClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42, verbose=-1)),
            ('catboost', CatBoostClassifier(iterations=200, learning_rate=0.1, depth=5, random_state=42, verbose=False)),
            ('svm', SVC(probability=True, random_state=42)),
            ('knn', KNeighborsClassifier(n_neighbors=5)),
            ('logistic_regression', LogisticRegression(random_state=42))
        ]
        self.meta_model = meta_model or XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
        self.trained_base_models = {}
        self.trained_meta_model = None
        
    def fit(self, X, y):
        # 训练基础模型
        for name, model in self.base_models:
            try:
                print(f"训练 {name} 模型...")
                model.fit(X, y)
                self.trained_base_models[name] = model
            except Exception as e:
                print(f"训练 {name} 模型时出错: {str(e)}")
                continue
        
        # 获取基础模型的预测
        meta_features = []
        for name, model in self.trained_base_models.items():
            try:
                if hasattr(model, 'predict_proba'):
                    pred = model.predict_proba(X)[:, 1]
                else:
                    pred = model.predict(X)
                meta_features.append(pred)
            except Exception as e:
                print(f"使用 {name} 模型预测时出错: {str(e)}")
                continue
        
        if not meta_features:
            raise ValueError("没有成功训练的基础模型")
            
        # 训练元模型
        print("训练元模型...")
        meta_features = np.column_stack(meta_features)
        self.trained_meta_model = self.meta_model.fit(meta_features, y)
        
    def predict(self, X):
        if not self.trained_meta_model:
            raise ValueError("模型尚未训练")
            
        meta_features = []
        for name, model in self.trained_base_models.items():
            try:
                if hasattr(model, 'predict_proba'):
                    pred = model.predict_proba(X)[:, 1]
                else:
                    pred = model.predict(X)
                meta_features.append(pred)
            except Exception as e:
                print(f"使用 {name} 模型预测时出错: {str(e)}")
                continue
                
        if not meta_features:
            raise ValueError("没有可用的基础模型预测")
            
        meta_features = np.column_stack(meta_features)
        return self.trained_meta_model.predict(meta_features)
        
    def predict_proba(self, X):
        if not self.trained_meta_model:
            raise ValueError("模型尚未训练")
            
        meta_features = []
        for name, model in self.trained_base_models.items():
            try:
                if hasattr(model, 'predict_proba'):
                    pred = model.predict_proba(X)[:, 1]
                else:
                    pred = model.predict(X)
                meta_features.append(pred)
            except Exception as e:
                print(f"使用 {name} 模型预测时出错: {str(e)}")
                continue
                
        if not meta_features:
            raise ValueError("没有可用的基础模型预测")
            
        meta_features = np.column_stack(meta_features)
        return self.trained_meta_model.predict_proba(meta_features)
    
    def evaluate(self, X_test, y_test):
        """评估模型性能"""
        y_pred_proba = self.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return metrics

def cross_validate_stacking(X, y, n_splits=5):
    """交叉验证Stacking模型"""
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    base_models = BaseModels()
    stacking_model = StackingModel(base_models)
    
    cv_scores = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'auc': []
    }
    
    X = np.array(X)
    y = np.array(y)
    
    unique, counts = np.unique(y, return_counts=True)
    print(f"数据集类别分布: {dict(zip(unique, counts))}")
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        print(f"\n训练第 {fold + 1} 折...")
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        unique, counts = np.unique(y_train, return_counts=True)
        print(f"训练集类别分布: {dict(zip(unique, counts))}")
        
        unique, counts = np.unique(y_val, return_counts=True)
        print(f"验证集类别分布: {dict(zip(unique, counts))}")
        
        if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
            print("警告：当前折的类别分布不均衡，跳过此折")
            continue
        
        stacking_model.fit(X_train, y_train)
        metrics = stacking_model.evaluate(X_val, y_val)
        
        for metric, score in metrics.items():
            cv_scores[metric].append(score)
    
    if not any(cv_scores.values()):
        raise ValueError("没有有效的交叉验证分数，请检查数据分布")
    
    avg_scores = {metric: np.mean(scores) for metric, scores in cv_scores.items()}
    return avg_scores 

class WeightedAveragingModel(BaseEstimator, ClassifierMixin):
    def __init__(self, weights=None):
        self.weights = weights
        self.fitted_models = []
        # 优化采样策略
        self.smote = SMOTE(sampling_strategy=0.7, random_state=42)  # 降低过采样比例
        self.rus = RandomUnderSampler(sampling_strategy=0.8, random_state=42)  # 降低欠采样比例

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        from catboost import CatBoostClassifier
        from sklearn.svm import SVC
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.linear_model import LogisticRegression
        
        # 定义模型及其参数
        model_classes = [
            RandomForestClassifier, GradientBoostingClassifier, XGBClassifier,
            LGBMClassifier, CatBoostClassifier, SVC, KNeighborsClassifier, LogisticRegression
        ]
        model_kwargs = [
            {
                "n_estimators": 500,
                "max_depth": 8,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
                "random_state": 42
            },
            {
                "n_estimators": 500,
                "learning_rate": 0.05,
                "max_depth": 6,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
                "subsample": 0.8,
                "random_state": 42
            },
            {
                "n_estimators": 500,
                "learning_rate": 0.05,
                "max_depth": 6,
                "min_child_weight": 2,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "gamma": 0.1,
                "random_state": 42,
                "use_label_encoder": False,
                "eval_metric": "logloss"
            },
            {
                "n_estimators": 500,
                "learning_rate": 0.05,
                "max_depth": 6,
                "num_leaves": 31,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_samples": 20,
                "random_state": 42,
                "verbose": -1
            },
            {
                "iterations": 500,
                "learning_rate": 0.05,
                "depth": 6,
                "l2_leaf_reg": 3,
                "bootstrap_type": "Bernoulli",
                "subsample": 0.8,
                "random_seed": 42,
                "verbose": 0
            },
            {
                "C": 0.1,
                "kernel": "rbf",
                "gamma": "scale",
                "probability": True,
                "random_state": 42
            },
            {
                "n_neighbors": 7,
                "weights": "distance",
                "metric": "minkowski",
                "p": 2
            },
            {
                "C": 0.1,
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": 42
            }
        ]
        
        self.fitted_models = []
        for cls, kwargs in zip(model_classes, model_kwargs):
            try:
                # 应用SMOTE过采样
                X_resampled, y_resampled = self.smote.fit_resample(X, y)
                # 应用随机欠采样
                X_resampled, y_resampled = self.rus.fit_resample(X_resampled, y_resampled)
                
                model = cls(**kwargs)
                model.fit(X_resampled, y_resampled)
                self.fitted_models.append(model)
            except Exception as e:
                print(f"模型训练失败: {str(e)}")
                continue
        
        # 如果没有指定权重，使用基于模型性能的权重
        if self.weights is None:
            # 使用交叉验证分数作为权重
            from sklearn.model_selection import cross_val_score
            weights = []
            for model in self.fitted_models:
                try:
                    scores = cross_val_score(model, X, y, cv=5, scoring='f1')  # 使用F1分数
                    weights.append(scores.mean())
                except:
                    weights.append(0.1)  # 如果交叉验证失败，给予较小的权重
            
            # 归一化权重
            weights = np.array(weights)
            self.weights = weights / weights.sum()
        else:
            self.weights = np.array(self.weights) / np.sum(self.weights)
        
        return self

    def predict_proba(self, X):
        probas = []
        for model in self.fitted_models:
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)
            else:
                if hasattr(model, 'decision_function'):
                    decision = model.decision_function(X)
                    proba = np.vstack([1/(1+np.exp(decision)), 1-1/(1+np.exp(decision))]).T
                else:
                    raise ValueError("模型不支持概率输出")
            if proba.shape[1] == 2:
                probas.append(proba[:, 1])
            else:
                probas.append(proba.ravel())
        probas = np.array(probas)
        weighted_proba = np.average(probas, axis=0, weights=self.weights[:len(probas)])
        return np.vstack([1-weighted_proba, weighted_proba]).T

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] > 0.5).astype(int) 