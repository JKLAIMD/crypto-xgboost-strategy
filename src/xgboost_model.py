"""
XGBoost模型训练模块
"""
import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os
import json

class XGBoostTrader:
    def __init__(self, config=None):
        self.config = config or self.default_config()
        self.model = None
        self.feature_cols = None
        self.scaler = None
        
(self):
        return    def default_config {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'objective': 'binary:logistic',
            'eval_metric': 'logloss'
        }
    
    def train(self, df, target_col='target_direction_1h', feature_cols=None):
        """训练模型"""
        if feature_cols is None:
            # 自动选择特征
            exclude = ['open', 'high', 'low', 'close', 'volume', 
                      'target_1h', 'target_4h', 'target_8h', 'target_24h',
                      'target_direction_1h', 'target_direction_4h', 
                      'target_direction_8h', 'target_direction_24h',
                      'sma_5', 'sma_10', 'sma_20', 'sma_50', 'sma_100', 'sma_200',
                      'ema_5', 'ema_10', 'ema_20', 'ema_50', 'ema_100', 'ema_200']
            feature_cols = [c for c in df.columns if c not in exclude]
        
        self.feature_cols = feature_cols
        
        # 准备数据
        X = df[feature_cols].values
        y = df[target_col].values
        
        # 时间序列分割（保持时间顺序）
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        print(f"Training set: {len(X_train)}, Test set: {len(X_test)}")
        
        # 训练XGBoost
        self.model = xgb.XGBClassifier(**self.config)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        # 评估
        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, train_pred),
            'test_accuracy': accuracy_score(y_test, test_pred),
            'test_precision': precision_score(y_test, test_pred, zero_division=0),
            'test_recall': recall_score(y_test, test_pred, zero_division=0),
            'test_f1': f1_score(y_test, test_pred, zero_division=0),
        }
        
        print("Model Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        
        return metrics
    
    def predict(self, df):
        """预测"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        X = df[self.feature_cols].values
        proba = self.model.predict_proba(X)[:, 1]
        pred = self.model.predict(X)
        
        return pred, proba
    
    def get_feature_importance(self):
        """获取特征重要性"""
        if self.model is None:
            return None
        
        importance = self.model.feature_importances_
        feat_imp = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feat_imp
    
    def save(self, path):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, f"{path}.model")
        joblib.dump(self.feature_cols, f"{path}.features")
        print(f"Model saved to {path}")
    
    def load(self, path):
        """加载模型"""
        self.model = joblib.load(f"{path}.model")
        self.feature_cols = joblib.load(f"{path}.features")
        print(f"Model loaded from {path}")


if __name__ == "__main__":
    # 测试
    from data_fetcher import DataFetcher
    from feature_engineer import FeatureEngineer
    
    fetcher = DataFetcher()
    df = fetcher.fetch_ohlcv('BTC/USDT', '1h', limit=1000)
    
    engineer = FeatureEngineer()
    df = engineer.add_all_features(df)
    df = df.dropna()
    
    trader = XGBoostTrader()
    metrics = trader.train(df)
    print(metrics)
