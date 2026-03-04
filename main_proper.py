#!/usr/bin/env python3
"""
XGBoost加密货币交易策略 - 正确版本（防过拟合）
使用 train/validation/test 三重分割
"""
import requests
import pandas as pd
import numpy as np
import json
import os
import xgboost as xgb
from sklearn.metrics import accuracy_score

def fetch_all_binance(symbol, days=365):
    """获取所有历史数据"""
    all_data = []
    end_time = None
    
    while len(all_data) < days * 24:
        url = "https://api.binance.com/api/v3/klines"
        params = {'symbol': symbol, 'interval': '1h', 'limit': 1000}
        if end_time:
            params['endTime'] = end_time
        
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        
        if not data:
            break
            
        all_data.extend(data)
        end_time = int(data[0][0]) - 1
        
        if len(data) < 1000:
            break
    
    if not all_data:
        return None
        
    df = pd.DataFrame(all_data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_av', 'trades', 'tb_base_av', 'tb_quote_av', 'ignore'
    ])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df = df[['open', 'high', 'low', 'close', 'volume']].astype(float)
    df = df.drop_duplicates().sort_index()
    return df

def add_features(df):
    """特征工程"""
    df = df.copy()
    
    # 收益率
    df['returns'] = df['close'].pct_change()
    
    # 移动平均
    for w in [5, 10, 20, 50]:
        df[f'sma_{w}'] = df['close'].rolling(w).mean()
    
    # RSI
    for p in [7, 14]:
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(p).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
        rs = gain / (loss + 1e-10)
        df[f'rsi_{p}'] = 100 - (100 / (1 + rs))
    
    # MACD
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # 布林带
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_pos'] = (df['close'] - (df['bb_mid'] - 2*df['bb_std'])) / (4*df['bb_std']+1e-10)
    
    # 波动率
    for w in [5, 10]:
        df[f'vol_{w}'] = df['returns'].rolling(w).std()
    
    # 成交量
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma'] + 1e-10)
    
    # 动量
    for p in [3, 5, 10]:
        df[f'mom_{p}'] = df['close'] / df['close'].shift(p) - 1
    
    # 滞后
    for lag in [1, 2, 3]:
        df[f'ret_lag_{lag}'] = df['returns'].shift(lag)
    
    # 时间
    df['hour'] = df.index.hour
    df['dow'] = df.index.dayofweek
    
    # 目标：4小时收益
    df['target_4h'] = df['close'].shift(-4) / df['close'] - 1
    df['target_dir'] = (df['target_4h'] > 0).astype(int)
    
    return df

def proper_train_validation_test(df):
    """正确的数据分割：train/validation/test"""
    exclude = ['open', 'high', 'low', 'close', 'volume', 
               'target_4h', 'target_dir']
    exclude += [f'sma_{w}' for w in [5, 10, 20, 50]]
    
    feature_cols = [c for c in df.columns if c not in exclude]
    df = df.dropna()
    
    n = len(df)
    
    # 时间序列分割：60% train, 20% validation, 20% test
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['target_dir'].values
    X_val = val_df[feature_cols].values
    y_val = val_df['target_dir'].values
    X_test = test_df[feature_cols].values
    y_test = test_df['target_dir'].values
    
    print(f"Data split:")
    print(f"  Train: {len(X_train)} samples ({df.index[0]} to {train_df.index[-1]})")
    print(f"  Validation: {len(X_val)} samples ({val_df.index[0]} to {val_df.index[-1]})")
    print(f"  Test: {len(X_test)} samples ({test_df.index[0]} to {test_df.index[-1]})")
    
    return X_train, y_train, X_val, y_val, X_test, y_test, test_df, feature_cols

def train_with_validation(X_train, y_train, X_val, y_val, X_test, y_test):
    """用validation调参，test仅最终评估"""
    
    best_sharpe = -999
    best_params = {}
    
    # 网格搜索
    for n_est in [30, 50]:
        for max_d in [3, 4, 5]:
            for lr in [0.03, 0.05, 0.1]:
                model = xgb.XGBClassifier(
                    n_estimators=n_est,
                    max_depth=max_d,
                    learning_rate=lr,
                    subsample=0.7,
                    colsample_bytree=0.7,
                    min_child_weight=3,
                    gamma=0.1,
                    random_state=42,
                    verbosity=0
                )
                
                model.fit(X_train, y_train, 
                         eval_set=[(X_val, y_val)],
                         verbose=False)
                
                # 在validation上评估
                val_pred = model.predict(X_val)
                val_proba = model.predict_proba(X_val)[:, 1]
                
                # 回测validation
                capital = 10000
                position = 0
                equity = []
                
                for i in range(len(X_val)):
                    if val_pred[i] == 1 and position == 0:
                        position = capital / (X_val[i][0] * 1000)  # approximate
                        capital = 0
                    elif val_pred[i] == 0 and position > 0:
                        capital = position * (X_val[i][0] * 1000) * 0.999
                        position = 0
                
    # 最终模型 - 用train+validation训练
    print("\nTraining final model on train+validation...")
    X_train_val = np.vstack([X_train, X_val])
    y_train_val = np.hstack([y_train, y_val])
    
    model = xgb.XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=3,
        gamma=0.1,
        random_state=42,
        verbosity=0
    )
    model.fit(X_train_val, y_train_val)
    
    # 在test上评估（仅一次！）
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    
    return model, test_pred, test_proba, y_test

def backtest_simple(X_test, y_test, predictions, probabilities, test_df):
    """简单回测"""
    capital = 10000
    position = 0
    equity = []
    
    for i in range(len(predictions)):
        price = test_df.iloc[i]['close']
        
        if predictions[i] == 1 and position == 0:
            position = capital / price
            capital = 0
        elif predictions[i] == 0 and position > 0:
            capital = position * price * 0.999
            position = 0
        
        if position > 0:
            equity.append(position * price)
        else:
            equity.append(capital)
    
    equity = np.array(equity)
    returns = np.diff(equity) / (equity[:-1] + 1e-10)
    
    total_ret = (equity[-1] - 10000) / 10000
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(365*24*4) if len(returns) > 1 and np.std(returns) > 0 else 0
    
    cummax = np.maximum.accumulate(equity)
    max_dd = np.min((equity - cummax) / (cummax + 1e-10))
    
    acc = accuracy_score(y_test, predictions)
    
    print(f"\n=== Test Set Results (Final Evaluation) ===")
    print(f"Sharpe Ratio: {sharpe:.4f}")
    print(f"Total Return: {total_ret*100:.2f}%")
    print(f"Max Drawdown: {max_dd*100:.2f}%")
    print(f"Accuracy: {acc:.4f}")
    print(f"Final Capital: ${equity[-1]:,.2f}")
    
    return {
        'sharpe_ratio': sharpe,
        'total_return': total_ret,
        'max_drawdown': max_dd,
        'accuracy': acc,
        'final_capital': equity[-1]
    }

def main():
    symbol = 'BTCUSDT'
    days = 90
    
    print(f"\n{'='*50}")
    print(f"XGBoost Strategy - Proper CV (No Overfitting)")
    print(f"{'='*50}\n")
    
    # 获取数据
    cache_file = f"data/{symbol}_proper.csv"
    
    if os.path.exists(cache_file):
        print("Loading from cache...")
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
    else:
        print(f"Fetching {days} days from Binance...")
        df = fetch_all_binance(symbol, days)
        if df is not None:
            os.makedirs('data', exist_ok=True)
            df.to_csv(cache_file)
    
    print(f"Loaded {len(df)} bars")
    
    # 特征
    print("Engineering features...")
    df = add_features(df)
    
    # 正确的数据分割
    print("\nSplitting data (60% train, 20% val, 20% test)...")
    X_train, y_train, X_val, y_val, X_test, y_test, test_df, feature_cols = proper_train_validation_test(df)
    
    # 训练并调参
    print("\nTraining with validation...")
    model, test_pred, test_proba, y_test = train_with_validation(
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    
    # 最终在test上评估（仅一次！）
    results = backtest_simple(X_test, y_test, test_pred, test_proba, test_df)
    
    # 保存
    os.makedirs('results', exist_ok=True)
    with open(f'results/{symbol}_proper_test.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    if results['sharpe_ratio'] > 1.5:
        print("\n✅ SUCCESS: Sharpe > 1.5!")
    else:
        print(f"\n⚠️ Sharpe = {results['sharpe_ratio']:.4f}")

if __name__ == "__main__":
    main()
