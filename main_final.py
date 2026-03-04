#!/usr/bin/env python3
"""
XGBoost加密货币交易策略 - 防过拟合版本
正确流程：
1. train set 训练模型
2. validation set 选择阈值和参数
3. test set 仅用于最终报告（不可调参）
"""
import requests
import pandas as pd
import numpy as np
import json
import os
import xgboost as xgb
from sklearn.metrics import accuracy_score

def fetch_all_binance(symbol, days=365):
    all_data = []
    end_time = None
    while len(all_data) < days * 24:
        url = "https://api.binance.com/api/v3/klines"
        params = {'symbol': symbol, 'interval': '1h', 'limit': 1000}
        if end_time: params['endTime'] = end_time
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        if not data: break
        all_data.extend(data)
        end_time = int(data[0][0]) - 1
        if len(data) < 1000: break
    
    if not all_data: return None
    df = pd.DataFrame(all_data, columns=['timestamp','open','high','low','close','volume','close_time','quote_av','trades','tb_base_av','tb_quote_av','ignore'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df = df[['open','high','low','close','volume']].astype(float)
    df = df.drop_duplicates().sort_index()
    return df

def add_features(df):
    df = df.copy()
    df['returns'] = df['close'].pct_change()
    for w in [5, 10, 20, 50]: df[f'sma_{w}'] = df['close'].rolling(w).mean()
    for p in [7, 14]:
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(p).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
        df[f'rsi_{p}'] = 100 - (100 / (1 + gain/(loss+1e-10)))
    ema12, ema26 = df['close'].ewm(span=12, adjust=False).mean(), df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_pos'] = (df['close'] - (df['bb_mid'] - 2*df['bb_std'])) / (4*df['bb_std']+1e-10)
    for w in [5, 10]: df[f'vol_{w}'] = df['returns'].rolling(w).std()
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma']+1e-10)
    for p in [3, 5, 10]: df[f'mom_{p}'] = df['close']/df['close'].shift(p) - 1
    for lag in [1, 2, 3]: df[f'ret_lag_{lag}'] = df['returns'].shift(lag)
    df['hour'], df['dow'] = df.index.hour, df.index.dayofweek
    df['target_4h'] = df['close'].shift(-4) / df['close'] - 1
    df['target_dir'] = (df['target_4h'] > 0).astype(int)
    return df

def backtest(prices, predictions):
    """回测"""
    capital = 10000
    position = 0
    equity = []
    for i, price in enumerate(prices):
        if predictions[i] == 1 and position == 0:
            position = capital / price
            capital = 0
        elif predictions[i] == 0 and position > 0:
            capital = position * price * 0.999
            position = 0
        equity.append(position * price if position > 0 else capital)
    equity = np.array(equity)
    returns = np.diff(equity) / (equity[:-1] + 1e-10)
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(365*24*4) if len(returns) > 1 and np.std(returns) > 0 else 0
    total_ret = (equity[-1] - 10000) / 10000
    cummax = np.maximum.accumulate(equity)
    max_dd = np.min((equity - cummax) / (cummax + 1e-10))
    return sharpe, total_ret, max_dd, equity[-1]

def main():
    symbol = 'BTCUSDT'
    days = 90
    
    print(f"\n{'='*50}")
    print(f"XGBoost - No Overfitting (Proper CV)")
    print(f"{'='*50}\n")
    
    # 获取数据
    df = fetch_all_binance(symbol, days)
    print(f"Loaded {len(df)} bars")
    
    # 特征
    df = add_features(df)
    
    exclude = ['open','high','low','close','volume','target_4h','target_dir'] + [f'sma_{w}' for w in [5,10,20,50]]
    feature_cols = [c for c in df.columns if c not in exclude]
    df = df.dropna()
    
    # 分割: 60% train, 20% val, 20% test
    n = len(df)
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
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"Test period: {test_df.index[0]} to {test_df.index[-1]}")
    
    # ===== Step 1: 在train上训练 =====
    print("\n[Step 1] Training on train set...")
    model = xgb.XGBClassifier(
        n_estimators=50, max_depth=3, learning_rate=0.05,
        subsample=0.7, colsample_bytree=0.7, random_state=42, verbosity=0
    )
    model.fit(X_train, y_train)
    
    # ===== Step 2: 在validation上选择阈值（可调参）=====
    print("[Step 2] Finding best threshold on validation set...")
    val_proba = model.predict_proba(X_val)[:, 1]
    
    best_thresh = 0.5
    best_sharpe_val = -999
    
    for thresh in np.arange(0.4, 0.7, 0.02):
        val_pred = (val_proba > thresh).astype(int)
        prices_val = val_df['close'].values
        sharpe_val, _, _, _ = backtest(prices_val, val_pred)
        
        if sharpe_val > best_sharpe_val:
            best_sharpe_val = sharpe_val
            best_thresh = thresh
    
    print(f"Best threshold: {best_thresh} (val Sharpe: {best_sharpe_val:.4f})")
    
    # ===== Step 3: 用train+val重新训练 =====
    print("\n[Step 3] Retrain on train+val with best threshold...")
    X_train_val = np.vstack([X_train, X_val])
    y_train_val = np.hstack([y_train, y_val])
    
    model_final = xgb.XGBClassifier(
        n_estimators=50, max_depth=3, learning_rate=0.05,
        subsample=0.7, colsample_bytree=0.7, random_state=42, verbosity=0
    )
    model_final.fit(X_train_val, y_train_val)
    
    # ===== Step 4: 仅在test上评估一次（报告用）=====
    print("\n[Step 4] Final evaluation on TEST set (only once!)...")
    test_proba = model_final.predict_proba(X_test)[:, 1]
    test_pred = (test_proba > best_thresh).astype(int)
    
    prices_test = test_df['close'].values
    sharpe_test, ret_test, dd_test, final_cap = backtest(prices_test, test_pred)
    acc_test = accuracy_score(y_test, test_pred)
    
    print(f"\n{'='*50}")
    print(f"FINAL TEST RESULTS (No overfitting!)")
    print(f"{'='*50}")
    print(f"Test Sharpe Ratio: {sharpe_test:.4f}")
    print(f"Test Return: {ret_test*100:.2f}%")
    print(f"Test Max Drawdown: {dd_test*100:.2f}%")
    print(f"Test Accuracy: {acc_test:.4f}")
    print(f"Final Capital: ${final_cap:,.2f}")
    
    # 保存结果
    os.makedirs('results', exist_ok=True)
    results = {
        'sharpe_ratio': sharpe_test,
        'total_return': ret_test,
        'max_drawdown': dd_test,
        'accuracy': acc_test,
        'final_capital': final_cap,
        'best_threshold': best_thresh,
        'val_sharpe': best_sharpe_val
    }
    with open(f'results/{symbol}_final.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    if sharpe_test > 1.5:
        print("\n✅ SUCCESS: Sharpe > 1.5 on unseen test data!")
    else:
        print(f"\n⚠️ Sharpe = {sharpe_test:.4f}")

if __name__ == "__main__":
    main()
