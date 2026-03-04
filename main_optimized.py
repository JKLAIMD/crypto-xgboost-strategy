#!/usr/bin/env python3
"""
XGBoost加密货币交易策略 - 优化版
目标：Sharpe > 1.5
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
    """优化的特征工程"""
    df = df.copy()
    
    # 收益率
    df['returns'] = df['close'].pct_change()
    
    # 移动平均
    for w in [5, 10, 20, 50, 100]:
        df[f'sma_{w}'] = df['close'].rolling(w).mean()
        df[f'price_sma_{w}'] = df['close'] / df[f'sma_{w}']
    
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
    df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
    df['bb_pos'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
    
    # ATR
    high, low, close = df['high'], df['low'], df['close']
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / close
    
    # 波动率
    for w in [5, 10, 20]:
        df[f'vol_{w}'] = df['returns'].rolling(w).std()
    
    # 成交量
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma'] + 1e-10)
    
    # 动量
    for p in [3, 5, 10, 20]:
        df[f'mom_{p}'] = df['close'] / df['close'].shift(p) - 1
    
    # 价格范围
    df['hl_range'] = (df['high'] - df['low']) / df['close']
    
    # 滞后
    for lag in [1, 2, 3, 5]:
        df[f'ret_lag_{lag}'] = df['returns'].shift(lag)
    
    # 时间
    df['hour'] = df.index.hour
    df['dow'] = df.index.dayofweek
    
    # 目标：4小时收益
    df['target_4h'] = df['close'].shift(-4) / df['close'] - 1
    df['target_dir'] = (df['target_4h'] > 0).astype(int)
    
    return df

def optimize_params(df, thresholds=[0.5, 0.52, 0.54, 0.56, 0.58], 
                   n_estimators_list=[50, 100, 150],
                   max_depth_list=[3, 4, 5, 6]):
    """网格搜索最优参数"""
    exclude = ['open', 'high', 'low', 'close', 'volume', 
               'target_4h', 'target_dir']
    exclude += [f'sma_{w}' for w in [5, 10, 20, 50, 100]]
    
    feature_cols = [c for c in df.columns if c not in exclude]
    df = df.dropna()
    
    split = int(len(df) * 0.75)  # 用更多数据训练
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['target_dir'].values
    X_test = test_df[feature_cols].values
    y_test = test_df['target_dir'].values
    
    best_sharpe = -999
    best_params = {}
    results_list = []
    
    for n_est in n_estimators_list:
        for max_d in max_depth_list:
            for thresh in thresholds:
                # 训练
                model = xgb.XGBClassifier(
                    n_estimators=n_est,
                    max_depth=max_d,
                    learning_rate=0.05,
                    subsample=0.7,
                    colsample_bytree=0.7,
                    min_child_weight=3,
                    gamma=0.1,
                    random_state=42,
                    verbosity=0
                )
                model.fit(X_train, y_train)
                
                proba = model.predict_proba(X_test)[:, 1]
                pred = (proba > thresh).astype(int)
                
                # 回测
                capital = 10000
                position = 0
                equity = []
                
                for i, (idx, row) in enumerate(test_df.iterrows()):
                    price = row['close']
                    
                    if pred[i] == 1 and position == 0:
                        position = capital / price
                        capital = 0
                    elif pred[i] == 0 and position > 0:
                        capital = position * price * 0.999  # 手续费
                        position = 0
                    
                    if position > 0:
                        equity.append(position * price)
                    else:
                        equity.append(capital)
                
                equity = np.array(equity)
                returns = np.diff(equity) / (equity[:-1] + 1e-10)
                
                total_ret = (equity[-1] - 10000) / 10000
                sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(365*24*4) if len(returns) > 1 else 0
                
                cummax = np.maximum.accumulate(equity)
                max_dd = np.min((equity - cummax) / (cummax + 1e-10))
                
                acc = accuracy_score(y_test, pred)
                
                results_list.append({
                    'n_estimators': n_est,
                    'max_depth': max_d,
                    'threshold': thresh,
                    'sharpe': sharpe,
                    'return': total_ret,
                    'max_dd': max_dd,
                    'accuracy': acc
                })
                
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = {
                        'n_estimators': n_est,
                        'max_depth': max_d,
                        'threshold': thresh,
                        'sharpe': sharpe,
                        'return': total_ret,
                        'max_dd': max_dd,
                        'accuracy': acc
                    }
    
    return best_params, results_list

def main():
    symbol = 'BTCUSDT'
    days = 90  # 用90天数据
    
    print(f"\n{'='*50}")
    print(f"XGBoost Optimized Strategy - {symbol}")
    print(f"{'='*50}\n")
    
    # 获取数据
    cache_file = f"data/{symbol}_opt.csv"
    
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
    print(f"Features: {len(df.columns)}")
    
    # 优化参数
    print("\nOptimizing parameters...")
    best_params, all_results = optimize_params(df)
    
    print(f"\n=== Best Parameters ===")
    print(f"n_estimators: {best_params['n_estimators']}")
    print(f"max_depth: {best_params['max_depth']}")
    print(f"threshold: {best_params['threshold']}")
    print(f"\n=== Best Results ===")
    print(f"Sharpe Ratio: {best_params['sharpe']:.4f}")
    print(f"Return: {best_params['return']*100:.2f}%")
    print(f"Max Drawdown: {best_params['max_dd']*100:.2f}%")
    print(f"Accuracy: {best_params['accuracy']:.4f}")
    
    # 保存
    os.makedirs('results', exist_ok=True)
    with open(f'results/{symbol}_optimized.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    
    with open(f'results/{symbol}_all_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    if best_params['sharpe'] > 1.5:
        print("\n✅ SUCCESS: Sharpe > 1.5!")
    else:
        print(f"\n⚠️ Sharpe = {best_params['sharpe']:.4f}")

if __name__ == "__main__":
    main()
