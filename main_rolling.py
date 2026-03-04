#!/usr/bin/env python3
"""
XGBoost加密货币交易策略 - 滚动窗口优化版
使用滚动窗口训练，适应市场变化
"""
import requests
import pandas as pd
import numpy as np
import json
import os

def fetch_binance_klines(symbol, limit=1000):
    """直接从Binance API获取K线数据"""
    url = "https://api.binance.com/api/v3/klines"
    params = {'symbol': symbol, 'interval': '1h', 'limit': limit}
    resp = requests.get(url, params=params, timeout=10)
    data = resp.json()
    
    df = pd.DataFrame(data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_av', 'trades', 'tb_base_av', 'tb_quote_av', 'ignore'
    ])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df = df[['open', 'high', 'low', 'close', 'volume']].astype(float)
    return df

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
        
        print(f"Fetched {len(data)} bars, total: {len(all_data)}")
        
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
    """添加技术指标特征"""
    df = df.copy()
    
    # 收益率
    df['returns'] = df['close'].pct_change()
    
    # 移动平均
    for w in [5, 10, 20, 50]:
        df[f'sma_{w}'] = df['close'].rolling(w).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    
    # 布林带
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_pos'] = (df['close'] - df['bb_mid'] - 2 * df['bb_std']) / (4 * df['bb_std'] + 1e-10)
    
    # 波动率
    df['vol_5'] = df['returns'].rolling(5).std()
    
    # 成交量
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma'] + 1e-10)
    
    # 动量
    df['mom_5'] = df['close'] / df['close'].shift(5) - 1
    df['mom_20'] = df['close'] / df['close'].shift(20) - 1
    
    # 滞后
    for lag in [1, 2, 3]:
        df[f'ret_lag_{lag}'] = df['returns'].shift(lag)
    
    # 时间
    df['hour'] = df.index.hour
    df['dow'] = df.index.dayofweek
    
    # 目标变量 - 4小时 horizon更稳定
    df['target_4h'] = df['close'].shift(-4) / df['close'] - 1
    df['target_dir'] = (df['target_4h'] > 0).astype(int)
    
    return df

def train_and_backtest_rolling(df, train_window=2000, test_window=500):
    """滚动窗口训练和回测"""
    import xgboost as xgb
    from sklearn.metrics import accuracy_score
    
    # 特征
    exclude = ['open', 'high', 'low', 'close', 'volume', 
               'target_4h', 'target_dir', 'sma_5', 'sma_10', 'sma_20', 'sma_50']
    
    feature_cols = [c for c in df.columns if c not in exclude]
    df = df.dropna()
    
    all_equity = []
    all_predictions = []
    all_actuals = []
    
    total_tests = (len(df) - train_window) // test_window
    
    for i in range(0, len(df) - train_window - test_window, test_window):
        train_df = df.iloc[i:i+train_window]
        test_df = df.iloc[i+train_window:i+train_window+test_window]
        
        X_train = train_df[feature_cols].values
        y_train = train_df['target_dir'].values
        X_test = test_df[feature_cols].values
        y_test = test_df['target_dir'].values
        
        # 训练
        model = xgb.XGBClassifier(
            n_estimators=50,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=42,
            verbosity=0
        )
        model.fit(X_train, y_train)
        
        # 预测
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba > 0.52).astype(int)  # 略高的阈值减少交易
        
        all_predictions.extend(pred)
        all_actuals.extend(y_test)
        
        # 回测这段
        capital = 10000
        position = 0
        equity = []
        
        for j, (idx, row) in enumerate(test_df.iterrows()):
            price = row['close']
            
            if pred[j] == 1 and position == 0:
                position = capital / price
                capital = 0
            elif pred[j] == 0 and position > 0:
                capital = position * price
                position = 0
            
            if position > 0:
                equity.append(position * price)
            else:
                equity.append(capital)
        
        all_equity.extend(equity)
        
        print(f"Window {i//test_window + 1}/{total_tests}: acc={accuracy_score(y_test, pred):.3f}")
    
    # 计算整体指标
    equity = np.array(all_equity)
    returns = np.diff(equity) / (equity[:-1] + 1e-10)
    
    total_ret = (equity[-1] - 10000) / 10000
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(365*24)
    
    cummax = np.maximum.accumulate(equity)
    max_dd = np.min((equity - cummax) / (cummax + 1e-10))
    
    acc = accuracy_score(all_actuals, all_predictions)
    
    print(f"\n=== Rolling Window Results ===")
    print(f"Total Return: {total_ret*100:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.4f}")
    print(f"Max Drawdown: {max_dd*100:.2f}%")
    print(f"Accuracy: {acc:.4f}")
    print(f"Final Capital: ${equity[-1]:,.2f}")
    
    return {
        'total_return': total_ret,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'accuracy': acc,
        'final_capital': equity[-1]
    }

def main():
    symbol = 'BTCUSDT'
    days = 365
    
    print(f"\n{'='*50}")
    print(f"XGBoost Rolling Window Strategy - {symbol}")
    print(f"{'='*50}\n")
    
    # 获取数据
    cache_file = f"data/{symbol}_rolling.csv"
    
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
    
    # 滚动回测
    print("Running rolling window backtest...")
    results = train_and_backtest_rolling(df, train_window=2000, test_window=500)
    
    # 保存
    os.makedirs('results', exist_ok=True)
    with open(f'results/{symbol}_rolling_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    if results['sharpe_ratio'] > 1:
        print("\n✅ SUCCESS: Sharpe > 1!")
    else:
        print(f"\n⚠️ Sharpe = {results['sharpe_ratio']:.4f} < 1")

if __name__ == "__main__":
    main()
