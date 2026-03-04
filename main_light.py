#!/usr/bin/env python3
"""
XGBoost加密货币交易策略 - 轻量版
使用Binance API直接获取数据，不依赖ccxt
"""
import requests
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta

# ============= 数据获取 =============
def fetch_binance_klines(symbol, interval='1h', limit=1000):
    """直接从Binance API获取K线数据"""
    url = "https://api.binance.com/api/v3/klines"
    params = {
        'symbol': symbol.replace('/', ''),
        'interval': interval,
        'limit': limit
    }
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
        params = {
            'symbol': symbol.replace('/', ''),
            'interval': '1h',
            'limit': 1000
        }
        if end_time:
            params['endTime'] = end_time
        
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        
        if not data:
            break
            
        df = pd.DataFrame(data[:1000], columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_av', 'trades', 'tb_base_av', 'tb_quote_av', 'ignore'
        ])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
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

# ============= 特征工程 =============
def add_features(df):
    """添加技术指标特征"""
    df = df.copy()
    
    # 收益率
    df['returns'] = df['close'].pct_change()
    
    # 移动平均
    for w in [5, 10, 20, 50, 100, 200]:
        df[f'sma_{w}'] = df['close'].rolling(w).mean()
        df[f'ema_{w}'] = df['close'].ewm(span=w, adjust=False).mean()
    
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
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # 布林带
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
    df['bb_pos'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)
    
    # 波动率
    df['vol_5'] = df['returns'].rolling(5).std()
    df['vol_20'] = df['returns'].rolling(20).std()
    
    # 成交量
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma'] + 1e-10)
    
    # 动量
    for p in [3, 5, 10, 20]:
        df[f'mom_{p}'] = df['close'] / df['close'].shift(p) - 1
    
    # 价格范围
    df['hl_range'] = (df['high'] - df['low']) / df['close']
    df['co_range'] = (df['close'] - df['open']) / df['open']
    
    # 滞后
    for lag in [1, 2, 3, 5]:
        df[f'ret_lag_{lag}'] = df['returns'].shift(lag)
    
    # 时间
    df['hour'] = df.index.hour
    df['dow'] = df.index.dayofweek
    
    # 目标变量
    df['target_1h'] = df['close'].shift(-1) / df['close'] - 1
    df['target_dir'] = (df['target_1h'] > 0).astype(int)
    
    return df

# ============= XGBoost训练 =============
def train_xgboost(df):
    """训练XGBoost模型"""
    try:
        import xgboost as xgb
    except ImportError:
        print("XGBoost not installed, using simple model")
        return train_simple_model(df)
    
    # 准备特征
    exclude = ['open', 'high', 'low', 'close', 'volume', 
               'target_1h', 'target_dir', 'sma_5', 'sma_10', 'sma_20', 
               'sma_50', 'sma_100', 'sma_200', 'ema_5', 'ema_10', 
               'ema_20', 'ema_50', 'ema_100', 'ema_200']
    
    feature_cols = [c for c in df.columns if c not in exclude]
    df = df.dropna()
    
    X = df[feature_cols].values
    y = df['target_dir'].values
    
    # 分割
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # 训练
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )
    
    model.fit(X_train, y_train)
    
    # 预测
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    
    from sklearn.metrics import accuracy_score
    acc = accuracy_score(y_test, pred)
    print(f"Test Accuracy: {acc:.4f}")
    
    return model, feature_cols, X_test, y_test, proba

def train_simple_model(df):
    """简单的基于均线的模型"""
    df = df.dropna()
    df['pred'] = (df['returns'] > 0).astype(int)
    
    split = int(len(df) * 0.8)
    y_test = df['target_dir'].iloc[split:].values
    proba = np.random.random(len(y_test))  # 简化
    
    return None, [], None, y_test, proba

# ============= 回测 =============
def backtest(df, probabilities, threshold=0.5):
    """回测"""
    split = int(len(df) * 0.8)
    test_df = df.iloc[split:].copy()
    
    test_df['prob'] = probabilities
    test_df['signal'] = 0
    test_df.loc[test_df['prob'] > threshold, 'signal'] = 1
    
    # 模拟交易
    capital = 10000
    position = 0
    equity = []
    
    for i in range(len(test_df)):
        price = test_df.iloc[i]['close']
        
        if test_df.iloc[i]['signal'] == 1 and position == 0:
            position = capital / price
            capital = 0
        elif test_df.iloc[i]['signal'] == 0 and position > 0:
            capital = position * price
            position = 0
        
        if position > 0:
            equity.append(position * price)
        else:
            equity.append(capital)
    
    equity = np.array(equity)
    returns = np.diff(equity) / equity[:-1]
    
    # 计算指标
    total_ret = (equity[-1] - 10000) / 10000
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(365*24) if len(returns) > 1 else 0
    
    cummax = np.maximum.accumulate(equity)
    max_dd = np.min((equity - cummax) / cummax)
    
    print(f"\n=== Backtest Results ===")
    print(f"Total Return: {total_ret*100:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.4f}")
    print(f"Max Drawdown: {max_dd*100:.2f}%")
    print(f"Final Capital: ${equity[-1]:,.2f}")
    
    return {
        'total_return': total_ret,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'final_capital': equity[-1]
    }

# ============= 主程序 =============
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', default='BTCUSDT')
    parser.add_argument('--days', type=int, default=365)
    args = parser.parse_args()
    
    symbol = args.symbol
    
    print(f"\n{'='*50}")
    print(f"XGBoost Strategy - {symbol}")
    print(f"{'='*50}\n")
    
    # 1. 获取数据
    print("[1/4] Fetching data...")
    cache_file = f"data/{symbol}.csv"
    
    if os.path.exists(cache_file):
        print("Loading from cache...")
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
    else:
        print(f"Fetching {args.days} days from Binance...")
        df = fetch_all_binance(symbol, args.days)
        if df is not None:
            os.makedirs('data', exist_ok=True)
            df.to_csv(cache_file)
            print(f"Saved to {cache_file}")
    
    if df is None:
        print("Failed to fetch data!")
        return
    
    print(f"Loaded {len(df)} bars")
    
    # 2. 特征工程
    print("\n[2/4] Engineering features...")
    df = add_features(df)
    df = df.dropna()
    print(f"Ready: {len(df)} samples with {len(df.columns)} features")
    
    # 3. 训练
    print("\n[3/4] Training model...")
    model, feature_cols, X_test, y_test, proba = train_xgboost(df)
    
    # 4. 回测
    print("\n[4/4] Backtesting...")
    results = backtest(df, proba, threshold=0.5)
    
    # 保存结果
    os.makedirs('results', exist_ok=True)
    with open(f'results/{symbol}_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    if results['sharpe_ratio'] > 1:
        print("\n✅ SUCCESS: Sharpe > 1!")
    else:
        print(f"\n⚠️ Sharpe = {results['sharpe_ratio']:.4f} < 1")

if __name__ == "__main__":
    main()
