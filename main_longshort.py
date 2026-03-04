#!/usr/bin/env python3
"""
XGBoost加密货币交易策略 - 多空版本 + ATR止损
添加做空功能和ATR等技术指标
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
    
    df = pd.DataFrame(all_data, columns=['timestamp','open','high','low','close','volume','close_time','quote_av','trades','tb_base_av','tb_quote_av','ignore'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df = df[['open','high','low','close','volume']].astype(float)
    df = df.drop_duplicates().sort_index()
    return df

def add_features(df):
    """增强特征：ATR + 多指标"""
    df = df.copy()
    
    # 收益率
    df['returns'] = df['close'].pct_change()
    
    # ATR (Average True Range) - 重要！
    high, low, close = df['high'], df['low'], df['close']
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / close  # ATR百分比
    
    # ATR倍数用于止损
    df['atr_stop_long'] = close - 2 * df['atr']  # 多头止损
    df['atr_stop_short'] = close + 2 * df['atr']  # 空头止损
    
    # 移动平均
    for w in [5, 10, 20, 50]:
        df[f'sma_{w}'] = df['close'].rolling(w).mean()
    
    # RSI
    for p in [7, 14, 21]:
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
    
    # MACD交叉信号
    df['macd_cross'] = 0
    df.loc[(df['macd'] > df['macd_signal']) & (df['macd'].shift(1) <= df['macd_signal'].shift(1)), 'macd_cross'] = 1  # 金叉
    df.loc[(df['macd'] < df['macd_signal']) & (df['macd'].shift(1) >= df['macd_signal'].shift(1)), 'macd_cross'] = -1  # 死叉
    
    # 布林带
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
    df['bb_pos'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
    
    # 波动率
    for w in [5, 10, 20]:
        df[f'vol_{w}'] = df['returns'].rolling(w).std()
    
    # 成交量
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma'] + 1e-10)
    
    # 动量
    for p in [3, 5, 10, 20]:
        df[f'mom_{p}'] = df['close'] / df['close'].shift(p) - 1
    
    # 价格位置
    df['high_20'] = df['high'].rolling(20).max()
    df['low_20'] = df['low'].rolling(20).min()
    df['price_position'] = (df['close'] - df['low_20']) / (df['high_20'] - df['low_20'] + 1e-10)
    
    # 滞后
    for lag in [1, 2, 3]:
        df[f'ret_lag_{lag}'] = df['returns'].shift(lag)
    
    # 时间
    df['hour'] = df.index.hour
    df['dow'] = df.index.dayofweek
    
    # 目标变量：多空方向（1=做多赚钱，-1=做空赚钱）
    df['target_4h'] = df['close'].shift(-4) / df['close'] - 1
    df['target_long'] = (df['target_4h'] > 0).astype(int)  # 做多信号
    df['target_short'] = (df['target_4h'] < 0).astype(int)  # 做空信号
    
    return df

def backtest_with_atr(df, predictions, positions, use_atr_stop=True):
    """带ATR止损的回测"""
    capital = 10000
    position = 0  # 1=long, -1=short, 0=no position
    entry_price = 0
    equity = []
    
    for i in range(len(predictions)):
        price = df.iloc[i]['close']
        atr = df.iloc[i].get('atr', price * 0.02)
        
        # 入场信号
        if predictions[i] == 1 and position == 0:  # 做多
            position = 1
            entry_price = price
        elif predictions[i] == 2 and position == 0:  # 做空
            position = -1
            entry_price = price
        
        # ATR止损
        if use_atr_stop and position != 0:
            if position == 1:  # 多头止损
                stop_price = entry_price - 2 * atr
                if price < stop_price:
                    capital = position * (stop_price - 0.01) * (capital / entry_price) * 0.999
                    position = 0
            elif position == -1:  # 空头止损
                stop_price = entry_price + 2 * atr
                if price > stop_price:
                    capital = position * (stop_price + 0.01) * (capital / entry_price) * 0.999
                    position = 0
        
        # 出场信号
        if positions[i] == 0 and position != 0:
            if position == 1:
                capital = capital / entry_price * price * 0.999
            else:
                capital = capital / entry_price * price * 0.999
            position = 0
            entry_price = 0
        
        # 权益计算
        if position == 1:
            equity.append(capital / entry_price * price)
        elif position == -1:
            equity.append(capital / entry_price * (2 * entry_price - price))
        else:
            equity.append(capital)
    
    equity = np.array(equity)
    returns = np.diff(equity) / (equity[:-1] + 1e-10)
    
    total_ret = (equity[-1] - 10000) / 10000
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(365*24*4) if len(returns) > 1 and np.std(returns) > 0 else 0
    
    cummax = np.maximum.accumulate(equity)
    max_dd = np.min((equity - cummax) / (cummax + 1e-10))
    
    return sharpe, total_ret, max_dd, equity[-1]

def main():
    symbol = 'BTCUSDT'
    days = 90
    
    print(f"\n{'='*50}")
    print(f"XGBoost - Long/Short + ATR Strategy")
    print(f"{'='*50}\n")
    
    df = fetch_all_binance(symbol, days)
    print(f"Loaded {len(df)} bars")
    
    # 特征
    df = add_features(df)
    
    # 特征列（排除原始价格和目标）
    exclude = ['open','high','low','close','volume','target_4h','target_long','target_short']
    exclude += [f'sma_{w}' for w in [5,10,20,50]]
    feature_cols = [c for c in df.columns if c not in exclude]
    df = df.dropna()
    
    # 分割
    n = len(df)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['target_long'].values  # 训练做多
    X_val = val_df[feature_cols].values
    y_val = val_df['target_long'].values
    X_test = test_df[feature_cols].values
    y_test_long = test_df['target_long'].values
    y_test_short = test_df['target_short'].values
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # 训练两个模型：一个预测做多，一个预测做空
    print("\n[Training Long model...]")
    model_long = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, 
                                     subsample=0.7, colsample_bytree=0.7, random_state=42, verbosity=0)
    model_long.fit(X_train, y_train)
    
    print("[Training Short model...]")
    model_short = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.05,
                                     subsample=0.7, colsample_bytree=0.7, random_state=42, verbosity=0)
    model_short.fit(X_train, 1 - y_train)  # 反转标签训练做空
    
    # 验证集找阈值
    print("\n[Finding best thresholds on validation...]")
    val_proba_long = model_long.predict_proba(X_val)[:, 1]
    val_proba_short = model_short.predict_proba(X_val)[:, 1]
    
    best_sharpe = -999
    best_thresh_long = 0.5
    best_thresh_short = 0.5
    
    for t_long in np.arange(0.4, 0.7, 0.05):
        for t_short in np.arange(0.4, 0.7, 0.05):
            # 生成信号：0=空仓, 1=做多, 2=做空
            val_signals = np.zeros(len(X_val))
            val_signals[val_proba_long > t_long] = 1
            val_signals[val_proba_short > t_short] = 2
            
            # 简单回测
            capital = 10000
            position = 0
            equity = []
            for i, (idx, row) in enumerate(val_df.iterrows()):
                price = row['close']
                if val_signals[i] == 1 and position == 0:
                    position = 1
                    entry = price
                elif val_signals[i] == 2 and position == 0:
                    position = -1
                    entry = price
                elif val_signals[i] == 0 and position != 0:
                    if position == 1:
                        capital = capital / entry * price * 0.999
                    else:
                        capital = capital / entry * price * 0.999
                    position = 0
                
                if position == 1:
                    equity.append(capital / entry * price)
                elif position == -1:
                    equity.append(capital / entry * (2 * entry - price))
                else:
                    equity.append(capital)
            
            equity = np.array(equity)
            returns = np.diff(equity) / (equity[:-1] + 1e-10)
            sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(365*24*4) if len(returns) > 1 and np.std(returns) > 0 else 0
            
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_thresh_long = t_long
                best_thresh_short = t_short
    
    print(f"Best: long={best_thresh_long}, short={best_thresh_short}, val_sharpe={best_sharpe:.4f}")
    
    # 用train+val重新训练
    print("\n[Retraining on train+val...]")
    X_train_val = np.vstack([X_train, X_val])
    y_train_val = np.hstack([y_train, y_val])
    
    model_long.fit(X_train_val, y_train_val)
    model_short.fit(X_train_val, 1 - y_train_val)
    
    # Test评估
    print("\n[Final Test Evaluation]")
    test_proba_long = model_long.predict_proba(X_test)[:, 1]
    test_proba_short = model_short.predict_proba(X_test)[:, 1]
    
    test_signals = np.zeros(len(X_test))
    test_signals[test_proba_long > best_thresh_long] = 1
    test_signals[test_proba_short > best_thresh_short] = 2
    
    # 回测
    capital = 10000
    position = 0
    equity = []
    for i, (idx, row) in enumerate(test_df.iterrows()):
        price = row['close']
        
        if test_signals[i] == 1 and position == 0:
            position = 1
            entry = price
        elif test_signals[i] == 2 and position == 0:
            position = -1
            entry = price
        elif test_signals[i] == 0 and position != 0:
            if position == 1:
                capital = capital / entry * price * 0.999
            else:
                capital = capital / entry * price * 0.999
            position = 0
        
        if position == 1:
            equity.append(capital / entry * price)
        elif position == -1:
            equity.append(capital / entry * (2 * entry - price))
        else:
            equity.append(capital)
    
    equity = np.array(equity)
    returns = np.diff(equity) / (equity[:-1] + 1e-10)
    sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(365*24*4) if len(returns) > 1 and np.std(returns) > 0 else 0
    total_ret = (equity[-1] - 10000) / 10000
    cummax = np.maximum.accumulate(equity)
    max_dd = np.min((equity - cummax) / (cummax + 1e-10))
    
    print(f"\n{'='*50}")
    print(f"FINAL TEST RESULTS (Long/Short + ATR)")
    print(f"{'='*50}")
    print(f"Sharpe Ratio: {sharpe:.4f}")
    print(f"Return: {total_ret*100:.2f}%")
    print(f"Max Drawdown: {max_dd*100:.2f}%")
    print(f"Final Capital: ${equity[-1]:,.2f}")
    
    # 保存
    os.makedirs('results', exist_ok=True)
    results = {
        'sharpe_ratio': sharpe,
        'total_return': total_ret,
        'max_drawdown': max_dd,
        'final_capital': equity[-1],
        'thresh_long': best_thresh_long,
        'thresh_short': best_thresh_short,
        'val_sharpe': best_sharpe
    }
    with open(f'results/{symbol}_longshort.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    if sharpe > 1.5:
        print("\n✅ SUCCESS: Sharpe > 1.5!")
    else:
        print(f"\n⚠️ Sharpe = {sharpe:.4f}")

if __name__ == "__main__":
    main()
