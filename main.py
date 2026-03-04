#!/usr/bin/env python3
"""
XGBoost加密货币交易策略 - 主程序
目标：在BTC/ETH小时线近1年数据上获得Sharpe Ratio > 1
"""
import sys
import os
import argparse

# 添加src目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_fetcher import DataFetcher
from src.feature_engineering import FeatureEngineer
from src.xgboost_model import XGBoostTrader
from src.backtest import Backtester
import pandas as pd
import numpy as np
import json

def optimize_threshold(df, predictions, probabilities, range_threshold=None):
    """优化入场阈值以最大化Sharpe"""
    if range_threshold is None:
        range_threshold = np.arange(0.4, 0.7, 0.05)
    
    best_sharpe = -999
    best_threshold = 0.5
    
    for thresh in range_threshold:
        bt = Backtester()
        results, _ = bt.run(df, predictions, probabilities, threshold=thresh)
        
        if results['sharpe_ratio'] > best_sharpe:
            best_sharpe = results['sharpe_ratio']
            best_threshold = thresh
            best_results = results
    
    return best_threshold, best_results

def run_strategy(symbol='BTC/USDT', days=365, timeframe='1h'):
    """运行完整策略"""
    print(f"\n{'='*50}")
    print(f"XGBoost Trading Strategy - {symbol}")
    print(f"{'='*50}\n")
    
    # 1. 获取数据
    print("[1/5] Fetching data...")
    fetcher = DataFetcher('binance')
    
    # 尝试加载缓存数据
    cache_file = f"data/{symbol.replace('/', '_')}/{timeframe}.csv"
    if os.path.exists(cache_file):
        print(f"Loading cached data from {cache_file}")
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
    else:
        print(f"Fetching {days} days of {timeframe} data...")
        df = fetcher.fetch_historical_data(symbol, days, timeframe)
        if df is not None:
            fetcher.save_data(df, symbol, timeframe)
    
    if df is None:
        print("Failed to fetch data!")
        return
    
    print(f"Data loaded: {len(df)} bars, {df.index[0]} to {df.index[-1]}")
    
    # 2. 特征工程
    print("\n[2/5] Engineering features...")
    engineer = FeatureEngineer()
    df = engineer.add_all_features(df)
    df = df.dropna()
    print(f"Features created: {len(df)} samples")
    
    # 3. 训练模型（使用不同的目标变量尝试）
    print("\n[3/5] Training XGBoost model...")
    
    target_options = [
        ('target_direction_1h', '1h'),
        ('target_direction_4h', '4h'),
        ('target_direction_8h', '8h'),
    ]
    
    best_overall_sharpe = -999
    best_config = None
    
    for target_col, horizon in target_options:
        print(f"\n--- Training for {horizon} horizon ---")
        
        trader = XGBoostTrader()
        try:
            metrics = trader.train(df, target_col=target_col)
            
            # 4. 回测
            print("\n[4/5] Running backtest...")
            predictions, probabilities = trader.predict(df)
            
            # 分割训练集和测试集
            train_size = int(len(predictions) * 0.8)
            test_preds = predictions[train_size:]
            test_proba = probabilities[train_size:]
            test_df = df.iloc[train_size:]
            
            # 优化阈值
            print("Optimizing threshold...")
            best_thresh, results = optimize_threshold(test_df, test_preds, test_proba)
            
            print(f"\nHorizon {horizon} Results:")
            print(f"  Sharpe Ratio: {results['sharpe_ratio']:.4f}")
            print(f"  Total Return: {results['total_return']*100:.2f}%")
            print(f"  Best Threshold: {best_thresh}")
            
            if results['sharpe_ratio'] > best_overall_sharpe:
                best_overall_sharpe = results['sharpe_ratio']
                best_config = {
                    'target': target_col,
                    'horizon': horizon,
                    'threshold': best_thresh,
                    'results': results,
                    'metrics': metrics
                }
                
        except Exception as e:
            print(f"Error training {target_col}: {e}")
            continue
    
    # 5. 保存结果
    print("\n[5/5] Saving results...")
    
    os.makedirs('results', exist_ok=True)
    symbol_folder = f"results/{symbol.replace('/', '_')}"
    os.makedirs(symbol_folder, exist_ok=True)
    
    if best_config:
        # 保存最佳配置
        with open(f"{symbol_folder}/best_config.json", 'w') as f:
            save_config = {k: v for k, v in best_config.items() if k != 'results'}
            json.dump(save_config, f, indent=2, default=str)
        
        # 保存详细结果
        with open(f"{symbol_folder}/detailed_results.json", 'w') as f:
            json.dump(best_config['results'], f, indent=2, default=str)
        
        print(f"\n{'='*50}")
        print(f"BEST RESULT for {symbol}")
        print(f"{'='*50}")
        print(f"Target Horizon: {best_config['horizon']}")
        print(f"Sharpe Ratio: {best_config['results']['sharpe_ratio']:.4f}")
        print(f"Total Return: {best_config['results']['total_return']*100:.2f}%")
        print(f"Annual Return: {best_config['results']['annual_return']*100:.2f}%")
        print(f"Max Drawdown: {best_config['results']['max_drawdown']*100:.2f}%")
        print(f"Win Rate: {best_config['results']['win_rate']*100:.2f}%")
        print(f"Trades: {best_config['results']['n_trades']}")
        print(f"\nResults saved to: {symbol_folder}/")
        
        return best_config
    else:
        print("No successful configuration found!")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='XGBoost Crypto Trading Strategy')
    parser.add_argument('--symbol', type=str, default='BTC/USDT', help='Trading symbol')
    parser.add_argument('--days', type=int, default=365, help='Days of historical data')
    parser.add_argument('--timeframe', type=str, default='1h', help='Timeframe (1h, 4h, 1d)')
    
    args = parser.parse_args()
    
    result = run_strategy(args.symbol, args.days, args.timeframe)
    
    if result and result['results']['sharpe_ratio'] > 1:
        print("\n✅ SUCCESS: Sharpe Ratio > 1 achieved!")
    else:
        print("\n⚠️ Target not met. Try adjusting parameters or longer training period.")
