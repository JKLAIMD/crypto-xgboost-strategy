"""
数据获取模块 - 使用CCXT获取交易所数据
"""
import ccxt
import pandas as pd
from datetime import datetime, timedelta
import time
import os

class DataFetcher:
    def __init__(self, exchange_id='binance'):
        self.exchange = getattr(ccxt, exchange_id)()
        self.exchange.enable_rate_limit = True
    
    def fetch_ohlcv(self, symbol, timeframe='1h', since=None, limit=1000):
        """获取K线数据"""
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since, limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            return df
        except Exception as e:
            print(f"Error fetching {symbol}: {e}")
            return None
    
    def fetch_historical_data(self, symbol, days=365, timeframe='1h'):
        """获取历史数据（小时级别）"""
        now = self.exchange.milliseconds()
        since = now - (days * 24 * 60 * 60 * 1000)
        
        all_data = []
        limit = 1000  # CCXT每次最大获取数
        
        while since < now:
            df = self.fetch_ohlcv(symbol, timeframe, since, limit)
            if df is None or df.empty:
                break
            
            all_data.append(df)
            since = int(df.index[-1].timestamp() * 1000) + 1
            
            # 避免触发限流
            time.sleep(self.exchange.rateLimit / 1000)
            
            print(f"Fetched {len(df)} bars, total: {sum(len(d) for d in all_data)}")
        
        if all_data:
            return pd.concat(all_data).drop_duplicates().sort_index()
        return None
    
    def save_data(self, df, symbol, timeframe):
        """保存数据到CSV"""
        folder = f"data/{symbol.replace('/', '_')}"
        os.makedirs(folder, exist_ok=True)
        filename = f"{folder}/{timeframe}.csv"
        df.to_csv(filename)
        print(f"Data saved to {filename}")
        return filename

if __name__ == "__main__":
    fetcher = DataFetcher('binance')
    # 测试获取BTC数据（最近7天）
    df = fetcher.fetch_ohlcv('BTC/USDT', '1h', limit=168)
    print(df.tail())
