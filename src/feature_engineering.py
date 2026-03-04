"""
特征工程模块 - 生成技术指标特征
"""
import pandas as pd
import numpy as np

class FeatureEngineer:
    def __init__(self):
        pass
    
    def add_all_features(self, df):
        """添加所有特征"""
        df = df.copy()
        
        # 基础价格特征
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # 移动平均线
        for window in [5, 10, 20, 50, 100, 200]:
            df[f'sma_{window}'] = df['close'].rolling(window).mean()
            df[f'ema_{window}'] = df['close'].ewm(span=window, adjust=False).mean()
            # 价格与均线的比率
            df[f'price_sma_{window}_ratio'] = df['close'] / df[f'sma_{window}']
        
        # RSI
        for window in [7, 14, 21]:
            df[f'rsi_{window}'] = self.calculate_rsi(df['close'], window)
        
        # MACD
        df['macd'], df['macd_signal'], df['macd_hist'] = self.calculate_macd(df['close'])
        
        # 布林带
        df['bb_upper'], df['bb_middle'], df['bb_lower'] = self.calculate_bollinger_bands(df['close'])
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # ATR (Average True Range)
        df['atr'] = self.calculate_atr(df['high'], df['low'], df['close'])
        
        # 波动率
        for window in [5, 10, 20]:
            df[f'volatility_{window}'] = df['returns'].rolling(window).std()
        
        # 成交量特征
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma_20']
        
        # 价格动量
        for period in [3, 5, 10, 20]:
            df[f'momentum_{period}'] = df['close'] / df['close'].shift(period) - 1
        
        # 高低价范围
        df['hl_range'] = (df['high'] - df['low']) / df['close']
        df['co_range'] = (df['close'] - df['open']) / df['open']
        
        # 滞后特征
        for lag in [1, 2, 3, 5, 10]:
            df[f'returns_lag_{lag}'] = df['returns'].shift(lag)
            df[f'volume_ratio_lag_{lag}'] = df['volume_ratio'].shift(lag)
        
        # 时间特征
        df['hour'] = df.index.hour
        df['dayofweek'] = df.index.dayofweek
        
        # 目标变量：未来N小时的收益率
        for horizon in [1, 4, 8, 24]:
            df[f'target_{horizon}h'] = df['close'].shift(-horizon) / df['close'] - 1
        
        # 目标变量：方向（1=涨，0=跌）
        for horizon in [1, 4, 8, 24]:
            df[f'target_direction_{horizon}h'] = (df[f'target_{horizon}h'] > 0).astype(int)
        
        return df
    
    def calculate_rsi(self, prices, period=14):
        """计算RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def calculate_macd(self, prices, fast=12, slow=26, signal=9):
        """计算MACD"""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False).mean()
        macd_hist = macd - macd_signal
        return macd, macd_signal, macd_hist
    
    def calculate_bollinger_bands(self, prices, window=20, num_std=2):
        """计算布林带"""
        middle = prices.rolling(window).mean()
        std = prices.rolling(window).std()
        upper = middle + (std * num_std)
        lower = middle - (std * num_std)
        return upper, middle, lower
    
    def calculate_atr(self, high, low, close, period=14):
        """计算ATR"""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()
        return atr
    
    def prepare_features(self, df, drop_na=True):
        """准备特征列"""
        # 排除目标变量和非特征列
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 
                       'target_1h', 'target_4h', 'target_8h', 'target_24h',
                       'target_direction_1h', 'target_direction_4h', 
                       'target_direction_8h', 'target_direction_24h']
        
        # 只保留技术指标特征
        feature_cols = [col for col in df.columns 
                       if col not in exclude_cols 
                       and not col.startswith('sma_') and not col.startswith('ema_')
                       or col.startswith('price_sma_')]
        
        if drop_na:
            df = df.dropna()
        
        return df, feature_cols


if __name__ == "__main__":
    # 测试
    from data_fetcher import DataFetcher
    fetcher = DataFetcher()
    df = fetcher.fetch_ohlcv('BTC/USDT', '1h', limit=500)
    
    engineer = FeatureEngineer()
    df = engineer.add_all_features(df)
    print(f"Features: {df.columns.tolist()}")
    print(f"Shape: {df.shape}")
