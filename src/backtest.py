"""
回测模块
"""
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

class Backtester:
    def __init__(self, initial_capital=10000, fee=0.001):
        self.initial_capital = initial_capital
        self.fee = fee  # 交易手续费
        self.results = None
    
    def run(self, df, predictions, probabilities, threshold=0.5):
        """运行回测
        
        Args:
            df: 包含价格数据的DataFrame
            predictions: 模型预测信号 (1=做多, 0=空仓)
            probabilities: 预测概率
            threshold: 信号阈值
        """
        df = df.copy()
        df['prediction'] = predictions
        df['probability'] = probabilities
        
        # 初始化
        capital = self.initial_capital
        position = 0  # 持仓数量
        equity = [capital]
        trades = []
        
        # 交易信号
        df['signal'] = 0
        df.loc[df['probability'] > threshold, 'signal'] = 1
        df.loc[df['probability'] < (1-threshold), 'signal'] = -1
        
        # 模拟交易
        for i in range(1, len(df)):
            prev_equity = equity[-1]
            
            # 入场
            if df.iloc[i]['signal'] == 1 and position == 0:
                # 买入
                price = df.iloc[i]['close']
                position = (prev_equity * (1 - self.fee)) / price
                capital = 0
                trades.append({
                    'type': 'buy',
                    'price': price,
                    'index': i,
                    'date': str(df.index[i])
                })
            
            # 出场
            elif df.iloc[i]['signal'] == -1 and position > 0:
                # 卖出
                price = df.iloc[i]['close']
                capital = position * price * (1 - self.fee)
                trades.append({
                    'type': 'sell',
                    'price': price,
                    'index': i,
                    'date': str(df.index[i]),
                    'pnl': capital - prev_equity
                })
                position = 0
            
            # 计算当前权益
            if position > 0:
                current_equity = position * df.iloc[i]['close']
            else:
                current_equity = capital
            
            equity.append(current_equity)
        
        df['equity'] = equity[1:]
        
        # 计算指标
        self.results = self.calculate_metrics(df, trades)
        
        return self.results, df
    
    def calculate_metrics(self, df, trades):
        """计算回测指标"""
        equity = df['equity'].values
        returns = np.diff(equity) / equity[:-1]
        
        # 基础指标
        total_return = (equity[-1] - self.initial_capital) / self.initial_capital
        n_trades = len(trades)
        
        # 年化收益率
        n_days = (df.index[-1] - df.index[0]).days
        annual_return = (1 + total_return) ** (365 / n_days) - 1
        
        # 夏普比率 (假设无风险利率为0)
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(365 * 24)  # 小时频率
        else:
            sharpe_ratio = 0
        
        # 最大回撤
        cummax = np.maximum.accumulate(equity)
        drawdown = (equity - cummax) / cummax
        max_drawdown = np.min(drawdown)
        
        # 胜率
        if n_trades > 0:
            winning_trades = [t for t in trades if t.get('pnl', 0) > 0]
            win_rate = len(winning_trades) / n_trades * 2 if n_trades % 2 == 0 else len(winning_trades) / n_trades
        else:
            win_rate = 0
        
        # 盈亏比
        if n_trades > 0:
            pnls = [t.get('pnl', 0) for t in trades if 'pnl' in t]
            if pnls:
                avg_win = np.mean([p for p in pnls if p > 0]) if any(p > 0 for p in pnls) else 0
                avg_loss = abs(np.mean([p for p in pnls if p < 0])) if any(p < 0 for p in pnls) else 1
                profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0
            else:
                profit_loss_ratio = 0
        else:
            profit_loss_ratio = 0
        
        metrics = {
            'initial_capital': self.initial_capital,
            'final_capital': equity[-1],
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'n_trades': n_trades,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'n_days': n_days
        }
        
        print("\n=== Backtest Results ===")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"Final Capital: ${equity[-1]:,.2f}")
        print(f"Total Return: {total_return*100:.2f}%")
        print(f"Annual Return: {annual_return*100:.2f}%")
        print(f"Sharpe Ratio: {sharpe_ratio:.4f}")
        print(f"Max Drawdown: {max_drawdown*100:.2f}%")
        print(f"Number of Trades: {n_trades}")
        print(f"Win Rate: {win_rate*100:.2f}%")
        print(f"Profit/Loss Ratio: {profit_loss_ratio:.2f}")
        
        return metrics
    
    def save_results(self, metrics, df, path):
        """保存结果"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # 保存指标
        with open(f"{path}_metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # 保存交易记录
        # trades_df = pd.DataFrame(self.results.get('trades', []))
        # trades_df.to_csv(f"{path}_trades.csv", index=False)
        
        # 保存权益曲线
        df[['close', 'equity', 'prediction', 'probability']].to_csv(f"{path}_equity.csv")
        
        print(f"Results saved to {path}")


if __name__ == "__main__":
    # 简单测试
    import numpy as np
    
    # 模拟数据
    dates = pd.date_range('2024-01-01', periods=1000, freq='h')
    df = pd.DataFrame({
        'close': 50000 + np.cumsum(np.random.randn(1000) * 100),
        'volume': np.random.randn(1000) * 1000
    }, index=dates)
    
    # 随机预测
    predictions = np.random.randint(0, 2, 1000)
    probabilities = np.random.random(1000)
    
    bt = Backtester()
    results, _ = bt.run(df, predictions, probabilities)
    print(results)
