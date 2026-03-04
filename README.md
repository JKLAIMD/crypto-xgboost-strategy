# XGBoost 加密货币交易策略

基于机器学习的自动交易策略，使用XGBoost预测价格方向并进行回测。

## 目标

- 在 BTC/ETH 小时线近1年数据上获得 **Sharpe Ratio > 1**

## 策略特点

1. **特征工程**：100+技术指标特征
   - 移动平均线（SMA, EMA）
   - RSI, MACD, 布林带
   - 波动率、动量指标
   - 成交量特征
   - 时间特征

2. **模型训练**：XGBoost分类器
   - 预测未来价格方向（涨/跌）
   - 支持不同时间跨度（1h, 4h, 8h）

3. **回测系统**：
   - 真实手续费模拟
   - 阈值优化
   - 完整性能指标

## 安装

```bash
cd crypto-xgboost-strategy
pip install -r requirements.txt
```

## 使用

```bash
# BTC 1小时线
python main.py --symbol BTC/USDT --days 365 --timeframe 1h

# ETH 1小时线
python main.py --symbol ETH/USDT --days 365 --timeframe 1h

# 自定义参数
python main.py --symbol BTC/USDT --days 180 --timeframe 4h
```

## 输出

- `data/` - 缓存的K线数据
- `results/` - 回测结果
  - `best_config.json` - 最佳配置
  - `detailed_results.json` - 详细指标
  - `*_equity.csv` - 权益曲线

## 性能指标

| 指标 | 说明 |
|------|------|
| Sharpe Ratio | 年化夏普比率（目标>1） |
| Total Return | 总收益率 |
| Annual Return | 年化收益率 |
| Max Drawdown | 最大回撤 |
| Win Rate | 胜率 |
| Profit/Loss | 盈亏比 |

## 策略局限

- 过去表现不代表未来
- 市场结构变化可能导致失效
- 需要持续监控和调优

## License

MIT
