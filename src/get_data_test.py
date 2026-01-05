import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def download_stock(symbol="AAPL", start="2023-01-01", end="2024-12-31"):
    """
    优先尝试在线下载，如果被限流/失败，就返回空 DataFrame
    """
    print(f"尝试下载股票数据: {symbol} {start}~{end}")
    try:
        data = yf.download(
            symbol,
            start=start,
            end=end,
            progress=False,
            group_by="column",  # 避免多层列索引
        )
    except Exception as e:
        print("❌ 下载时出现异常：", e)
        return pd.DataFrame()

    print("原始数据形状：", data.shape)

    # 处理多重列索引，保留第一层（Adj Close, Close...）
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    print("列名：", data.columns)

    return data


def generate_fake_stock(start="2024-01-01", periods=200):
    """
    生成一份模拟股票数据，保证后续画图 & 建模可以继续
    """
    print("⚠️ 在线数据获取失败，使用模拟数据代替。")
    dates = pd.date_range(start=start, periods=periods, freq="B")  # 交易日
    prices = 100 + np.cumsum(np.random.normal(0, 1, size=len(dates)))
    high = prices + np.random.uniform(0, 2, size=len(dates))
    low = prices - np.random.uniform(0, 2, size=len(dates))
    open_ = prices + np.random.uniform(-1, 1, size=len(dates))
    volume = np.random.randint(100000, 2000000, size=len(dates))

    df = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": prices,
            "Adj Close": prices,
            "Volume": volume,
        },
        index=dates,
    )
    return df


if __name__ == "__main__":
    # 1. 尝试在线下载（你可以把代码换成 000001.SS / 0700.HK 等）
    df = download_stock(symbol="AAPL", start="2023-01-01", end="2024-12-31")

    # 如果下载失败或被限流，就用模拟数据
    if df.empty:
        df = generate_fake_stock()

    # 2. 保存到 data 文件夹
    df.to_csv("../data/stock_demo.csv")
    print("数据已保存到 data/stock_demo.csv，行数：", len(df))

    # 3. 绘制收盘价折线图
    plt.figure(figsize=(10, 4))
    plt.plot(df.index, df["Close"])
    plt.title("Demo Stock Close Price")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.tight_layout()
    plt.show()
