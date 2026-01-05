import akshare as ak
import pandas as pd
import matplotlib.pyplot as plt
import os


def download_stock_ak(code="000001", start_date="20240101", end_date="20241231"):
    """
    使用 akshare 获取 A 股日 K 线数据
    code: 股票代码，不带后缀，例如 '000001'
    start_date, end_date: 格式 'YYYYMMDD'
    """
    # sz 上证、sz 深证，akshare 会自动判断
    df = ak.stock_zh_a_hist(
        symbol=code,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",   # 前复权，方便做分析
    )
    print("原始数据前 5 行：")
    print(df.head())
    return df


def transform_to_standard(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    把 akshare 的列名，转换成我们后续统一使用的格式：
    index: 日期 DatetimeIndex
    columns: Open, High, Low, Close, Volume
    """
    df = df_raw.copy()

    # ak 原始列一般是：['日期','开盘','收盘','最高','最低','成交量',...]
    df = df.rename(
        columns={
            "日期": "Date",
            "开盘": "Open",
            "收盘": "Close",
            "最高": "High",
            "最低": "Low",
            "成交量": "Volume",
        }
    )

    # 转换日期为索引
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")

    # 只保留我们需要的列
    df = df[["Open", "High", "Low", "Close", "Volume"]]

    return df


if __name__ == "__main__":
    # 1. 获取数据（比如平安银行 000001）
    raw = download_stock_ak(
        code="000001",  # 你可以换成自己喜欢的股票代码
        start_date="20240101",
        end_date="20251231",
    )

    if raw.empty:
        print("⚠️ akshare 未获取到数据，请检查代码或日期范围")
    else:
        df = transform_to_standard(raw)

        os.makedirs("../data", exist_ok=True)
        csv_path = "../data/stock_000001_2024.csv"
        df.to_csv(csv_path, encoding="utf-8-sig")
        print(f"✅ 已保存到 {csv_path}，共 {len(df)} 行")

        # 2. 画一张收盘价折线图
        plt.figure(figsize=(10, 4))
        plt.plot(df.index, df["Close"])
        plt.title("000001 Close Price (akshare)")
        plt.xlabel("Date")
        plt.ylabel("Close Price")
        plt.tight_layout()
        plt.show()
