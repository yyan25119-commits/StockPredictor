import pandas as pd
import numpy as np
from pathlib import Path

# 项目根目录下的 data 文件夹路径
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_raw(csv_name: str = "stock_000001_2024.csv") -> pd.DataFrame:
    """
    从 data 目录读取原始股票数据 CSV
    要求 CSV 至少包含列：
        Date（作为索引） / Open / High / Low / Close / Volume
    """
    csv_path = DATA_DIR / csv_name
    print(f"读取原始数据：{csv_path}")
    df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date")
    print("原始数据行列：", df.shape)
    print(df.head())
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构造特征 + 目标
    目标：用今天的数据预测“明日收盘价”（target_close_next）
    """
    feat = df.copy()

    # ===== 1. 简单收益率特征 =====
    feat["return_1"] = feat["Close"].pct_change()           # 1 日收益率
    feat["return_3"] = feat["Close"].pct_change(3)          # 3 日收益率
    feat["return_5"] = feat["Close"].pct_change(5)          # 5 日收益率

    # ===== 2. 移动均线特征 =====
    feat["ma_5"] = feat["Close"].rolling(window=5).mean()
    feat["ma_10"] = feat["Close"].rolling(window=10).mean()
    feat["ma_20"] = feat["Close"].rolling(window=20).mean()

    # 均线之间的比值（多空关系）
    feat["ma_5_10_ratio"] = feat["ma_5"] / feat["ma_10"]
    feat["ma_5_20_ratio"] = feat["ma_5"] / feat["ma_20"]

    # ===== 3. 波动率 & 成交量特征 =====
    # 短期波动率：基于收益率的滚动标准差
    feat["volatility_5"] = feat["return_1"].rolling(window=5).std()
    feat["volatility_10"] = feat["return_1"].rolling(window=10).std()

    # 成交量相对 5 日均值的 z-score
    vol_mean_5 = feat["Volume"].rolling(window=5).mean()
    vol_std_5 = feat["Volume"].rolling(window=5).std()
    feat["volume_zscore_5"] = (feat["Volume"] - vol_mean_5) / vol_std_5

    # ===== 4. 目标变量：明日收盘价 =====
    feat["target_close_next"] = feat["Close"].shift(-1)

    # ===== 5. 丢掉前期 rolling 产生的 NaN & 最后一行目标为 NaN 的行 =====
    before_drop = feat.shape
    feat = feat.dropna()
    after_drop = feat.shape
    print(f"丢弃缺失值行数：{before_drop[0] - after_drop[0]} 行")
    print("处理后数据行列：", feat.shape)

    return feat


def save_features(feat: pd.DataFrame, csv_name: str = "stock_000001_2024_features.csv") -> None:
    """
    保存特征数据到 data 目录
    """
    out_path = DATA_DIR / csv_name
    feat.to_csv(out_path, encoding="utf-8-sig")
    print(f"✅ 特征数据已保存到：{out_path}")


if __name__ == "__main__":
    # 1. 读取原始数据
    raw_df = load_raw("stock_000001_2024.csv")

    # 2. 构造特征
    feat_df = make_features(raw_df)

    # 3. 简单看一下前几行
    print("特征数据前 5 行：")
    print(feat_df.head())

    # 4. 保存到 data
    save_features(feat_df)
