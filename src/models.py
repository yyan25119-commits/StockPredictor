from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

plt.rcParams["font.sans-serif"] = ["SimHei"]  # 黑体，中文
plt.rcParams["axes.unicode_minus"] = False    # 负号正常显示

# 路径设定
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def load_features(csv_name: str = "stock_000001_2024_features.csv") -> pd.DataFrame:
    path = DATA_DIR / csv_name
    print(f"读取特征数据：{path}")
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    print("特征数据形状：", df.shape)
    return df


def train_test_split_time(df: pd.DataFrame, test_ratio: float = 0.2):
    """
    按时间顺序划分训练集和测试集，避免“信息泄露”
    """
    n = len(df)
    split_idx = int(n * (1 - test_ratio))

    df_train = df.iloc[:split_idx]
    df_test = df.iloc[split_idx:]

    print(f"训练集：{df_train.shape}, 测试集：{df_test.shape}")

    # 特征列：除目标列外的所有列
    feature_cols = [c for c in df.columns if c != "target_close_next"]

    X_train = df_train[feature_cols].values
    y_train = df_train["target_close_next"].values

    X_test = df_test[feature_cols].values
    y_test = df_test["target_close_next"].values

    dates_test = df_test.index  # 用来画图

    return X_train, X_test, y_train, y_test, feature_cols, dates_test


def evaluate_and_plot(
    model_name: str,
    dates_test,
    y_test,
    y_pred,
):
    """
    评估指标 + 画真实 vs 预测折线图
    """
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n===== {model_name} 评估结果 =====")
    print(f"均方误差 MSE: {mse:.6f}")
    print(f"决定系数 R²: {r2:.6f}")

    # 折线图：真实 vs 预测
    plt.figure(figsize=(10, 4))
    plt.plot(dates_test, y_test, label="真实收盘价", linewidth=1.8)
    plt.plot(dates_test, y_pred, label="预测收盘价", linewidth=1.8, linestyle="--")

    plt.title(f"{model_name} 测试集预测效果", fontsize=14)
    plt.xlabel("日期")
    plt.ylabel("价格")

    # ✅ 去掉图例边框（你说的“方框”就是它）
    plt.legend(frameon=False)

    plt.tight_layout()
    img_path = RESULTS_DIR / f"{model_name}_预测结果.png"
    plt.savefig(img_path, dpi=150)
    plt.close()
    print(f"{model_name} 图已保存到：{img_path}")

    return mse, r2

def train_models():
    # 1. 读取特征数据
    df = load_features()

    # 2. 时间序列划分训练/测试集
    X_train, X_test, y_train, y_test, feature_cols, dates_test = train_test_split_time(df)

    # ========== 模型一：线性回归 ==========
    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_train)
    y_pred_lin = lin_reg.predict(X_test)

    # 评估 & 画图
    mse_lin, r2_lin = evaluate_and_plot(
        "线性回归模型",
        dates_test,
        y_test,
        y_pred_lin,
    )

    # 保存模型
    lin_path = MODELS_DIR / "linear_reg.pkl"
    joblib.dump(lin_reg, lin_path)
    print(f"线性回归模型已保存到：{lin_path}")

    # ========== 模型二：随机森林回归 ==========
    rf_reg = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        random_state=42,
        n_jobs=-1,
    )
    rf_reg.fit(X_train, y_train)
    y_pred_rf = rf_reg.predict(X_test)

    # 评估 & 画图
    mse_rf, r2_rf = evaluate_and_plot(
        "随机森林回归模型",
        dates_test,
        y_test,
        y_pred_rf,
    )

    # 保存模型
    rf_path = MODELS_DIR / "rf_reg.pkl"
    joblib.dump(rf_reg, rf_path)
    print(f"随机森林模型已保存到：{rf_path}")

    # 在终端汇总输出
    print("\n===== 模型对比（测试集）=====")
    print(f"LinearRegression:      MSE = {mse_lin:.6f}, R^2 = {r2_lin:.6f}")
    print(f"RandomForestRegressor: MSE = {mse_rf:.6f}, R^2 = {r2_rf:.6f}")


if __name__ == "__main__":
    train_models()
