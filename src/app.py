from pathlib import Path
import pandas as pd
import numpy as np

import streamlit as st
import akshare as ak

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import plotly.graph_objects as go
def _fmt_date_index_to_col(df: pd.DataFrame, col_name="Date") -> pd.DataFrame:
    out = df.copy()

    # 如果 index 是时间
    if isinstance(out.index, pd.DatetimeIndex):
        out.insert(0, col_name, out.index.strftime("%Y-%m-%d"))
        out = out.reset_index(drop=True)
        return out

    # 如果已经有 Date 列
    if col_name in out.columns:
        out[col_name] = pd.to_datetime(out[col_name], errors="coerce").dt.strftime("%Y-%m-%d")
        return out

    return out
 
def render_dark_table_html(df: pd.DataFrame, precision=2) -> str:
    """输出暗色表格 HTML（隔行变色由CSS负责）"""
    df2 = _fmt_date_index_to_col(df)
    styler = (
        df2.style
        .format(precision=precision)
        .set_table_attributes('class="dark-table"')
    )
    return styler.to_html()

def render_pred_table_html(out_df: pd.DataFrame) -> str:
    """
    预测表：预测 >= 真实 标绿；预测 < 真实 标红
    并把日期格式化成 YYYY-MM-DD
    """
    df2 = _fmt_date_index_to_col(out_df)

    true_col = "真实收盘价"
    pred_col = "预测收盘价"

    # 防御：如果列名不匹配，就直接按原样渲染
    if true_col not in df2.columns or pred_col not in df2.columns:
        styler = (
            df2.style
            .format(precision=2)
            .set_table_attributes('class="dark-table"')
        )
        return styler.to_html()

    def color_pred(row):
        """
        返回一行每个单元格的 CSS 字符串列表（必须是合法 CSS）
        只给“预测收盘价”这一列上色，其它列空字符串
        """
        styles = [""] * len(row)
        try:
            t = float(row[true_col])
            p = float(row[pred_col])
            pred_idx = list(row.index).index(pred_col)
            if p >= t:
                styles[pred_idx] = "color: #39d98a; font-weight: 800;"
            else:
                styles[pred_idx] = "color: #ff5c7a; font-weight: 800;"
        except Exception:
            pass
        return styles

    styler = (
        df2.style
        .format(precision=2)
        .set_table_attributes('class="dark-table"')
        .apply(color_pred, axis=1)
    )
    return styler.to_html()

def dark_table(df: pd.DataFrame):
    return (
        df.style
        .set_table_styles([
            {"selector": "thead th", "props": [
                ("background-color", "rgba(11,16,34,0.95)"),
                ("color", "#E8E8F0"),
                ("border-bottom", "1px solid rgba(255,255,255,0.12)"),
                ("text-align", "left"),
                ("font-weight", "700"),
            ]},
            {"selector": "tbody td", "props": [
                ("background-color", "rgba(255,255,255,0.04)"),
                ("color", "#E8E8F0"),
                ("border-bottom", "1px solid rgba(255,255,255,0.08)"),
            ]},
            {"selector": "table", "props": [
                ("border-collapse", "separate"),
                ("border-spacing", "0"),
                ("border", "1px solid rgba(255,255,255,0.10)"),
                ("border-radius", "14px"),
                ("overflow", "hidden"),
            ]},
        ])
        .format(precision=2)
    )

# =========================
# 页面配置
# =========================
st.set_page_config(
    page_title="股票预测仪表盘",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================
# 黑色卡片主题 CSS（接近你发的那种仪表盘）
# =========================
st.markdown(
    """
<style>
/* 全局背景 */
[data-testid="stAppViewContainer"]{
  background: radial-gradient(1200px 600px at 20% 10%, rgba(142, 91, 255, .18), transparent 60%),
              radial-gradient(900px 500px at 80% 0%, rgba(255, 186, 73, .14), transparent 55%),
              radial-gradient(900px 500px at 60% 90%, rgba(59, 215, 255, .10), transparent 55%),
              #050816;
  color: #E8E8F0;
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
}

/* 去掉顶部空白 */
.block-container { padding-top: 1.2rem; }

/* 顶部导航（仿你截图的 Overview/Records/Analytics） */
.navbar{
  display:flex; align-items:center; justify-content:space-between;
  padding: 12px 18px;
  border-radius: 14px;
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.08);
  backdrop-filter: blur(10px);
  box-shadow: 0 10px 30px rgba(0,0,0,.35);
}
.brand{
  display:flex; align-items:center; gap:10px;
}
.logo{
  width:34px; height:34px; border-radius:50%;
  display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg, #ffba49, #8e5bff);
  color:#0b0f1c; font-weight:800;
}
.brand h3{ margin:0; font-size:18px; font-weight:800; }
.brand p{ margin:0; font-size:12px; opacity:.7; }
.tabs{
  display:flex; gap:10px;
}
.tab{
  padding:6px 12px; border-radius:999px;
  border:1px solid rgba(255,255,255,.12);
  background: rgba(255,255,255,.04);
  font-size:12px; opacity:.9;
}
.tab.active{
  background: linear-gradient(135deg, rgba(255,186,73,.9), rgba(142,91,255,.9));
  color:#0b0f1c; border:none; font-weight:800;
}

/* 卡片 */
.card{
  background: rgba(255,255,255,0.045);
  border: 1px solid rgba(255,255,255,0.09);
  border-radius: 18px;
  padding: 16px 16px;
  box-shadow: 0 14px 40px rgba(0,0,0,.38);
}

/* 指标卡片 */
.metric-title{ font-size: 12px; opacity: .75; margin-bottom: 8px; }
.metric-value{ font-size: 24px; font-weight: 900; letter-spacing: .3px; }
.metric-sub{ font-size: 12px; opacity: .65; margin-top: 6px; }

/* 辅助小字 */
.muted{ opacity:.7; font-size:12px; }

/* =========================
   左侧抽屉导航 + 参数栏
   ========================= */
/* =========================
   固定宽度侧边导航（无抽屉）
   ========================= */
section[data-testid="stSidebar"]{
  background: radial-gradient(300px 260px at 10% 0%, rgba(142,91,255,.16), transparent 65%),
              #050816;
  border-right: 1px solid rgba(255,255,255,0.08);
  padding: 0.8rem 0.6rem !important;

  min-width: 280px !important;
  max-width: 280px !important;
}


/* 导航头部（logo + 标题） */
.side-nav{
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  margin-top: -10px; /* 微调位置 */
}

.side-logo {
  width: 100%;
  display: flex;
  justify-content: flex-start;
  align-items: center;
  margin-top: -60px;
  padding-left: 40px;
}

.side-logo svg {
  width: 60px;  /* 增大图标大小 */
  height: 60px;
  display: block;
  margin-bottom: 20px;
}
}/* 导航标题 */
.side-nav-title{
 font-size: 14px;
  font-weight: 700;
  color: #E8E8F0;
  opacity: 0.9;
  text-align: center;
  margin-top: 60px; /* 微调标题位置 */
}

.nav-item{
  display:flex;
  align-items:center;
  justify-content:center;
  gap:20px;
  width:44px;
  height:44px;
  margin-inline:auto;
  border-radius:999px;
  background:rgba(255,255,255,0.03);
  border:1px solid rgba(255,255,255,0.06);
  cursor:pointer;
  transition:all .16s ease;
}



.nav-item.active{
  background:linear-gradient(135deg,rgba(255,186,73,.95),rgba(142,91,255,.95));
  border-color:transparent;
  color:#0b0f1c;
}

.nav-icon svg{
  width:18px;
  height:18px;
}

.nav-item-label{
  font-size:13px;
  white-space:nowrap;
  opacity:0.9;
}

.nav-item{
  display:flex;
  align-items:center;
  gap:8px;

  /* ✅ 永久拉长后的比例 */
  width:100%;
  justify-content:flex-start;
  padding-inline:10px;

  height:44px;
  margin-inline:auto;
  margin-bottom:16px;
  border-radius:999px;
  background:rgba(255,255,255,0.03);
  border:1px solid rgba(255,255,255,0.06);
  cursor:pointer;

  /* 不需要任何动画 */
  transition:none;
}


/* 参数设置小标题 */
.side-section-title{
  font-size:11px;
  letter-spacing:.12em;
  text-transform:uppercase;
  color:rgba(232,232,240,.6);
  margin:6px 0 4px 4px;
}

/* ===== 彻底移除 Streamlit 顶部白色留白 ===== */
header[data-testid="stHeader"] {
  display: none !important;
}

div[data-testid="stToolbar"] {
  display: none !important;
}

div[data-testid="stDecoration"] {
  display: none !important;
}


/* 日期选择器 */
section[data-testid="stSidebar"] div[data-baseweb="datepicker"] > div {
  background: rgba(255,255,255,0.06) !important;
  border-radius: 14px !important;
  border: 1px solid rgba(255,255,255,0.14) !important;
}

/* 下拉选择框（随机森林 / 线性回归） */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
  background: rgba(255,255,255,0.06) !important;
  border-radius: 14px !important;
  border: 1px solid rgba(255,255,255,0.14) !important;
}

/* 下拉弹出菜单 */
div[role="listbox"] {
  background: #0B1022 !important;
  color: #E8E8F0 !important;
}

/* 滑块背景 */
section[data-testid="stSidebar"] div[data-testid="stSlider"] {
  background: rgba(255,255,255,0.02) !important;
  border-radius: 14px;
  padding: 10px;
}
/* =========================
   Sidebar 输入框彻底暗色化（强覆盖版）
   ========================= */


/* 2) 输入框真正的 input（你现在看到发白，主要是这里没覆盖到） */
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {
  background: transparent !important;
  color: #E8E8F0 !important;
  -webkit-text-fill-color: #E8E8F0 !important;  /* 解决 Chrome 下颜色被覆盖导致“发白” */
  caret-color: #E8E8F0 !important;
}

/* 3) placeholder（占位文字）变成灰白，不要刺眼 */
section[data-testid="stSidebar"] input::placeholder,
section[data-testid="stSidebar"] textarea::placeholder {
  color: rgba(232,232,240,0.45) !important;
  -webkit-text-fill-color: rgba(232,232,240,0.45) !important;
}

/* 4) 日期控件内部文字 */
section[data-testid="stSidebar"] div[data-baseweb="datepicker"] input {
  background: transparent !important;
  color: #E8E8F0 !important;
  -webkit-text-fill-color: #E8E8F0 !important;
}

/* 5) 下拉框显示区域文字 */
section[data-testid="stSidebar"] div[data-baseweb="select"] * {
  color: #E8E8F0 !important;
}

/* 6) 下拉弹层 */
div[role="listbox"] {
  background: #0B1022 !important;
  border: 1px solid rgba(255,255,255,0.14) !important;
}
div[role="option"] {
  color: #E8E8F0 !important;
}

/* 7) 防止某些主题把输入框强行渲染成白底 */
section[data-testid="stSidebar"] .stTextInput,
section[data-testid="stSidebar"] .stDateInput,
section[data-testid="stSidebar"] .stSelectbox {
  background: transparent !important;
}
/* =========================
   精准命中：Sidebar 里的真实 input（你截图的那个）
   ========================= */



/* 兜底：所有 input 默认也变暗（防止以后再加别的输入框） */
input[type="text"],
input[type="number"],
input[type="search"]{
  background: rgba(255,255,255,0.06) !important;
  color: #E8E8F0 !important;
  -webkit-text-fill-color: #E8E8F0 !important;
}

/* placeholder 颜色柔和一点 */
input::placeholder{
  color: rgba(232,232,240,0.45) !important;
  -webkit-text-fill-color: rgba(232,232,240,0.45) !important;
}
/* 聚焦时不要出现白色边框/阴影 */
section[data-testid="stSidebar"] input:focus{
  outline: none !important;
  box-shadow: 0 0 0 2px rgba(142,91,255,0.35) !important;
}
/* ===== DataFrame 表格整体暗色卡片化 ===== */
div[data-testid="stDataFrame"]{
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid rgba(255,255,255,0.12) !important;
  border-radius: 18px !important;
  padding: 8px !important;
}

/* 表格内部背景去掉纯白 */
div[data-testid="stDataFrame"] table{
  background: transparent !important;
  color: #E8E8F0 !important;
}

/* 单元格背景微暗，不刺眼 */
div[data-testid="stDataFrame"] tbody tr td{
  background-color: rgba(5,8,22,0.85) !important;
  border-color: rgba(255,255,255,0.08) !important;
}

/* 表头也暗一点 */
div[data-testid="stDataFrame"] thead tr th{
  background-color: rgba(11,16,34,0.95) !important;
  color: #E8E8F0 !important;
  border-color: rgba(255,255,255,0.12) !important;
}
/* 下载按钮背景卡片化 */
div[data-testid="stDownloadButton"] > button{
  background: rgba(255,255,255,0.06) !important;
  color: #E8E8F0 !important;
  border-radius: 14px !important;
  border: 1px solid rgba(255,255,255,0.14) !important;
  font-weight: 700 !important;
}
/* =========================
   统一暗色输入框（股票代码 + 日期）
   ========================= */

/* 文本输入框：st.text_input 的真正外壳 */
div.stTextInput > div > div > input {
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid rgba(255,255,255,0.14) !important;
  border-radius: 14px !important;
  color: #E8E8F0 !important;
  -webkit-text-fill-color: #E8E8F0 !important;
  padding: 0.65rem 0.9rem !important;
}

/* 日期输入框：st.date_input 的真正外壳 */
div.stDateInput > div > div > input {
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid rgba(255,255,255,0.14) !important;
  border-radius: 14px !important;
  color: #E8E8F0 !important;
  -webkit-text-fill-color: #E8E8F0 !important;
  padding: 0.65rem 0.9rem !important;
}

/* placeholder 文字颜色柔和一点 */
div.stTextInput input::placeholder,
div.stDateInput input::placeholder {
  color: rgba(232,232,240,0.45) !important;
  -webkit-text-fill-color: rgba(232,232,240,0.45) !important;
}
/* ========= 统一所有输入外壳为暗色卡片 ========= */

/* 外层容器：你截图里的 div data-baseweb="input" */
div[data-baseweb="input"]{
  background: rgba(255,255,255,0.00) !important;  /* 变成透明，真正的底色给 base-input 控制 */
  border-radius: 14px !important;
  box-shadow: none !important;
}

/* 真正的白底来源：div data-baseweb="base-input" */
div[data-baseweb="base-input"]{
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid rgba(255,255,255,0.14) !important;
  border-radius: 14px !important;
  box-shadow: none !important;
}

/* 里面的 input：只负责文字，不再给背景色 */
div[data-baseweb="base-input"] > input{
  background: transparent !important;
  color: #E8E8F0 !important;
  -webkit-text-fill-color: #E8E8F0 !important;
  padding: 0.65rem 0.9rem !important;
  border: none !important;
}

/* 占位文字颜色柔和一点 */
div[data-baseweb="base-input"] > input::placeholder{
  color: rgba(232,232,240,0.45) !important;
  -webkit-text-fill-color: rgba(232,232,240,0.45) !important;
}

/* 聚焦时不要出现白色高亮边框 */
div[data-baseweb="base-input"] > input:focus{
  outline: none !important;
  box-shadow: none !important;
}
/* =========================
   侧边栏“获取数据并预测”按钮美化（重点）
   ========================= */

/* 侧边栏按钮（你的 DOM 里是 button kind="secondary"） */
section[data-testid="stSidebar"] button[kind="secondary"]{
  width: 100% !important;                  /* 占满侧边栏 */
  border: none !important;
  border-radius: 999px !important;         /* 胶囊按钮 */
  padding: 0.75rem 1rem !important;
  font-weight: 900 !important;
  letter-spacing: .2px !important;

  color: #0b0f1c !important;
  background: linear-gradient(135deg, rgba(255,186,73,.98), rgba(142,91,255,.98)) !important;

  box-shadow: 0 10px 30px rgba(0,0,0,.45),
              0 0 0 1px rgba(255,255,255,.10) inset !important;

  transition: transform .12s ease, filter .12s ease, box-shadow .12s ease !important;
}

/* 点击手感 */
section[data-testid="stSidebar"] button[kind="secondary"]:active{
  transform: translateY(0px) scale(0.98) !important;
  filter: brightness(0.98) !important;
}

/* =========================
   兜底：所有普通 st.button 也统一风格（可选，但推荐）
   ========================= */
div.stButton > button{
  border: none !important;
  border-radius: 999px !important;
  font-weight: 800 !important;
  color: #0b0f1c !important;
  background: linear-gradient(135deg, rgba(255,186,73,.96), rgba(142,91,255,.96)) !important;
  box-shadow: 0 10px 30px rgba(0,0,0,.40) !important;
}
div.stButton > button:hover{
  filter: brightness(1.05) !important;
}
/* =========================
   ① 主按钮：渐变胶囊（侧边栏 run 按钮）
   ========================= */
section[data-testid="stSidebar"] button[kind="secondary"],
section[data-testid="stSidebar"] button[kind="primary"]{
  width: 100% !important;
  border: none !important;
  border-radius: 999px !important;
  padding: 0.78rem 1.05rem !important;
  font-weight: 900 !important;

  color: #0b0f1c !important;
  background: linear-gradient(135deg, rgba(255,186,73,.98), rgba(142,91,255,.98)) !important;

  box-shadow: 0 10px 30px rgba(0,0,0,.45),
              0 0 0 1px rgba(255,255,255,.10) inset !important;

  transition: transform .12s ease, filter .12s ease, box-shadow .12s ease !important;
}
section[data-testid="stSidebar"] button[kind="secondary"]:hover,
section[data-testid="stSidebar"] button[kind="primary"]:hover{
  filter: brightness(1.05) !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 14px 45px rgba(0,0,0,.55),
              0 0 18px rgba(142,91,255,.25) !important;
}
section[data-testid="stSidebar"] button[kind="secondary"]:active,
section[data-testid="stSidebar"] button[kind="primary"]:active{
  transform: translateY(0px) scale(0.98) !important;
}

/* =========================
   ② 次按钮：暗色描边胶囊（普通 st.button 兜底）
   ========================= */
div.stButton > button{
  border-radius: 999px !important;
  padding: 0.65rem 1rem !important;
  font-weight: 800 !important;

  color: #E8E8F0 !important;
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid rgba(255,255,255,0.14) !important;

  box-shadow: 0 10px 28px rgba(0,0,0,.35) !important;
}
div.stButton > button:hover{
  background: rgba(255,255,255,0.08) !important;
  border-color: rgba(255,255,255,0.20) !important;
}

/* =========================
   ③ 下载按钮：蓝色胶囊（download_button 专属）
   ========================= */
div[data-testid="stDownloadButton"] > button{
  border-radius: 999px !important;
  padding: 0.70rem 1.05rem !important;
  font-weight: 900 !important;

  color: #E8E8F0 !important;
  background: linear-gradient(135deg, rgba(59,215,255,.55), rgba(142,91,255,.35)) !important;
  border: 1px solid rgba(255,255,255,0.16) !important;

  box-shadow: 0 12px 32px rgba(0,0,0,.40) !important;
}
div[data-testid="stDownloadButton"] > button:hover{
  filter: brightness(1.06) !important;
}
/* ===== HTML 表格（Styler输出）专用主题：暗色、圆角、隔行变色 ===== */
table.dark-table{
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 14px;
  overflow: hidden;
  background: rgba(255,255,255,0.03);
}

table.dark-table thead th{
  background: rgba(11,16,34,0.95);
  color: #E8E8F0;
  padding: 10px 12px;
  font-weight: 800;
  border-bottom: 1px solid rgba(255,255,255,0.12);
  text-align: left;
}

table.dark-table tbody td{
  color: #E8E8F0;
  padding: 9px 12px;
  border-bottom: 1px solid rgba(255,255,255,0.06);
}

table.dark-table tbody tr:nth-child(even) td{
  background: rgba(255,255,255,0.035);
}
table.dark-table tbody tr:nth-child(odd) td{
  background: rgba(255,255,255,0.018);
}

/* 红绿高亮（用于预测表） */
td.pos { color: #39d98a !important; font-weight: 800; } /* 绿 */
td.neg { color: #ff5c7a !important; font-weight: 800; } /* 红 */

</style>
""",
    unsafe_allow_html=True,
)

# =========================
# 数据抓取与预处理
# =========================
def fetch_ak_stock(code: str, start_yyyymmdd: str, end_yyyymmdd: str) -> pd.DataFrame:
    """
    A股日线：code 不带后缀，比如 000001、600519
    start/end: 'YYYYMMDD'
    """
    df = ak.stock_zh_a_hist(
        symbol=code,
        period="daily",
        start_date=start_yyyymmdd,
        end_date=end_yyyymmdd,
        adjust="qfq",
    )
    if df is None or df.empty:
        return pd.DataFrame()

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
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()

    feat["return_1"] = feat["Close"].pct_change()
    feat["return_3"] = feat["Close"].pct_change(3)
    feat["return_5"] = feat["Close"].pct_change(5)

    feat["ma_5"] = feat["Close"].rolling(5).mean()
    feat["ma_10"] = feat["Close"].rolling(10).mean()
    feat["ma_20"] = feat["Close"].rolling(20).mean()

    feat["ma_5_10_ratio"] = feat["ma_5"] / feat["ma_10"]
    feat["ma_5_20_ratio"] = feat["ma_5"] / feat["ma_20"]

    feat["volatility_5"] = feat["return_1"].rolling(5).std()
    feat["volatility_10"] = feat["return_1"].rolling(10).std()

    vol_mean_5 = feat["Volume"].rolling(5).mean()
    vol_std_5 = feat["Volume"].rolling(5).std()
    feat["volume_zscore_5"] = (feat["Volume"] - vol_mean_5) / vol_std_5

    # 预测目标：明日收盘价
    feat["target_close_next"] = feat["Close"].shift(-1)

    feat = feat.dropna()
    return feat


def split_time(feat: pd.DataFrame, test_ratio=0.2):
    n = len(feat)
    split = int(n * (1 - test_ratio))
    train = feat.iloc[:split]
    test = feat.iloc[split:]

    feature_cols = [c for c in feat.columns if c != "target_close_next"]
    X_train = train[feature_cols].values
    y_train = train["target_close_next"].values

    X_test = test[feature_cols].values
    y_test = test["target_close_next"].values
    dates_test = test.index

    return X_train, y_train, X_test, y_test, dates_test, feature_cols


def build_model(model_name: str):
    if model_name == "线性回归":
        return LinearRegression()
    else:
        return RandomForestRegressor(
            n_estimators=400,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )


def calc_max_drawdown(close: pd.Series) -> float:
    """
    最大回撤（0~1）
    """
    peak = close.cummax()
    dd = (close / peak) - 1.0
    return float(dd.min())  # 负值


def plot_dark_line(dates, y_true, y_pred, title):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates, y=y_true,
            mode="lines",
            name="真实收盘价",
            line=dict(width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=y_pred,
            mode="lines",
            name="预测收盘价",
            line=dict(width=2, dash="dash"),
        )
    )

    fig.update_layout(
        title=title,
        height=480,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, Noto Sans SC", size=12, color="#E8E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
    )
    return fig
with st.sidebar:
    st.markdown("""
    <div class="side-logo">
    <svg viewBox="0 0 200 200" aria-hidden="true" width="60" height="60">
  <!-- 显示器边框 -->
  <rect x="30" y="20" width="140" height="100" rx="8" fill="none" stroke="#3b82f6" stroke-width="8"/>
  <!-- 显示器底座 -->
  <rect x="70" y="125" width="60" height="12" fill="#3b82f6"/>
  <ellipse cx="100" cy="140" rx="35" ry="8" fill="#3b82f6" opacity="0.3"/>
  
  <!-- 屏幕内的波形线 -->
  <path d="M 45 85 L 60 65 L 75 75 L 90 55 L 105 70 L 120 60 L 135 80 L 150 65" fill="none" stroke="#3b82f6" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
  
  <!-- 美元符号圆圈 -->
  <circle cx="145" cy="35" r="20" fill="#3b82f6"/>
  <text x="145" y="42" text-anchor="middle" font-size="28" font-weight="bold" fill="white">$</text>
  
  <!-- 向上的箭头 -->
  <path d="M 155 25 L 175 5 M 175 5 L 175 20 M 175 5 L 160 5" fill="none" stroke="#3b82f6" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
    </div>
    """, unsafe_allow_html=True)

  

with st.sidebar:
    st.markdown("""
       <!-- 概览 -->
        <div class="nav-item active">
          <span class="nav-icon">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M4 11.5L12 4l8 7.5V20a1 1 0 0 1-1 1h-5v-5h-4v5H5a1 1 0 0 1-1-1v-8.5z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"></path>
            </svg>
          </span>
          <span class="nav-item-label">概览</span>
        </div>""", unsafe_allow_html=True)
    
with st.sidebar:    
    st.markdown("""
        <!-- 记录 -->
        <div class="nav-item">
          <span class="nav-icon">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M6 6.5h12M6 12h12M6 17.5h8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"></path>
            </svg>
          </span>
          <span class="nav-item-label">记录</span>
        </div>
     
        <!-- 分析 -->
        <div class="nav-item">
          <span class="nav-icon">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M4 16l5-6 4 4 7-9" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"></path>
              <path d="M4 19h16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"></path>
            </svg>
          </span>
          <span class="nav-item-label">分析</span>
        </div>

        <!-- 设置 -->
        <div class="nav-item">
          <span class="nav-icon">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="12" cy="12" r="3.2" fill="none" stroke="currentColor" stroke-width="1.6"></circle>
              <path d="M4.8 9.4l1.8-.3a5.7 5.7 0 0 1 1-1.8L7 5.6l1.8-1.8 1.7 1.3a5.7 5.7 0 0 1 2.1 0L16.3 3.8 18 5.6l-1.6 1.7a5.7 5.7 0 0 1 1 1.8l1.8.3v2.6l-1.8.3a5.7 5.7 0 0 1-1 1.8L18 18.4 16.3 20l-1.7-1.3a5.7 5.7 0 0 1-2.1 0L8.8 20 7 18.4l1.6-1.7a5.7 5.7 0 0 1-1-1.8l-1.8-.3z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"></path>
            </svg>
          </span>
          <span class="nav-item-label">设置</span>
        </div>
      </div>
    """, unsafe_allow_html=True)
   


    # 抽屉里的参数设置表单
    st.markdown('<div class="side-section-title">PARAMS</div>', unsafe_allow_html=True)

    code = st.text_input("股票代码（A股，不带后缀）", value="000001")
    start_date = st.date_input("开始日期", value=pd.to_datetime("2024-01-01"))
    end_date = st.date_input("结束日期", value=pd.to_datetime("2024-12-31"))

    model_choice = st.selectbox("选择模型", ["随机森林", "线性回归"])
    test_ratio = st.slider("测试集比例", 0.1, 0.4, 0.2, 0.05)

    run_btn = st.button("🚀 获取数据并预测")



# ===
left, right = st.columns([1.6, 1.0], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 月度走势与预测对比")
    st.markdown('<div class="muted">使用历史特征预测下一交易日收盘价（测试集对比）</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 数据筛选")
    st.markdown(
        f"""
        <div class="muted">
        当前选择：<b>{code}</b><br/>
        日期范围：{start_date} ~ {end_date}<br/>
        模型：{model_choice}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# 下方两列：左边图表区、右边分析区
colA, colB = st.columns([2.4, 0.9], gap="large")


# =========================
# 运行逻辑
# =========================
if run_btn:
    with st.spinner("正在抓取数据并训练模型..."):
        s = pd.to_datetime(start_date).strftime("%Y%m%d")
        e = pd.to_datetime(end_date).strftime("%Y%m%d")

        raw = fetch_ak_stock(code=code.strip(), start_yyyymmdd=s, end_yyyymmdd=e)

        if raw.empty or len(raw) < 80:
            st.error("获取到的数据太少或为空。请检查股票代码/日期范围（建议至少覆盖 6 个月以上交易日）。")
            st.stop()

        feat = make_features(raw)
        if len(feat) < 60:
            st.error("特征构造后可用行数太少（rolling 会丢掉前 20 行左右）。请扩大日期范围。")
            st.stop()

        X_train, y_train, X_test, y_test, dates_test, feature_cols = split_time(feat, test_ratio=test_ratio)

        model = build_model(model_choice)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # 一些更像“仪表盘”的指标
        close = raw["Close"]
        total_return = (close.iloc[-1] / close.iloc[0]) - 1.0
        max_dd = calc_max_drawdown(close)  # 负数
        vol = float(close.pct_change().std() * np.sqrt(252))

    # ============ 顶部指标卡片 ============
    m1, m2, m3 = st.columns(3, gap="large")

    m1.markdown(
        f"""
<div class="card">
  <div class="metric-title">区间累计收益率</div>
  <div class="metric-value">{total_return*100:.2f}%</div>
  <div class="metric-sub">从 {raw.index.min().date()} 到 {raw.index.max().date()}</div>
</div>
""",
        unsafe_allow_html=True,
    )

    m2.markdown(
        f"""
<div class="card">
  <div class="metric-title">最大回撤</div>
  <div class="metric-value">{max_dd*100:.2f}%</div>
  <div class="metric-sub">越接近 0 越好</div>
</div>
""",
        unsafe_allow_html=True,
    )

    m3.markdown(
        f"""
<div class="card">
  <div class="metric-title">模型拟合度（R²）</div>
  <div class="metric-value">{r2:.4f}</div>
  <div class="metric-sub">MSE = {mse:.6f} · 测试集 {len(y_test)} 条</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.write("")

    # ============ 图表 + 分析面板 ============
    with colA:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        fig = plot_dark_line(
            dates_test,
            y_test,
            y_pred,
            title=f"{code} · {model_choice} · 测试集真实 vs 预测",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 原始数据预览（最近 30 行）")
        st.markdown(render_dark_table_html(raw.tail(30)), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with colB:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 本次运行说明")
        st.markdown(
            f"""
- 数据源：akshare（日线，前复权）
- 预测目标：**明日收盘价**
- 特征：收益率、均线、波动率、成交量 z-score 等
- 划分：按时间顺序，测试集比例 **{test_ratio:.0%}**
- 模型：**{model_choice}**
""")
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 预测值导出")
        out_df = pd.DataFrame({"真实收盘价": y_test, "预测收盘价": y_pred}, index=dates_test)
        st.markdown(render_pred_table_html(out_df.tail(20)), unsafe_allow_html=True)
        csv_bytes = out_df.to_csv(encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "⬇️ 下载测试集预测结果 CSV",
            data=csv_bytes,
            file_name=f"{code}_{model_choice}_测试集预测结果.csv",
            mime="text/csv",
        )
        st.markdown("</div>", unsafe_allow_html=True)

else:
    # 初始提示页
    st.markdown(
        """
<div class="card">
  <div class="metric-title">开始使用</div>
  <div class="metric-value">在左侧输入股票代码</div>
  <div class="metric-sub">然后点击 “获取数据并预测”，即可生成黑色卡片仪表盘与预测曲线。</div>
</div>
""",
        unsafe_allow_html=True,
    )
