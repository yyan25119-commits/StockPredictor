# 股票预测系统

一个基于Streamlit的股票价格预测仪表盘。

## 功能
- 实时获取A股数据（采用akshare）
- 机器学习预测（随机森林/线性回归）
- 可视化分析和性能评估
- 支持自定义时间范围和模型参数

## 项目结构

```
StockPredictor/
├── src/
│   ├── app.py                 # 主应用
│   ├── preprocess.py          # 数据预处理
│   ├── models.py              # 模型定义
│   └── get_data_ak.py         # 数据获取
├── data/
│   ├── raw/                   # 原始数据
│   └── processed/             # 处理后的数据
├── models/                    # 保存的模型
├── results/                   # 分析结果
├── requirements.txt           # Python依赖
└── README.md                  # 项目说明
```

## 安装

### 前置要求
- Python 3.8+
- pip

### 步骤

1. 克隆仓库
```bash
git clone https://github.com/你的用户名/StockPredictor.git
cd StockPredictor
```

2. 创建虚拟环境
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Mac/Linux
```

3. 安装依赖
```bash
pip install -r requirements.txt
```

## 使用

启动应用：
```bash
streamlit run src/app.py
```

然后在浏览器中打开 `http://localhost:8501`

## 功能说明

### 数据获取
- 支持A股股票代码（如000001、600519）
- 自动获取指定日期范围的日线数据
- 数据前复权处理

### 特征构造
- 收益率（1日、3日、5日）
- 移动平均线（5日、10日、20日）
- 波动率
- 成交量z-score

### 模型
- **随机森林**: 更强的非线性拟合能力
- **线性回归**: 速度快，适合初步分析

### 指标
- 区间累计收益率
- 最大回撤
- 模型拟合度（R²）

## 部署

### Streamlit Cloud（推荐）
1. 将代码推送到GitHub
2. 访问 https://share.streamlit.io
3. 选择仓库和main文件
4. 自动部署

### 其他部署方式
详见部署文档

## 注意事项
- 首次运行可能需要下载数据，请耐心等待
- 建议使用至少6个月的交易数据以获得更好的预测效果
- 预测结果仅供参考，不构成投资建议

## 许可证
MIT License
