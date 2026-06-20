# 前端页面使用说明

前端页面位于 `app/streamlit_app.py`，使用 Streamlit 构建，用于查看模型预测结果、阈值策略、复核队列、实验结果和原因码。

## 启动方式

```powershell
conda activate riskguard
cd D:\codex_project\New_project_5
python -m streamlit run app/streamlit_app.py --server.port 8561
```

打开：

```text
http://localhost:8561
```

## 页面语言

侧边栏顶部有：

```text
语言 / Language
```

可选择：

- 中文
- English

## 数据来源

页面默认按顺序读取 `reports/` 下已有预测文件，例如：

- `reports/predictions.csv`
- `reports/creditcard_logistic_smote_predictions.csv`
- `reports/business_transactions_demo_logistic_balanced_predictions.csv`
- `reports/demo_predictions.csv`

也可以在侧边栏上传预测 CSV。

上传的预测 CSV 至少需要包含：

- `y_true`
- `fraud_score`

## 侧边栏参数

### 决策阈值

控制手动策略下，多少分以上判为高风险。

### 最大误报率

用于 Low-FPR 策略，系统会在满足最大误报率的候选阈值中选择召回率最高的阈值。

### 人工复核容量

用于 Top-K 复核策略，表示当前复核队列最多容纳多少笔交易。

### 中风险阈值 / 高风险阈值

用于把 `fraud_score` 映射为风险等级：

- 低风险
- 中风险
- 高风险

### 欺诈损失 / 复核成本 / 误拦成本

用于最低成本策略。修改这些值后，策略表和成本曲线会自动更新。

## 顶部指标卡

- `PR-AUC / AP`：排序质量指标，适合不平衡数据。
- `Precision` / `精确率`：预测为欺诈的交易中，真实欺诈比例。
- `Recall` / `召回率`：真实欺诈中被识别出来的比例。
- `FPR`：正常交易被误报为欺诈的比例。
- `Recall@K`：复核容量内覆盖的欺诈比例。

## Strategy / 策略

展示四种策略的对比：

- 手动阈值
- 低误报率策略
- Top-K 复核
- 最低成本策略

表格字段包括：

- threshold
- precision
- recall
- fpr
- tp / fp / fn
- cost

同时展示：

- 欺诈分数分布图
- 风险等级数量
- 阈值成本曲线

## Review Queue / 复核队列

按 `fraud_score` 从高到低排序，显示需要优先人工复核的交易。

复核队列大小由侧边栏的“人工复核容量”控制。

## Experiments / 实验对比

读取实验汇总 CSV，例如：

- `reports/experiment_summary.csv`
- `reports/business_experiment_summary.csv`
- `reports/demo_experiment_summary.csv`

展示不同模型、采样策略和阈值策略的指标对比。

如果包含以下列，会显示柱状图：

- `experiment`
- `average_precision`
- `recall_at_max_fpr`

## Reasons / 原因码

读取 reason codes 文件，例如：

- `reports/reason_codes.csv`
- `reports/creditcard_lightgbm_balanced_reason_codes.csv`
- `reports/business_transactions_demo_logistic_balanced_reason_codes.csv`

用于查看高风险交易的主要风险原因。

## 常见问题

### 页面提示缺少列

上传的 CSV 必须至少包含：

```text
y_true,fraud_score
```

### 页面没有实验结果

先运行：

```powershell
python -m src.models.run_experiments --config config/experiments_demo.yaml
```

### 页面没有原因码

先运行：

```powershell
python -m src.explainability.generate_report --config config/demo.yaml --output-dir reports
```

### 端口被占用

换一个端口：

```powershell
python -m streamlit run app/streamlit_app.py --server.port 8562
```
