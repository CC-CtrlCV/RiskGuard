# 操作说明文档

本文档说明如何配置环境、运行代码、修改参数、使用自己的数据，并生成模型、预测、报告和前端看板。

## 1. 环境配置

推荐使用 conda：

```powershell
cd D:\codex_project\New_project_5
conda env create -f environment.yml
conda activate riskguard
```

如果你已经创建过环境：

```powershell
conda activate riskguard
```

也可以使用 pip：

```powershell
python -m pip install -r requirements.txt
```

## 2. 验证安装

```powershell
python -m pytest -q
```

期望输出类似：

```text
17 passed
```

项目已在 `pytest.ini` 中禁用 pytest 缓存插件，避免 Windows 权限导致 `.pytest_cache` warning。

## 3. 运行 demo 训练

### Kaggle schema demo

```powershell
python -m src.models.train --config config/demo.yaml
```

输出：

- `artifacts/demo_model.joblib`
- `reports/demo_predictions.csv`
- `reports/demo_metrics.json`

### Business demo

```powershell
python -m src.models.train --config config/business_demo.yaml
```

输出：

- `artifacts/business_demo_model.joblib`
- `reports/business_demo_predictions.csv`
- `reports/business_demo_metrics.json`

## 4. 运行实验矩阵

### Demo 实验

```powershell
python -m src.models.run_experiments --config config/experiments_demo.yaml
```

输出：

- `reports/demo_experiment_summary.csv`
- `reports/demo_experiment_summary.json`
- 多个 `artifacts/*_model.joblib`
- 多个 `reports/*_metrics.json`
- 多个 `reports/*_predictions.csv`

### Business demo 实验

```powershell
python -m src.models.run_experiments --config config/experiments_business_demo.yaml
```

## 5. 生成解释性报告

```powershell
python -m src.explainability.generate_report --config config/demo.yaml --output-dir reports
```

输出：

- `reports/feature_importance.csv`
- `reports/reason_codes.csv`

指定输出前缀：

```powershell
python -m src.explainability.generate_report --config config/demo.yaml --output-dir reports --output-prefix demo
```

输出：

- `reports/demo_feature_importance.csv`
- `reports/demo_reason_codes.csv`

## 6. 生成 Markdown 模型报告

```powershell
python -m src.reports.build_model_report --summary reports/demo_experiment_summary.csv --reasons reports/demo_creditcard_lightgbm_smote_reason_codes.csv --output reports/model_report.md --dataset-name "Demo Credit Card"
```

## 7. 批量预测自己的交易

```powershell
python -m src.models.predict --model artifacts/demo_model.joblib --input data/raw/demo_creditcard.csv --output reports/scored_transactions.csv
```

输出 CSV 会新增：

- `fraud_score`
- `risk_level`
- `decision`

## 8. 启动前端看板

```powershell
python -m streamlit run app/streamlit_app.py --server.port 8561
```

浏览器打开：

```text
http://localhost:8561
```

## 9. 使用自己的数据

### 数据放在哪里

将 CSV 放到：

```text
data/raw/
```

例如：

```text
data/raw/my_transactions.csv
```

### 修改配置文件

复制一个已有配置：

```powershell
Copy-Item config/business_demo.yaml config/my_data.yaml
```

然后修改：

```yaml
data:
  raw_path: data/raw/my_transactions.csv
  target_col: is_fraud
  time_col: timestamp
  amount_col: amount
  id_col: transaction_id
```

### 字段要求

最低要求：

- 一个二分类目标列，例如 `is_fraud`
- 若使用时间切分，需要时间列
- 至少要有可用于模型训练的数值列

推荐字段：

- `user_id`
- `timestamp`
- `amount`
- `merchant_id`
- `merchant_category`
- `device_id`
- `region`
- `home_region`

如果你的数据有类别型字段但没有被当前特征工程处理，需要先转为数值特征，或扩展 `src/features/build_features.py`。

### 训练自己的数据

```powershell
python -m src.models.train --config config/my_data.yaml
```

## 10. 常用参数说明

### `project`

```yaml
project:
  name: RiskGuard
  random_state: 42
```

- `name`：项目名称。
- `random_state`：随机种子，保证实验可复现。

### `data`

```yaml
data:
  raw_path: data/raw/demo_creditcard.csv
  target_col: Class
  time_col: Time
  amount_col: Amount
  id_col:
```

- `raw_path`：输入 CSV 路径。
- `target_col`：标签列。
- `time_col`：时间列。
- `amount_col`：金额列。
- `id_col`：交易 ID 列，可为空。

### `split`

```yaml
split:
  method: time
  train_size: 0.60
  valid_size: 0.20
  test_size: 0.20
```

- `method`：`time` 或 `stratified`。
- `train_size`：训练集比例。
- `valid_size`：验证集比例。
- `test_size`：测试集比例，当前代码由前两者隐式计算。

### `features`

```yaml
features:
  add_time_amount_features: true
  drop_columns: []
```

- `add_time_amount_features`：是否添加时间和金额衍生特征。
- `drop_columns`：训练前要删除的列。

### `model`

```yaml
model:
  name: lightgbm
  class_weight: balanced
  resampling: none
  n_estimators: 400
  learning_rate: 0.05
  max_depth: -1
```

- `name`：`logistic_regression`、`lightgbm`、`xgboost`。
- `class_weight`：可设为 `balanced` 或空。
- `resampling`：`none`、`smote`、`random_undersample`。
- `n_estimators`：树模型迭代轮数。
- `learning_rate`：学习率。
- `max_depth`：树深度。

### `threshold`

```yaml
threshold:
  max_fpr: 0.005
  review_capacity: 100
  medium_threshold: 0.50
  high_threshold: 0.90
```

- `max_fpr`：低误报策略允许的最大误报率。
- `review_capacity`：人工复核队列容量。
- `medium_threshold`：中风险阈值。
- `high_threshold`：高风险阈值。

### `cost`

```yaml
cost:
  fraud_loss: 500.0
  review_cost: 5.0
  false_block_cost: 50.0
```

- `fraud_loss`：漏掉一笔欺诈的损失。
- `review_cost`：复核一笔交易的成本。
- `false_block_cost`：误拦正常交易的成本。

### `artifacts`

```yaml
artifacts:
  model_path: artifacts/demo_model.joblib
  predictions_path: reports/demo_predictions.csv
  metrics_path: reports/demo_metrics.json
```

控制模型、预测结果、指标文件的输出路径。

## 11. Kaggle 数据下载

把 Kaggle token 放到：

```text
config/kaggle/kaggle.json
```

或使用 Kaggle CLI 登录。然后运行：

```powershell
python -m src.data.download_kaggle --output-dir data/raw
```

注意：`kaggle.json` 和原始大数据文件不要提交到 GitHub。

## 12. 推荐发布前检查

```powershell
python -m pytest -q
python -m src.models.train --config config/demo.yaml
python -m src.explainability.generate_report --config config/demo.yaml --output-dir reports
python -m streamlit run app/streamlit_app.py --server.port 8561
```
