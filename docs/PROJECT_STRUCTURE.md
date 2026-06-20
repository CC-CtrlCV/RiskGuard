# 项目结构与逐文件说明

本文档说明 RiskGuard 每个文件夹和每个代码文件的作用，方便新使用者快速理解项目。

## 根目录

| 路径 | 作用 |
|---|---|
| `README.md` | GitHub 首页说明，介绍项目功能、技术栈、快速开始和文档入口。 |
| `LICENSE` | MIT 开源许可证。 |
| `CONTRIBUTING.md` | 贡献指南，说明开发、测试和提交规范。 |
| `environment.yml` | conda 环境配置文件。 |
| `requirements.txt` | pip 依赖文件。 |
| `pytest.ini` | pytest 配置，禁用缓存插件，避免 Windows 权限 warning。 |
| `.gitignore` | Git 忽略规则，排除缓存、模型、报告、私有数据和本地环境。 |
| `.github/workflows/tests.yml` | GitHub Actions 测试流程，push 和 pull request 时运行 pytest。 |

## 文件夹总览

| 文件夹 | 作用 |
|---|---|
| `app/` | Streamlit 前端看板。 |
| `config/` | 训练、实验、数据和阈值配置。 |
| `config/kaggle/` | Kaggle 凭证说明，真实凭证不应提交。 |
| `data/` | 数据目录。 |
| `data/raw/` | 原始 CSV 数据和 demo 数据。 |
| `docs/` | 项目说明、使用说明、前端说明、技术说明和结构说明。 |
| `notebooks/` | 预留 notebook 分析目录。 |
| `src/` | 核心 Python 源代码。 |
| `src/data/` | 数据加载、校验、下载、demo 数据生成。 |
| `src/features/` | 特征工程。 |
| `src/models/` | 模型训练、实验矩阵、批量预测。 |
| `src/evaluation/` | 指标、阈值和成本分析。 |
| `src/explainability/` | SHAP / reason code / 特征重要性。 |
| `src/reports/` | Markdown 模型报告生成。 |
| `src/utils/` | 配置和日志工具。 |
| `tests/` | 单元测试。 |
| `artifacts/` | 训练后模型文件输出目录，属于生成物，默认不建议提交。 |
| `reports/` | 指标、预测、解释、实验汇总输出目录，属于生成物，默认不建议提交。 |
| `tmp/` | 临时文件目录，默认不提交。 |

## 本地工具目录

| 文件夹 | 作用 |
|---|---|
| `.git/` | Git 元数据目录，不需要人工编辑。 |
| `.idea/` | JetBrains IDE 本地配置，默认不提交。 |
| `.vscode/` | VS Code 本地配置，默认不提交。 |
| `.agents/` | 本地工具/代理运行信息，默认不提交。 |
| `.pytest_cache/` | pytest 默认缓存目录，当前项目已禁用缓存插件，默认不提交。 |
| `.github/` | GitHub 项目自动化配置目录，当前用于存放 Actions workflow。 |

## `app/`

### `app/streamlit_app.py`

Streamlit 前端入口。主要功能：

- 中英文切换。
- 加载预测 CSV。
- 调整决策阈值、最大 FPR、人工复核容量、成本参数。
- 展示 PR-AUC、Precision、Recall、FPR、Recall@K。
- 展示策略对比表。
- 展示欺诈分数分布和成本曲线。
- 展示人工复核队列。
- 展示实验结果对比。
- 展示 reason codes。

运行命令：

```powershell
python -m streamlit run app/streamlit_app.py --server.port 8561
```

## `config/`

### `config/config.yaml`

默认 Kaggle 信用卡欺诈数据配置。使用 `data/raw/creditcard.csv`，默认模型为 LightGBM。

### `config/demo.yaml`

轻量 demo 配置。使用 `data/raw/demo_creditcard.csv`，默认模型为 Logistic Regression，适合快速验证。

### `config/demo_lightgbm.yaml`

轻量 demo 的 LightGBM 配置，适合测试树模型训练链路。

### `config/business_demo.yaml`

业务交易 demo 配置。使用 `data/raw/business_transactions_demo.csv`，包含用户、设备、商户、地区等业务字段。

### `config/experiments_demo.yaml`

demo 数据实验矩阵。对比：

- Logistic Regression + class_weight
- Logistic Regression + SMOTE
- LightGBM + class_weight
- LightGBM + SMOTE
- LightGBM + random undersampling

### `config/experiments_business_demo.yaml`

业务 demo 数据实验矩阵，结构与 `experiments_demo.yaml` 类似。

### `config/experiments_kaggle.yaml`

Kaggle 原始数据实验矩阵。需要先准备 `data/raw/creditcard.csv`。

## `config/kaggle/`

### `config/kaggle/README.md`

说明 Kaggle 凭证放置方式。真实 `kaggle.json` 不应提交到 GitHub。

## `data/`

数据根目录。

## `data/raw/`

### `data/raw/README.md`

说明 Kaggle 信用卡欺诈数据文件应放到 `data/raw/creditcard.csv`，并列出期望字段。

### `data/raw/demo_creditcard.csv`

项目自带的 Kaggle schema demo 数据，用于快速训练和测试。

### `data/raw/business_transactions_demo.csv`

项目自带的业务交易 demo 数据，用于测试用户行为特征和业务字段特征。

### `data/raw/creditcard.csv`

Kaggle 原始信用卡欺诈数据。该文件可能较大，默认不建议提交到 GitHub。

### `data/raw/smoke_*.csv`

本地 smoke test 生成的数据。默认不提交。

## `docs/`

### `docs/TECHNICAL_OVERVIEW.md`

说明项目技术栈、算法、特征工程、模型、不平衡处理、阈值策略和可解释性方案。

### `docs/USER_GUIDE.md`

操作说明文档，覆盖环境配置、训练、实验、预测、报告、参数修改和自定义数据接入。

### `docs/FRONTEND_GUIDE.md`

前端页面使用说明，覆盖 Streamlit 启动、语言切换、参数含义、各 Tab 使用方式和常见问题。

### `docs/PROJECT_STRUCTURE.md`

当前文档，逐文件夹和逐代码文件说明项目结构。

## `notebooks/`

### `notebooks/README.md`

建议的 notebook 分析顺序：

- EDA
- baseline 模型
- 不平衡实验
- 阈值策略
- 可解释性

当前仓库只保留 README，notebook 文件可按需新增。

## `src/`

### `src/__init__.py`

将 `src` 标记为 Python package。

## `src/data/`

### `src/data/__init__.py`

将 `src.data` 标记为 Python package。

### `src/data/load_data.py`

数据读取和 schema 校验：

- `load_transactions`：读取 CSV。
- `validate_columns`：检查必需列。
- `validate_credit_card_schema`：校验 Kaggle 信用卡欺诈数据字段。

### `src/data/preprocess.py`

数据切分和特征/标签拆分：

- `DatasetSplit`：保存 train/valid/test 的 dataclass。
- `split_features_target`：拆分 X/y，仅保留数值和布尔特征。
- `time_order_split`：按时间顺序切分。
- `stratified_random_split`：分层随机切分。
- `align_feature_columns`：保证验证集和测试集列顺序与训练集一致。

### `src/data/make_demo_data.py`

生成 Kaggle schema 兼容的合成 demo 信用卡数据。

运行示例：

```powershell
python -m src.data.make_demo_data --output data/raw/demo_creditcard.csv --rows 20000
```

### `src/data/make_business_demo_data.py`

生成业务交易 demo 数据，包括用户、设备、商户、地区、金额和欺诈标签。

运行示例：

```powershell
python -m src.data.make_business_demo_data --output data/raw/business_transactions_demo.csv --rows 60000
```

### `src/data/download_kaggle.py`

下载 Kaggle `mlg-ulb/creditcardfraud` 数据集。需要 Kaggle 凭证。

运行示例：

```powershell
python -m src.data.download_kaggle --output-dir data/raw
```

## `src/features/`

### `src/features/__init__.py`

将 `src.features` 标记为 Python package。

### `src/features/build_features.py`

特征工程主文件：

- `add_time_amount_features`：添加金额对数、小时、星期、夜间等特征。
- `add_user_behavior_features`：添加用户历史行为、设备、地区、商户等特征。
- `prior_rolling_count`：计算用户历史窗口交易次数。
- `prior_rolling_amount_mean`：计算历史窗口金额均值。
- `build_features`：统一特征工程入口。

## `src/models/`

### `src/models/__init__.py`

将 `src.models` 标记为 Python package。

### `src/models/train.py`

模型训练主入口：

- 加载配置。
- 读取数据。
- 构建特征。
- 切分 train/valid/test。
- 处理类别不平衡。
- 构建 Logistic Regression / LightGBM / XGBoost。
- 训练模型。
- 选择阈值。
- 计算指标和成本。
- 保存模型、预测和指标。

运行示例：

```powershell
python -m src.models.train --config config/demo.yaml
```

### `src/models/run_experiments.py`

批量实验矩阵入口：

- 读取 matrix config。
- 合并 base config 和实验覆盖项。
- 为每个实验生成独立模型、预测、指标路径。
- 汇总实验结果为 CSV 和 JSON。

运行示例：

```powershell
python -m src.models.run_experiments --config config/experiments_demo.yaml
```

### `src/models/predict.py`

批量预测入口：

- 加载 joblib 模型 artifact。
- 对输入 CSV 构建训练兼容特征。
- 输出 `fraud_score`、`risk_level`、`decision`。

运行示例：

```powershell
python -m src.models.predict --model artifacts/demo_model.joblib --input data/raw/demo_creditcard.csv --output reports/scored_transactions.csv
```

## `src/evaluation/`

### `src/evaluation/__init__.py`

将 `src.evaluation` 标记为 Python package。

### `src/evaluation/metrics.py`

模型评估指标：

- `confusion_counts`
- `binary_metrics_at_threshold`
- `average_precision`
- `precision_recall_at_k`
- `recall_at_max_fpr`
- `summarize_scores`

### `src/evaluation/threshold.py`

阈值和风险等级策略：

- `candidate_thresholds`
- `evaluate_thresholds`
- `select_threshold_by_max_fpr`
- `select_threshold_by_review_capacity`
- `assign_risk_tier`
- `decision_from_tier`

### `src/evaluation/cost_analysis.py`

业务成本分析：

- `cost_at_threshold`
- `select_min_cost_threshold`

## `src/explainability/`

### `src/explainability/__init__.py`

将 `src.explainability` 标记为 Python package。

### `src/explainability/shap_explainer.py`

较轻量的 SHAP 工具函数：

- `compute_shap_values`
- `top_shap_reasons`
- `fallback_feature_importance`

### `src/explainability/generate_report.py`

解释性报告生成入口：

- 加载训练好的模型。
- 重建测试集矩阵。
- 计算 SHAP 或线性贡献。
- 输出特征重要性。
- 输出高风险交易 reason codes。

运行示例：

```powershell
python -m src.explainability.generate_report --config config/demo.yaml --output-dir reports
```

## `src/reports/`

### `src/reports/__init__.py`

将 `src.reports` 标记为 Python package。

### `src/reports/build_model_report.py`

Markdown 模型报告生成器：

- 读取实验汇总。
- 选择最佳实验。
- 生成实验对比表。
- 写入阈值策略说明。
- 汇总最高风险交易原因码。

运行示例：

```powershell
python -m src.reports.build_model_report --summary reports/demo_experiment_summary.csv --reasons reports/reason_codes.csv --output reports/model_report.md
```

## `src/utils/`

### `src/utils/__init__.py`

将 `src.utils` 标记为 Python package。

### `src/utils/config.py`

YAML 配置读取：

- `load_config`

### `src/utils/logger.py`

日志格式和 logger 创建：

- `get_logger`

## `tests/`

### `tests/test_threshold.py`

测试阈值候选、最大 FPR 阈值、Top-K 阈值、风险等级和业务决策映射。

### `tests/test_metrics.py`

测试混淆矩阵、二分类指标、Average Precision、Precision@K / Recall@K。

### `tests/test_features.py`

测试时间金额特征、用户 prior-only 行为特征、设备/地区/商户特征。

### `tests/test_demo_data.py`

测试 Kaggle schema demo 数据生成逻辑。

### `tests/test_business_demo_data.py`

测试业务交易 demo 数据生成逻辑。

### `tests/test_experiment_config.py`

测试实验配置深度合并和 artifact 路径生成。

### `tests/test_reason_codes.py`

测试特征名到业务原因文案的映射。

### `tests/test_report_builder.py`

测试模型报告中的格式化、最佳实验选择和原因码提取。

## `artifacts/`

训练输出模型目录。文件通常为：

```text
*_model.joblib
```

这些文件是生成物，可能较大，默认不建议提交到 GitHub。

## `reports/`

训练、实验、解释性和前端读取的输出目录。常见文件：

- `*_metrics.json`
- `*_predictions.csv`
- `*_feature_importance.csv`
- `*_reason_codes.csv`
- `*_experiment_summary.csv`
- `model_report.md`

这些文件可以本地保留用于分析，但默认不建议全部提交到 GitHub。
