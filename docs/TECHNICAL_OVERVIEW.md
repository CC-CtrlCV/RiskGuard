# 项目技术与算法说明

## 项目定位

RiskGuard 是一个交易欺诈检测原型。它的重点不只是训练模型，而是把模型分数接入业务决策：哪些交易通过、哪些交易进入人工复核、哪些交易需要拦截或加强验证。

## 技术架构

```mermaid
flowchart LR
    A["CSV 原始交易数据"] --> B["数据加载与校验"]
    B --> C["特征工程"]
    C --> D["时间/分层数据切分"]
    D --> E["不平衡处理"]
    E --> F["模型训练"]
    F --> G["阈值选择与评估"]
    G --> H["预测结果与指标文件"]
    H --> I["解释性报告"]
    H --> J["Streamlit 看板"]
```

## 主要技术

| 模块 | 技术 |
|---|---|
| 数据处理 | pandas, numpy |
| 机器学习 | scikit-learn, LightGBM, XGBoost |
| 类别不平衡 | imbalanced-learn |
| 可解释性 | SHAP, 模型原生重要性 |
| 配置管理 | YAML |
| 模型持久化 | joblib |
| 可视化前端 | Streamlit, Plotly |
| 测试 | pytest |

## 数据输入

项目支持两类数据：

1. Kaggle 信用卡欺诈数据格式：
   - `Time`
   - `Amount`
   - `V1` 到 `V28`
   - `Class`

2. 业务交易 demo 格式：
   - `transaction_id`
   - `user_id`
   - `timestamp`
   - `amount`
   - `merchant_id`
   - `merchant_category`
   - `device_id`
   - `region`
   - `home_region`
   - `is_fraud`

## 特征工程

### 通用时间和金额特征

- `amount_log1p`：金额取 `log1p`，降低长尾金额分布影响。
- `hour_of_day`：交易小时。
- `day_of_week`：星期几。
- `is_weekend`：是否周末。
- `is_night`：是否夜间交易。

### 用户行为特征

当存在 `user_id`、`timestamp`、`amount` 等业务字段时，会生成：

- `time_since_last_transaction`
- `txn_count_last_1h`
- `txn_count_last_24h`
- `user_amount_mean_prior`
- `user_amount_std_prior`
- `amount_to_user_mean_ratio`
- `amount_zscore_by_user`
- `avg_amount_last_7d`
- `txn_count_user_prior`

这些特征只使用当前交易之前的数据，避免时间泄漏。

### 设备、地区和商户特征

- `is_new_device_for_user`
- `is_new_region_for_user`
- `is_new_merchant_for_user`
- `is_high_risk_merchant_category`
- `is_region_different_from_home`

## 模型算法

### Logistic Regression

作为可解释性较强的基线模型。项目使用 `StandardScaler + LogisticRegression` pipeline，可配置 `class_weight=balanced`。

### LightGBM

适合表格数据和非线性特征交互。项目支持配置：

- `n_estimators`
- `learning_rate`
- `max_depth`
- `class_weight`

### XGBoost

作为另一个树模型候选。项目使用 `scale_pos_weight` 处理类别不平衡，并使用 `aucpr` 作为评估方向。

## 类别不平衡处理

欺诈检测通常正样本极少，因此项目支持：

- `class_weight=balanced`
- `SMOTE`
- `RandomUnderSampler`
- XGBoost 的 `scale_pos_weight`

重采样只在训练集上进行，验证集和测试集保持原始分布。

## 数据切分

### 时间切分

默认策略，模拟真实生产场景：用过去训练，验证未来，再测试更远的未来。

默认比例：

- 训练集：60%
- 验证集：20%
- 测试集：20%

### 分层随机切分

用于 baseline 或快速实验，保持各集合中的欺诈样本比例。

## 评估指标

- `average_precision` / PR-AUC
- Precision
- Recall
- FPR
- Specificity
- Precision@K
- Recall@K
- Recall under max FPR

PR-AUC 和 Recall@Low-FPR 比准确率更适合欺诈检测场景。

## 阈值策略

### Low-FPR 策略

在验证集候选阈值中，筛选 `FPR <= max_fpr` 的阈值，并选择召回率最高的阈值。

适合误报成本很高的场景。

### Top-K 人工复核策略

按照欺诈分数从高到低排序，选择人工复核容量内的交易。

适合风控团队每天只有固定审核能力的场景。

### Min-cost 策略

使用以下成本公式选择最低成本阈值：

```text
cost = FN * fraud_loss + TP * review_cost + FP * (review_cost + false_block_cost)
```

其中：

- `FN`：漏掉欺诈的数量
- `TP`：正确识别欺诈的数量
- `FP`：误报正常交易的数量

## 可解释性

项目生成两类解释文件：

- `feature_importance.csv`
- `reason_codes.csv`

对于树模型优先使用 SHAP；对于 Logistic Regression 使用标准化特征乘以系数作为贡献值；当 SHAP 不可用时，使用模型原生重要性兜底。

## 前端看板

Streamlit 看板读取预测 CSV、实验汇总 CSV 和原因码 CSV，支持：

- 中英文切换
- 阈值调节
- 成本参数调节
- 策略对比
- 复核队列查看
- 实验结果比较
- 原因码查看
