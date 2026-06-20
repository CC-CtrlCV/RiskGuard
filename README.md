# RiskGuard

RiskGuard 是一个面向金融交易场景的欺诈检测开源原型项目。它覆盖从数据加载、特征工程、模型训练、类别不平衡处理、阈值策略、成本分析、可解释性报告，到 Streamlit 前端看板的完整链路。

项目适合用于学习风控建模、搭建反欺诈实验基线、演示模型分数如何转化为业务复核策略。

## 核心功能

- 交易欺诈二分类建模
- Kaggle 信用卡欺诈数据格式支持
- 业务化交易 demo 数据支持
- 时间顺序切分和分层随机切分
- Logistic Regression、LightGBM、XGBoost
- `class_weight`、SMOTE、随机欠采样
- PR-AUC、Precision、Recall、FPR、Precision@K、Recall@K
- 低误报率阈值、Top-K 人工复核、最低成本阈值
- SHAP / 模型重要性解释和 reason codes
- 中英文 Streamlit 风控看板

## 技术栈

- Python
- pandas / numpy
- scikit-learn
- imbalanced-learn
- LightGBM / XGBoost
- SHAP
- Streamlit
- Plotly
- PyYAML
- joblib
- pytest

## 算法与策略

项目不是只训练一个分类器，而是围绕“欺诈分数如何用于风控决策”设计：

- **模型算法**：Logistic Regression、LightGBM、XGBoost。
- **不平衡学习**：类别权重、SMOTE 过采样、Random Under Sampling。
- **特征算法**：金额对数变换、时间特征、用户历史行为、交易频次、金额偏离度、新设备/新地区/新商户、高风险商户类别。
- **阈值算法**：在验证集上选择满足最大 FPR 的阈值；按复核容量选择 Top-K 阈值；按业务成本选择最低成本阈值。
- **解释算法**：SHAP 贡献值；Logistic Regression 线性贡献；树模型原生特征重要性兜底。

## 快速开始

```powershell
git clone <your-repo-url>
cd New_project_5
conda env create -f environment.yml
conda activate riskguard
python -m pytest -q
python -m src.models.train --config config/demo.yaml
python -m streamlit run app/streamlit_app.py --server.port 8561
```

打开：

```text
http://localhost:8561
```

## 文档

- [操作说明文档](docs/USER_GUIDE.md)
- [前端页面使用说明](docs/FRONTEND_GUIDE.md)
- [项目结构与逐文件说明](docs/PROJECT_STRUCTURE.md)
- [项目技术与算法说明](docs/TECHNICAL_OVERVIEW.md)
- [简历与面试问答参考](docs/INTERVIEW_QA.md)
- [贡献指南](CONTRIBUTING.md)

## 数据说明

项目自带 demo 数据，放在 `data/raw/` 下，可以直接运行。若使用自己的数据：

- CSV 文件放入 `data/raw/`
- 修改 `config/*.yaml` 中的 `data.raw_path`
- 指定目标列 `data.target_col`
- 指定时间列、金额列、ID 列等
- 如有非数值字段，需要确认特征工程是否已生成数值特征，或在训练前转换

Kaggle 原始 `creditcard.csv` 较大，建议不要提交到 GitHub。

## 许可证

本项目使用 MIT License。详见 [LICENSE](LICENSE)。

## 免责声明

本项目用于学习、研究和原型验证，不应直接作为生产风控系统使用。生产环境需要额外的数据治理、模型监控、合规评估、漂移检测、人工审核流程和安全控制。
