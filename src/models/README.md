# src/models

模型相关代码。

文件：

- `train.py`：完整训练入口。
- `run_experiments.py`：批量实验矩阵入口。
- `predict.py`：加载模型并对新 CSV 批量打分。

常用命令：

```powershell
python -m src.models.train --config config/demo.yaml
python -m src.models.run_experiments --config config/experiments_demo.yaml
python -m src.models.predict --model artifacts/demo_model.joblib --input data/raw/demo_creditcard.csv --output reports/scored_transactions.csv
```
