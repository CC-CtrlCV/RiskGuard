# config

`config/` 存放 YAML 配置文件，用于控制数据路径、特征、模型、阈值、成本和输出位置。

常用文件：

- `demo.yaml`：轻量 Logistic Regression demo。
- `demo_lightgbm.yaml`：轻量 LightGBM demo。
- `business_demo.yaml`：业务交易 demo。
- `config.yaml`：Kaggle 原始数据默认配置。
- `experiments_demo.yaml`：demo 实验矩阵。
- `experiments_business_demo.yaml`：业务 demo 实验矩阵。
- `experiments_kaggle.yaml`：Kaggle 数据实验矩阵。

使用自己的数据时，建议复制一个已有配置并修改 `data.raw_path`、`data.target_col`、`time_col`、`amount_col` 等字段。
