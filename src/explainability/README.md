# src/explainability

可解释性相关代码。

文件：

- `shap_explainer.py`：SHAP 和模型重要性工具函数。
- `generate_report.py`：生成特征重要性和高风险交易原因码。

常用命令：

```powershell
python -m src.explainability.generate_report --config config/demo.yaml --output-dir reports
```
