# src/reports

模型报告生成代码。

文件：

- `build_model_report.py`：读取实验汇总和原因码，生成 Markdown 模型报告。

常用命令：

```powershell
python -m src.reports.build_model_report --summary reports/demo_experiment_summary.csv --reasons reports/reason_codes.csv --output reports/model_report.md
```
