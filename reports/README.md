# reports

`reports/` 是训练、实验、预测和解释性报告输出目录。

常见生成文件：

- `*_metrics.json`
- `*_predictions.csv`
- `*_experiment_summary.csv`
- `*_feature_importance.csv`
- `*_reason_codes.csv`
- `model_report.md`

这些文件属于运行生成物。开源发布时通常不提交大量结果文件，只保留本说明文件。

生成报告示例：

```powershell
python -m src.models.run_experiments --config config/experiments_demo.yaml
python -m src.explainability.generate_report --config config/demo.yaml --output-dir reports
python -m src.reports.build_model_report --summary reports/demo_experiment_summary.csv --reasons reports/reason_codes.csv --output reports/model_report.md
```
