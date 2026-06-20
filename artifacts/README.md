# artifacts

`artifacts/` 是模型文件输出目录。

训练命令会在这里生成 `*.joblib` 文件，例如：

- `demo_model.joblib`
- `business_demo_model.joblib`
- `*_lightgbm_*_model.joblib`
- `*_logistic_*_model.joblib`

这些文件属于训练生成物，可能较大。开源发布时通常不提交模型文件，只保留本说明文件。

生成模型示例：

```powershell
python -m src.models.train --config config/demo.yaml
```
