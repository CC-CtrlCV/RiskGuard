# 贡献指南

感谢你关注 RiskGuard。这个项目定位为可学习、可复现、可扩展的交易欺诈检测原型。

## 开发流程

1. Fork 本仓库并创建功能分支。
2. 创建环境并安装依赖：

```powershell
conda env create -f environment.yml
conda activate riskguard
```

或使用 pip：

```powershell
python -m pip install -r requirements.txt
```

3. 修改代码后运行测试：

```powershell
python -m pytest -q
```

4. 若修改训练、评估、报告或前端逻辑，请至少跑一次 smoke test：

```powershell
python -m src.models.train --config config/demo.yaml
python -m src.explainability.generate_report --config config/demo.yaml --output-dir reports
python -m streamlit run app/streamlit_app.py
```

## 提交建议

- 保持改动聚焦，一个 PR 解决一个主题。
- 不要提交真实客户数据、Kaggle token、模型大文件或本地日志。
- 新增算法或指标时，请补充测试和文档。
- 修改配置字段时，请同步更新 `docs/USER_GUIDE.md`。

## 数据安全

本项目仅作为反欺诈建模学习和原型验证使用。不要将真实敏感交易数据直接提交到仓库；如需演示，请先脱敏、采样或合成。
