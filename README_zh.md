# ParetoKit

[![CI](https://github.com/SEU-CC/ParetoKit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SEU-CC/ParetoKit/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

ParetoKit 是轻量级多目标优化与 Pareto 分析工具。它支持最小化、最大化与混合方向，按硬约束筛选候选，保留重复目标值并计算完整非支配层级。工具可读取和导出 CSV、JSON，绘制二维和三维前沿，并提供固定种子的连续参数随机搜索基线。

在项目根目录的 Python 3.11+ 虚拟环境中运行。

```sh
python -m pip install .
python examples/generate_demo.py --output-dir demo_output
paretokit analyze demo_output/constrained_engineering.csv --objective throughput max --objective power_w min --constraint temperature_c le 53 --constraint mass_kg le 2.1 --weights 2 1 --output demo_output/analysis.json --plot demo_output/front.png
```

`le` 和 `ge` 表示含端点的上下限。可行候选从第 1 层开始排名。折中推荐在可行前沿内按目标方向做最小–最大归一化，再计算到理想点的加权距离。常量列对距离贡献为零，权重表达使用者偏好，并列候选全部返回。可行集为空时返回空前沿和空推荐。

示例包含 ZDT1 公开基准、三目标合成问题和带温度及质量上限的合成工程候选。完整 API 用法和三张成图见 [英文文档](README.md)。运行依赖为 NumPy 和 Matplotlib，完整排名的时间和空间开销随可行候选数量二次增长。

ParetoKit 采用 [MIT 许可证](LICENSE)。
