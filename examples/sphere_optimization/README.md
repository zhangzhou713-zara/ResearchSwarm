# Sphere Function Random Search Benchmark

一个简单的优化算法测试项目，使用经典的 **Sphere** 基准测试函数（$f(\mathbf{x}) = \sum_{i=1}^{d} x_i^2$，理论全局最小值 $0$ 位于 $\mathbf{x} = \mathbf{0}$）评估均匀随机搜索（Random Search）算法的表现。

## 目录结构

```text
examples/sphere_optimization/
├── config.json          # 默认实验配置
├── run_experiment.py    # 命令行入口脚本
├── README.md            # 项目说明
├── src/
│   ├── __init__.py
│   ├── benchmarks.py    # Sphere 测试函数定义
│   ├── random_search.py # 随机搜索算法实现
│   └── experiment.py    # 实时进度输出、日志记录与结果保存
├── results/             # 保存的 JSON 汇总结果与 CSV 迭代历史
└── logs/                # 保存的运行日志
```

## 运行方式

仅依赖 Python 标准库与系统已有 `numpy`，无需安装额外包：

```bash
python3 examples/sphere_optimization/run_experiment.py
```

也可以通过命令行参数自定义配置：

```bash
python3 examples/sphere_optimization/run_experiment.py --dim 10 --iterations 10000 --seed 123 --progress-interval 1000
```
