# 晚霞模型目录

运行脚本和依赖清单集中在本目录。先执行 `conda activate my_env`，仓库安装见 [filter 说明](../README.md)。

| 路径 | 内容 |
|---|---|
| `runs/batch/full_character_030/` | 字符滑窗按 0.30 阈值筛选的 141 份月度结果、逐月统计、删行明细和模型。原在 `routing_v2/`。 |
| `runs/cross_validation/` | 2,700 条初次五折、5,000 条复跑和混合模型对照。原为 `routing_cv/`。 |
| `assets/bge/` | 共用的 BGE 权重、分词器与本地依赖。 |

全量筛选用 `apply_character_routing.py`，分组五折用 `cross_validate_routing.py`，混合对照用 `compare_hybrid.py`，固定划分对照用 `compare_routing.py`。运行时可显式指定输入和输出目录。模型资产、历史实验和运行产物保留在 Git 忽略目录。
