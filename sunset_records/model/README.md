# 晚霞模型目录

运行脚本和依赖清单集中在本目录。先执行 `conda activate my_env`，仓库安装见 [历史流程与复跑命令](../legacy_workflow.md)。

| 路径 | 内容 |
|---|---|
| `runs/batch/full_character_030/` | 字符滑窗按 0.30 阈值筛选的 141 份月度结果、逐月统计、删行明细和模型。原在 `routing_v2/`。 |
| `runs/cross_validation/` | 现存的 5,200 条五折结果在 `20261127_161238/`。 |
| `assets/bge/` | 共用的 BGE 权重、分词器与本地依赖。 |

全量筛选用 `apply_character_routing.py`，分组五折用 `cross_validate_routing.py`，混合对照用 `compare_hybrid.py`，固定划分对照用 `compare_routing.py`。运行时可显式指定输入和输出目录。模型资产、历史实验和运行产物保留在 Git 忽略目录。

## 复跑旧版五折

从仓库根目录运行。现有的 `teacher_labels.csv` 不含「数据划分」列，可直接用于五折；固定划分的旧脚本需要另行提供带训练、验证、测试划分的标签文件。

```bash
conda activate my_env
python -B sunset_records/model/cross_validate_routing.py \
  sunset_records/teacher/teacher_labels.csv \
  --folds 5 \
  --output sunset_records/model/runs/cross_validation/teacher_5200_rerun
```
