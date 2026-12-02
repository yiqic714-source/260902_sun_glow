# 历史微博筛选流程

本文保留旧版候选筛选及模型实验的复跑方法。新版第一步见 [项目 README](README.md)。依次运行预处理和全量正文筛选。教师标注用于训练，模型对照实验可单独运行。最终日期和经纬度由`post_to_record/` 阶段生成。

| 阶段 | 当前数据 | 结果位置 |
|---|---:|---|
| 原始微博（2015-01 至 2026-09，共 141 个月） | 470,054 条 | `former/weibo_results_former/` |
| 去重、地点筛选和清理地址尾巴 | 434,619 条 | `sunset_records/preprocess/results/` |
| 字符滑窗筛选，删除分数阈值 0.30 | 238,981 条 | `sunset_records/model/runs/batch/full_character_030/` |
| 日期识别和坐标解析 | 175,244 条 | `post_to_record/results/` |

## 环境和数据

以下命令均从仓库根目录运行。已有 `my_env` 时直接激活，新机器可先执行 `conda create -n my_env python=3.10`。

```bash
conda activate my_env
python -m pip install -r sunset_records/model/requirements.txt
python sunset_records/setup_assets.py geonames
```

`geonames` 下载预处理使用的 `sunset_records/preprocess/data/cities500.zip`。训练或筛选前，将本地标注文件放到 `sunset_records/teacher/teacher_labels.csv`。原始微博和教师标注均由使用者自行准备。

## 1. 预处理原始微博

```bash
python sunset_records/preprocess/preprocess_weibo.py \
  former/weibo_results_former \
  sunset_records/preprocess/results_rerun
```

按北京时间发布日期、原始昵称和原始微博正文全量去重，每组保留首条。发布位置保留中国大陆及港澳台。删除国外或地点无法确定的记录，也删除正文明确描述的观测地与发布位置不一致的记录。正文末尾可确认的平台 `2地址` 会被移除，无法确认地址尾巴的记录另行计数并删除。

月度输出为 `YYYY/*_dedup_domestic.csv`。当前全量预处理共删除 35,435 条，其中重复 370 条、国外 31,894 条、地点无法确定 488 条、观测地与发布地不符 1,099 条、无法确认地址尾巴 1,584 条。逐月统计在 `monthly_counts.csv`，各类删行均有明细。[预处理说明](preprocess/README.md)

## 2. 教师标注与训练目标

标注基于清理平台地址后的正文。一次有具体语境的现场观测包含看到、没看到、被云挡住或没拍到晚霞。文学、歌词、泛泛描述，以及推断为来自其他地点、无法反映发布位置的附图，按「无具体观测」处理。只知道某次多日旅行出现过晚霞时，日期标为「日期不可确定」。

下方历史批处理和三模型对照使用当时的 5,000 条标注。复跑命令使用目前的 5,200 条 `teacher_labels.csv`，结果会随标注版本变化。脚本用「观测类别」和「日期状态」生成二分类训练目标。

| 观测类别 | 日期状态 | 去向 |
|---|---|---|
| 实际观测 | 有明确日期表达 | 进入日期识别 |
| 实际观测 | 无日期线索 | 进入日期识别 |
| 实际观测 | 日期不可确定 | 进入删除行 |
| 无具体观测 | 不适用 | 进入删除行 |

[教师标注提示词](teacher/teacher_annotation_prompt.md)

## 3. 全量正文筛选

全量筛选用字符滑窗模型。它把连续的 1 至 4 个字符转为 TF-IDF 特征，再用类别加权逻辑回归计算删除分数。删除分数达到 0.30 的记录删除。字符模型使用基础依赖即可运行。

```bash
python sunset_records/model/apply_character_routing.py \
  sunset_records/teacher/teacher_labels.csv \
  sunset_records/preprocess/results_rerun \
  sunset_records/model/runs/batch/full_character_030_rerun \
  --threshold 0.30
```

批处理要求新的输出目录。月度结果为 `YYYY/*_dedup_domestic_date_candidates.csv`，保留预处理结果的字段和值及行序。现有全量批处理从 434,619 条预处理记录中删除 195,638 条，保留 238,981 条。

| 文件 | 用途 |
|---|---|
| `monthly_counts.csv` | 逐月输入、删除和保留行数 |
| `deleted_rows.csv` | 删除行的输入文件、预处理记录序号和删除分数。序号从 CSV 表头后的第一条数据算起 |
| `character.joblib` | 本轮训练的字符模型 |
| `summary.json` | 阈值、全量统计、训练样本数和标注文件 SHA-256 |

## 4. 复跑模型对照实验

句向量和混合模型使用冻结的 BGE 中文编码器。先安装额外依赖并下载权重。权重存放于 `sunset_records/model/assets/bge/encoder/`。

```bash
python -m pip install -r sunset_records/model/requirements-embedding.txt
python sunset_records/setup_assets.py embedding

python sunset_records/model/cross_validate_routing.py \
  sunset_records/teacher/teacher_labels.csv --folds 5 \
  --output sunset_records/model/runs/cross_validation/v2_rerun

python sunset_records/model/compare_hybrid.py \
  sunset_records/teacher/teacher_labels.csv \
  sunset_records/model/runs/cross_validation/v2_rerun/out_of_fold_predictions.csv \
  sunset_records/model/runs/cross_validation/hybrid_v2_rerun
```

五折实验把规范化后相同的正文放在同一折。字符和句向量共享折划分，报告固定 0.50 阈值及内层交叉验证选阈值的表现。混合模型用同一份标注和折划分，将字符 TF-IDF 与句向量拼接，并在统一的 0.50 和 0.30 阈值下比较三种方法。每次实验输出 `metrics.json` 和 `out_of_fold_predictions.csv`。复跑时可另选输出目录，以保留旧报告。

| 阈值 | 字符滑窗准确率 | 句向量准确率 | 混合模型准确率 |
|---|---:|---:|---:|
| 0.50 | 83.80% | 78.40% | 83.90% |
| 0.30 | 78.54% | 71.14% | 80.06% |

在这份 5,000 条标注的折外比较中，字符模型从 0.50 降到 0.30 时，误放行从 374 条降为 162 条，误删从 436 条增至 911 条。上述指标用于比较当前标注集上的表现。[模型脚本与目录说明](model/README.md)

## 5. 生成研究记录

`post_to_record/` 接收第 3 步的候选目录，输出 `YYYY/weibo_results_YYYYMM_time_lat_lon.csv`，新增晚霞出现日期、经度和纬度。用「今天」「今日」「今晚」定日期，或正文无日期线索时，采用北京时间从发布地日落前 60 分钟（含）到次日 00:00（不含）的窗口。这三个日期词超窗时进入复核，无日期线索且超窗时删除。其他可确定的正文日期可直接换算。二十四节气不作日期线索。未能确认日期或坐标的记录可在 `review.csv` 回查。[日期与坐标步骤、复跑命令及复核说明](../post_to_record/README.md)

## GitHub 同步

同步脚本、依赖清单、说明、教师标注提示词以及预处理用的公开别名数据。原始微博、标注 CSV、编码器、模型、逐条预测和导出目录由 Git 忽略。新环境用资产脚本下载公开数据，在本地放入自己的微博和标注后复跑。公开资产来源为 [BAAI BGE 中文小模型](https://huggingface.co/BAAI/bge-small-zh-v1.5) 和 [GeoNames](https://www.geonames.org/export/)。
