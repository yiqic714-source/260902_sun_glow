# 微博晚霞研究记录

本目录从原始月度微博生成研究记录。第一步完成去重、地点筛选、坐标解析和地址尾巴清理。

## 从原始 CSV 重跑步骤 1 至 3

在仓库根目录运行。各步骤使用同一个时间戳，下一步读取上一步刚生成的结果。输出目录须尚不存在。步骤 3 复用当前手动修订的教师标注，并用新时间窗筛出的标注做五折评估。

```bash
cd /home/chenyiqi/260902_sun_glow/project1009
conda activate my_env
rerun_id="$(date +%Y%m%d_%H%M%S)"

python -B sunset_records/prepare_posts.py \
  former/weibo_results_former \
  "sunset_records/step1_rerun_${rerun_id}"

python -B sunset_records/identify_dates.py \
  "sunset_records/step1_rerun_${rerun_id}" \
  "sunset_records/step2_rerun_${rerun_id}"

python -B sunset_records/prepare_step3.py \
  "sunset_records/step1_rerun_${rerun_id}" \
  "sunset_records/step2_rerun_${rerun_id}" \
  "sunset_records/step3_rerun_${rerun_id}" \
  --labels sunset_records/step3_results/teacher_labels.csv

python -B sunset_records/compare_step3.py \
  "sunset_records/step3_rerun_${rerun_id}/teacher_labels.csv" \
  "sunset_records/step3_rerun_${rerun_id}/evaluation" --folds 5 --seed 20261129
```

脚本复用仓库已有的地名解析模块和本地资产。国内外位置分类使用 `sunset_records/preprocess/data/` 的全球城市表和别名表，坐标解析默认使用 `post_to_record/data/` 下的 GeoNames `CN.zip`、`HK.zip`、`MO.zip` 和 `TW.zip`，也可通过 `--gazetteers` 指定。需要 Python 3.10 或更新版本。脚本会查找已有的 `post_to_record/.deps`，新环境也可运行 `python -m pip install pypinyin==0.55.0` 安装拼音匹配依赖。

## 处理规则

1. 将发布时间按北京时间取日期，用「日期、原始昵称、原始正文」全量去重。昵称和正文按原始字符串比较。同组保留按文件路径排序和 CSV 原始顺序遇到的首条。
2. 删去明确在国外的发布位置。其余地点需在中国大陆或港澳台，且能可靠匹配坐标。能确认具体地名时使用地名坐标，只能确认城市或地区时使用代表点。无法定位或有未解决的国内外歧义时删除。
3. 判断正文时忽略已识别的平台地址尾巴。只有明确的观测地与发布地可以比较且不一致时，才按观测地不符删除。
4. 移除正文末尾可确认的 `2地址`。如果写法与发布位置不同，须能确认是同一上级地点下可识别的地名。候选尾巴可以用源数据发布位置列中的同名记录或 GeoNames 的具体地名核实。如果这段尾巴包含「晚霞」，删除整条。没有可确认地址尾巴的正文原样保留。每行只记首个命中的删除原因。

## 第一步产物

- `step1_results/YYYY/*_prepared.csv` 为月度结果。保留原有列和记录顺序，清理正文地址尾巴，并在首列前新增十进制度「经度」「纬度」。
- `step1_results/monthly_counts.csv` 为逐月和全量删行统计。
- `step1_results/removed_rows.csv` 记录删行原因和依据。原记录序号从源文件表头后的第一条数据开始计。
- `step1_results/place_coordinates.csv` 记录保留地点的坐标、GeoNames ID、精度分类及保留行数。代表坐标用于后续日落计算。

已处理 141 份月度 CSV。

| 项目 | 行数 |
|---|---:|
| 输入行数 | 470,054 |
| 重复删除 | 370 |
| 国外地点删除 | 31,894 |
| 地点无法确定删除 | 4,695 |
| 观测地与发布地不符删除 | 1,099 |
| 地址尾巴含晚霞删除 | 55 |
| 最终输出行数 | 431,941 |

## 迁移后的目录

- `preprocess/` 保存地点判定代码、地名表和旧预处理产物。`prepare_posts.py` 使用这里的地点分类与尾巴识别规则。
- `teacher/` 保存 5,200 条现有标注 `teacher_labels.csv`、标注提示词和历史记录。该文件是旧版观测与日期标签。
- `model/` 保存字符滑窗、句向量及混合模型的代码、BGE 权重和历史实验产物。最近一次五折评估在 `model/runs/cross_validation/20261127_161238/`。
- `setup_assets.py` 提供地名表和编码器的下载入口。旧模型的训练、比较和数据复跑命令见 [历史流程](legacy_workflow.md)。

旧版日期批处理位于 `post_to_record/`，从本目录读取模型工具和默认标注。[旧版日期批处理说明](../post_to_record/README.md)

## 用现有步骤 1 结果单独重跑步骤 2

```bash
cd /home/chenyiqi/260902_sun_glow/project1009
conda activate my_env
python -B sunset_records/identify_dates.py \
  sunset_records/step1_results \
  "sunset_records/step2_rerun_$(date +%Y%m%d_%H%M%S)"
```

用 `--months 201805 202402` 可指定试跑月份。现有环境会查找 `post_to_record/.deps`。新环境可安装依赖。

```bash
python -m pip install -r sunset_records/model/requirements.txt -r post_to_record/requirements.txt sxtwl==2.0.7
```

### 日期判定规则

- 只用 Python 规则提取、关联和换算。公历、农历、节日及节气日期直接换算。无年份的节日或节气须在发帖当日或此前 14 天内，并能唯一确定。日常数字、计量值和祝福语不当作晚霞日期。
- 「昨天」「昨晚」「前天」按北京时间的发布日期回推一天或两天。「今天」「今日」「今晚」等同日表达须落在当地日落前 60 分钟（含）至日落次日 02:00（不含）。00:00 至 02:00 前发的同日表达归前一日傍晚，02:00 起按新一天的窗口判断。
- 「此刻」「此时此刻」使用当地日落前后各 60 分钟的窗口，两个端点均纳入。超出窗口时记为「此刻线索超出日落窗口」。
- 只写「周六」「星期六」时，采用北京时间发布日期当天或此前最近的那个星期六。「上周」「本周」等有明确周次的表达按原意换算。
- 「新年第一天」在发帖当日及此前 7 天内，若只有一个公历 1 月 1 日或农历大年初一，就采用该日。带农历或公历限定词时只考虑该历法。远离两种新年的发帖交步骤 3。
- 只采用能和晚霞描述建立关联的日期线索。「今日小年」取「今日」。明确的转折比较优先用报告晚霞出现的日期，例如「晚霞没有出现在昨天，却出现在了今天」。单独报告「昨天没看到晚霞」时仍可定到昨天。如果是两个日期的并列观测，例如「昨天没有晚霞，今天有」，即使其中一段省略了「晚霞」，仍归为「多个日期关键词无法选出唯一日期」。出现多个无法区分的日期、日期范围或未能换算时交步骤 3。

「日期未能关联到晚霞」表示规则提取到了日期词，但找不到晚霞、日落、夕阳等观测词，或正文没有通过日期词与观测词的关联规则。关联先看同一分句、明确拍摄日期和已有的跨句线索。规则未找到关联时，再识别天气延续、明确的傍晚时间、同次出行中直接看到或拍到晚霞，以及紧邻天气或拍摄正文的晚霞话题。例如「今天的天是蓝色的，还有有点紫色的晚霞」可以用「今天」定日。「晚霞行千里」中的「晚霞」会跳过，同一条微博里的独立观测仍可使用。扩展规则要求叙述相近，跳过处于其他活动话题中的日期词，并检查不同日期、旧照、转发及预测线索。

日期区间或回顾叙述无法定位到单日时，统一记为「多日范围或回顾语境无法确定单日」。正文另有明确关联到晚霞的单日时，可按该日期换算。例如「补发一下昨天的晚霞……最近忙于考试」使用「昨天」，「最近」在这里描述的是考试语境。若正文分别报告多个日期的晚霞，仍按日期冲突处理。

### 第二步产物

- `step2_results/dated/YYYY/*_dated.csv` 保存定好日期的微博，第一列为 `晚霞出现日期`，格式 YYYY-MM-DD。
- `step2_results/undetermined/YYYY/*_undetermined.csv` 保存其余微博，供步骤 3 读取。无可用日期线索、同日词超窗、多个日期无法取舍等记录均在此目录。
- `step2_results/monthly_counts.csv` 为逐月及全量统计。`date_evidence.csv` 按第一步 CSV 中的数据记录序号给出结果、日期关键词和计算过的日落时刻。`undetermined_counts.csv` 汇总待步骤 3 的原因。

两组 CSV 保留第一步的原列、字段值和相对顺序。第二步将全部输入分流。

全量处理 141 份月度 CSV，共 431,941 条。正文直接定日 18,487 条，按同日表达和日落窗口定日 45,412 条，其中 400 条依据「此刻」或「此时此刻」。共定日 63,899 条，待步骤 3 处理 368,042 条。

## 第三步的窗口筛选与模型评估

第三步读取步骤 2 中「无有效日期关键词」的 333,674 条微博。根据发布位置坐标计算当地日落，用北京时间判断发帖时刻是否在日落前 60 分钟至日落后 120 分钟内，两端均纳入。若窗口跨过午夜，符合窗口的凌晨微博归前一日落日。全量筛选保留 130,230 条，排除 203,444 条。

### 用现有步骤 1、2 结果单独重跑窗口筛选

```bash
cd /home/chenyiqi/260902_sun_glow/project1009
conda activate my_env
python -B sunset_records/prepare_step3.py \
  sunset_records/step1_results \
  sunset_records/step2_results \
  "sunset_records/step3_rerun_window_$(date +%Y%m%d_%H%M%S)" \
  --labels sunset_records/step3_results/teacher_labels.csv
```

要从缩短时间窗前的 2,500 条标注复现筛选，可将 `--labels` 的路径改为 `former/step3_before_postsunset_2h/teacher_labels.csv`。该归档保留的是缩短时间窗前的标签版本。脚本按输入文件和步骤 1 记录序号对齐标注，并核对正文和发布时间。

### 修改教师标注后只重训和测试

```bash
cd /home/chenyiqi/260902_sun_glow/project1009
conda activate my_env
python -B sunset_records/compare_step3.py \
  sunset_records/step3_results/teacher_labels.csv \
  "sunset_records/step3_rerun_evaluation_$(date +%Y%m%d_%H%M%S)" \
  --folds 5 --seed 20261129
```

窗口筛选保留原有标注中的 1,289 条，另有 1,211 条因超出时间窗而排除。当前手动修订的 1,289 条标注中，「是」776 条、「否」513 条。标注依据正文和发帖时间推断图片是否可能包含对应晚霞，模型用正文作输入。

三个模型使用相同的分层五折划分，阈值均为 0.50。字符滑窗用 1 至 4 字符 TF-IDF，句向量用本地冻结的 BGE 编码器，两个基础模型都用类别加权逻辑回归训练。混合模型仅在两个基础模型均判「是」时判「是」。字符词表在各折的训练数据上拟合。按汇总折外预测的宏平均 F1 选模型，分数相同时比较平衡准确率。

- `step3_results/candidates/YYYY/*_window.csv` 保存窗口内的微博和候选落日日期。
- `step3_results/monthly_counts.csv` 和 `step3_results/window_removed.csv` 分别保存逐月统计与超窗记录的判定明细。
- `step3_results/teacher_labels.csv` 保存本轮用于训练与评估的标注，`step3_results/annotation_sample.csv` 保存同一批样本的空白标注表。原先排除的标注及原因已归档到 `former/teacher_labels_excluded.csv`。
- `step3_results/evaluation/metrics.json` 和 `out_of_fold_predictions.csv` 保存指标和逐条折外预测。
- `step3_results/evaluation/model_disagreements.csv` 保存至少一个模型的折外判断与教师标注不一致的样本。
- `step3_results/evaluation/models.joblib` 保存基于全部窗口内标注拟合的两个基础模型、阈值和混合规则。

| 模型 | 准确率 | 平衡准确率 | 宏平均 F1 | 把「否」误判为「是」 | 把「是」误判为「否」 |
|---|---:|---:|---:|---:|---:|
| 字符滑窗 | 70.44% | 69.11% | 69.13% | 192 | 189 |
| BGE 句向量 | 72.92% | 72.23% | 72.00% | 160 | 189 |
| 混合（两者均判「是」） | 69.82% | 71.04% | 69.60% | 118 | 271 |

宏平均 F1 最高的是 BGE 句向量。误放行最少的是混合（两者均判「是」）。

### 使用混合模型全量推断并合并月度结果

混合模型要求字符滑窗和 BGE 句向量的「是」分数都达到 0.50。字符滑窗低于阈值时可直接判「否」，逐条明细中的 BGE 分数留空。已有教师标注的微博直接使用人工结果，两个模型分数都留空。

```bash
cd /home/chenyiqi/260902_sun_glow/project1009
conda activate my_env
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WEIBO_ENCODER_THREADS=1 \
  python -B sunset_records/apply_step3.py \
  sunset_records/step1_results \
  sunset_records/step2_results \
  sunset_records/step3_results \
  "sunset_records/step3_rerun_inference_$(date +%Y%m%d_%H%M%S)" --workers 4
```

第三个参数所指目录须包含时间窗候选、教师标注及用同一版标注训练的 `evaluation/models.joblib` 和 `evaluation/metrics.json`。`--workers` 用于设置 BGE 并行进程数。

本轮窗口内保留 70,056 条，删除 60,174 条。与步骤 2 已定日的 63,899 条合并后，共输出 133,955 条。

- `step3_results/inference/records/YYYY/*_time_lat_lon.csv` 保存最终月度研究数据。前三列为晚霞出现日期、经度和纬度，行序沿用步骤 1。
- `step3_results/inference/predictions.csv` 保存所有窗口内候选的判断、判断来源及模型分数。
- `step3_results/inference/monthly_counts.csv` 保存逐月和全量统计。`summary.json` 记录所用模型和教师标注的校验值。

## 第四步补充详细经纬度

从步骤 3 最终月度 CSV 读取「发布位置」。用第一个间隔符（`·`、`・`、`•` 或 `‧`）分隔 `city` 和 `address`，删除地址里的后续间隔符。没有间隔符或任一部分为空时，高德坐标留空。县级市有唯一的 GeoNames 上级地市时，用上级地市作为查询城市。例如「高州·浮山岭风景区」查询 `茂名 / 浮山岭风景区`，「佛山·恒大・御景半岛」查询 `佛山 / 恒大御景半岛`。

输入中的「经度」「纬度」按原值保存在「GeoNames经度」「GeoNames纬度」。按高德响应顺序使用首个有效坐标，并将原始 GCJ-02 数值写入「高德经度」「高德纬度」。返回值可能只是城市或区县代表点，查询清单中的「匹配级别」可用于筛选精度。[高德地理编码文档](https://lbs.amap.com/api/webservice/guide/api/georegeo)

可先在本地生成待查清单和月度输出，默认发起 0 次 API 请求。

```bash
cd /home/chenyiqi/260902_sun_glow/project1009
conda activate my_env
python -B sunset_records/geocode_step4.py \
  sunset_records/step3_results/inference/records sunset_records/step4_results
```

正式查询时，通过环境变量 `AMAP_WEB_KEY` 提供高德 Web 服务 Key，在上面命令后加 `--max-requests` 和本轮允许的请求次数。可用 `--delay` 设置每次请求完成后的额外等待时间，默认 1.1 秒。相同的实际查询参数 `city/address` 只查一次。继续运行时沿用 `step4_results/amap_cache.sqlite3` 中已有的查询记录。参数相同且有高德候选响应时，可直接用新规则离线判定。参数改变的地点按新参数查缓存。配额或限流错误会停止当前批次。单个地址的高德响应失败留档，连续五次同类失败时停止。未确认结果保留在缓存中，避免续跑时自动重复计费。库中的 `responses` 表记录查询返回的候选地址及坐标，便于复核。

- `step4_results/records/` 保存按月导出的微博 CSV。
- `step4_results/address_queries.csv` 保存去重后的地址、引用行数、坐标、匹配级别和查询状态。
- `step4_results/monthly_counts.csv` 与 `step4_results/summary.json` 保存统计。查询期间每 500 次正式请求刷新一次，结束时再次刷新。


## 第五步晚霞图片排序

用独立邀请链接收集有无晚霞判断和组内排序，输出供后续模型训练使用。评分达到全量覆盖后，可将逐图得分写回月度 CSV，并生成两套 1° 网格日汇总。[启动、导出与汇聚命令](step5_ranking/README.md)
