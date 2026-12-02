# 步骤 5 晚霞图片排序与网格汇聚

本轮共准备 100 个匿名邀请，每人完成 4 组。桌面端每组 12 张图片，按 4 列 3 行显示，从左到右再从上到下按最美到最不美排列。参与者只评价天空本身的色彩、云层和光影，地面、水面及建筑等下垫面不计入。

- 拖动序号调整顺序。可以点击图片查看较大的预览。
- 点击「无落日景象/离日落时刻太远/遮挡过多无法排序」会记下判断，并在原位置补入未看过的新图片。其余图片保持当前相对顺序。
- 可以连续点击「撤回上一步」，按相反顺序撤回排序、换图或整组提交。撤回历史随进度保存，刷新后仍可用。此前的单步版本每位参与者最多保存了一步，更新时会保留这条记录。
- 当 12 张都能确认有落日景象时，点「确认 12 张都有落日景象并提交排序」，保存本组的判断和顺序。
- 调整顺序、换图和提交都保存到 SQLite。刷新页面或用同一邀请链接重新打开，会接着当前组继续。组内和同一参与者的各组之间都不会重复发同一张图片。
- 共用图片池优先发放此前展示次数少的图，同次数随机分配。组内不显示微博正文、地点、用户名或其他参与者的结果。

## 启动与分发

在仓库根目录执行。

```bash
cd /home/chenyiqi/260902_sun_glow/project1009
conda activate my_env
python -B sunset_records/step5_ranking/serve.py
```

命令默认监听工作机的 `127.0.0.1:8095`。页面同时显示中文和英文。在同一台电脑的浏览器用 `http://127.0.0.1:8095` 加邀请表中对应的「邀请路径」打开。通过远程 IDE 使用时可把端口 8095 转发到自己的电脑。参与者需要使用他们能访问的项目服务地址，将其与各自的邀请路径拼接。组织者每人发不同链接即可。邀请表包含登录凭据，分发时只发送对应那一行的链接。

现有评分任务在 `sunset_records/step5_results/ranking/`，其中 `image_pool.csv` 是 900 张图片和原微博的对应表，`participant_links.csv` 是邀请表，`ranking.sqlite3` 是评分进度。若要另建独立试验，可指定一个新目录。

```bash
LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  python -B sunset_records/step5_ranking/prepare.py \
  --output sunset_records/step5_results/ranking_new --images 900 --participants 100
```

## 导出参与者判断和排序

```bash
python -B sunset_records/step5_ranking/export.py
```

生成 `sunset_records/step5_results/ranking/annotations/presence_votes.csv` 和 `rankings.csv`。第一个文件用 `has_sunset` 记录已确认有落日景象的图片，用 `no_sunset` 记录「无落日景象/离日落时刻太远/遮挡过多无法排序」。已有的 `uncertain` 判断也保留。 `no_sunset` 和 `uncertain` 的数值分数为 `NaN`。排名文件每组 12 行，`rank=1` 是组内最美。

## 用已导出的排序训练模型

以下命令从当前已导出的两份人工 CSV 训练。各次训练保存到独立目录。

```bash
cd /home/chenyiqi/260902_sun_glow/project1009
conda activate my_env
LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -B sunset_records/step5_ranking/train.py \
  --output "sunset_records/step5_results/models/ranking_$(date +%Y%m%d_%H%M%S)"
```

模型用本地 ResNet18 提取整张图和上方 60% 区域的特征。一个分类器判断图片能否参与落日排序，另一个模型从组内成对顺序学习美感排序。分类用明确有无的多数意见，平票和只有「无法判断」的图退出训练。数据按微博来源和近重复图片分组划分训练、验证和独立测试集。测试对比只使用两张图都在测试集中的人工排序。

验证集按 F1 选分类阈值。模型判定可参与排序时，用人工有落日图片作参照，将排序值换算为 0–10 的相对分数。模型判定不适合排序时输出 `NaN`。最终 `model.joblib` 用全体有明确人工判断的图片重新拟合，`metrics.json`、`test_images.csv` 和 `test_rank_pairs.csv` 记录独立测试结果。初版结果位于 `sunset_records/step5_results/models/ranking_v1/`，所用原始导出文件由 `metrics.json` 中的校验值标记。

## 从全量逐图得分生成两份网格 CSV

获得人工排序、训练模型并输出逐图得分后，将 `image_scores.csv` 放到 `sunset_records/step5_results/`。文件应含 `image_id` 和「晚霞得分」两列，覆盖图片清单中的每个唯一图片。无晚霞或无法得到分数的图片也保留一行，分数写 `NaN`。如另有 `decision` 列，`no_sunset` 和 `uncertain` 会统一作为 `NaN`。

```bash
python -B sunset_records/step5_ranking/aggregate.py \
  sunset_records/step5_results/image_scores.csv \
  sunset_records/step5_results/aggregated
```

每个月度 CSV 在每个图片 URL 后增加对应的「晚霞得分1」等列，并在行末增加取有效图片得分最大值的「晚霞得分」。没有有效图片得分的微博为 `NaN`，在空间汇聚前排除。输出文件为 `grid_amap_or_geonames.csv` 和 `grid_amap_only.csv`，列顺序为「经度」「纬度」「晚霞出现日期」「晚霞得分」。网格边界为整数经纬度，输出坐标用网格中心。使用坐标原值分格，同格同日对有效微博分数计算 `numpy.quantile(..., 0.75, method="linear")`。没有有效分数的网格日期不输出。
