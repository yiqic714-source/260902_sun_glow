# 全量去重与地点筛选

脚本处理 2015-01 至 2026-09 的 141 份月度 CSV。先按北京时间发布日期、原始昵称及原始正文去重，每组保留源顺序中的首条。再按发布位置删除国外、地点无法确定，正文明确报告的晚霞观测地与发布位置不一致，以及正文末尾无可确认并移除的地址记录。

| 指标 | 条数 |
|---|---:|
| 输入 | 470,054 |
| 重复删除 | 370 |
| 国外地点删除 | 31,894 |
| 地点无法确定删除 | 488 |
| 观测地与发布地不同删除 | 1,099 |
| 移除地址尾巴删除行数 | 1,584 |
| 最终输出行数 | 434,619 |

观测地匹配使用「广东的晚霞」等直接修饰、明确地点的见霞描述或拍摄地点。按能可靠识别的城市和省区比较，省和其下属城市相容。只有能锁定一个明确观测地且与发布位置可比时才删除。跨城市行程、比较、同名地及地址层级不足的情况可能无法判定，保留源行。

输出删除正文末尾可识别的 `2地址` 平台尾巴。从右侧识别与发布位置相符的地点标记，保留正文里的年份、图片编号等普通数字。旧采集数据中，发布位置与地址尾巴可能使用同一城市下的不同地名写法，脚本也识别可确认的「城市·地点」形式。源 CSV、发布位置列和其他原有字段不变。没有识别到可确认的平台尾巴时，整条记录按「移除地址尾巴删除」单独计数。

## 本地运行

需要 Python 3.9 或更新版本及 Asia/Shanghai 时区数据。在本目录运行：

```bash
python preprocess_weibo.py ../../former/weibo_results_former results
```

- `results/YYYY/*_dedup_domestic.csv` 保留原有列、月度文件结构和原记录顺序。
- `results/monthly_counts.csv` 含逐月与全量统计。
- `results/observation_location_mismatch_removed.csv` 给出观测地、发布位置、正文证据和原记录定位。
- `results/address_tail_removed.csv` 逐条记录未能确认并移除地址尾巴的记录。
- `results/duplicates.csv`、`foreign_removed.csv`、`location_undetermined_removed.csv` 是此前三类删行明细。记录序号从源 CSV 表头后的第一条数据记录起算。

## 地名数据

- `data/cities500.zip` 为 [GeoNames 全球城市地名表](https://www.geonames.org/export/)，以 CC BY 许可发布。
- `data/country_aliases.csv` 来自本地 [Debian iso-codes](https://salsa.debian.org/iso-codes-team/iso-codes) 及补充别名。
- `data/domestic_aliases.txt` 和 `observation_places.py` 提供脚本使用的国内地名、行政隶属关系和地点匹配规则。
