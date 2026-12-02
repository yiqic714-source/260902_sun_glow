"""Attach image scores and aggregate daily 1° cell scores from valid observations."""
import argparse
import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from image_data import MANIFEST, OUTPUT, RECORDS, URL_COLUMN, image_rows, open_csv

SCORE = "晚霞得分"
A = ("高德经度", "高德纬度")
G = ("GeoNames经度", "GeoNames纬度")
DAY = "晚霞出现日期"


def read_scores(path):
    values = {}
    with open_csv(path, "r") as f:
        reader = csv.DictReader(f, strict=True)
        if not {"image_id", SCORE}.issubset(reader.fieldnames or ()):
            raise ValueError(f"图片得分文件缺少 image_id 或 {SCORE} 列")
        for row in reader:
            name = row["image_id"]
            if not name or name in values:
                raise ValueError(f"图片缺少编号或编号重复：{name}")
            value = row[SCORE].strip()
            if row.get("decision") in {"no_sunset", "uncertain"} or not value or value.lower() == "nan":
                values[name] = math.nan
            else:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"图片分数不是有限数值：{name}")
                values[name] = value
    return values


def location(row, fields):
    x, y = [float(row[field] or "nan") for field in fields]
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    if not (-180 <= x <= 180 and -90 <= y <= 90):
        raise ValueError("经纬度超出范围")
    return min(math.floor(x), 179) + 0.5, min(math.floor(y), 89) + 0.5


def write_grid(path, grid):
    with open_csv(path, "w") as f:
        writer = csv.writer(f)
        writer.writerow(("经度", "纬度", DAY, SCORE))
        for key, values in sorted(grid.items()):
            writer.writerow((*key, float(np.quantile(values, 0.75, method="linear"))))


def publish_scored(records, manifest, scores_path, output):
    records, output = records.resolve(), output.resolve()
    if output.exists() or records in output.parents or output in records.parents:
        raise ValueError("输出必须是与输入目录分开的新目录")
    scores = read_scores(scores_path)
    by_file = defaultdict(dict)
    referenced = set()
    for name, _, row in image_rows(manifest):
        group = by_file[row["输入文件"]]
        key = int(row["CSV记录序号"]), row["图片列"]
        if key in group:
            raise ValueError(f"图片清单出现重复的微博图片槽位：{key}")
        group[key] = name, row["原始图片URL"]
        referenced.add(name)
    if missing := referenced.difference(scores):
        raise ValueError(f"还有 {len(missing):,} 张图片没有打分结果。未取得分数的图片也应有一行 NaN。")
    paths = sorted(records.rglob("*_time_lat_lon.csv"))
    if not paths:
        raise ValueError("找不到步骤 4 月度 CSV")
    all_coords, amap_only = defaultdict(list), defaultdict(list)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage5-grid-", dir=output.parent) as root:
        stage = Path(root) / "export"
        stage.mkdir()
        for path in paths:
            relative = path.relative_to(records)
            lookup = by_file.pop(relative.as_posix(), {})
            dest = stage / "records" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open_csv(path, "r") as source, open_csv(dest, "w") as target:
                reader = csv.DictReader(source, strict=True)
                mapping = {name: SCORE + name.removeprefix("微博图片url")
                           for name in reader.fieldnames if URL_COLUMN.fullmatch(name)}
                if not mapping or not {DAY, *A, *G}.issubset(reader.fieldnames):
                    raise ValueError(f"月度 CSV 缺少所需列：{relative}")
                fields = []
                for name in reader.fieldnames:
                    fields.append(name)
                    if name in mapping:
                        fields.append(mapping[name])
                writer = csv.DictWriter(target, [*fields, SCORE])
                writer.writeheader()
                for i, row in enumerate(reader, 1):
                    valid = []
                    for url, column in mapping.items():
                        entry = lookup.pop((i, url), None)
                        original = row[url].strip()
                        if entry is None:
                            if original and original.lower() not in {"nan", "none"}:
                                raise ValueError(f"微博图片链接未在清单中找到：{relative} 第 {i} 条 {url}")
                            score = math.nan
                        else:
                            name, expected = entry
                            if original != expected:
                                raise ValueError(f"微博图片链接与清单不一致：{relative} 第 {i} 条 {url}")
                            score = scores[name]
                        row[column] = score
                        if not math.isnan(score):
                            valid.append(score)
                    best = max(valid, default=math.nan)
                    writer.writerow({**row, SCORE: best})
                    if not valid:
                        continue
                    day = date.fromisoformat(row[DAY]).isoformat()
                    amap = location(row, A)
                    point = amap or location(row, G)
                    if point:
                        all_coords[(*point, day)].append(best)
                    if amap:
                        amap_only[(*amap, day)].append(best)
            if lookup:
                raise ValueError(f"图片清单有未匹配的微博记录：{relative}")
        if by_file:
            raise ValueError("图片清单有未匹配的月份")
        write_grid(stage / "grid_amap_or_geonames.csv", all_coords)
        write_grid(stage / "grid_amap_only.csv", amap_only)
        stage.rename(output)
    print(f"坐标回退网格 {len(all_coords):,} 个日期，纯高德网格 {len(amap_only):,} 个日期", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="列为 image_id,晚霞得分 的逐图 CSV")
    parser.add_argument("output", type=Path, help="新的输出目录")
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    publish_scored(args.records, args.manifest, args.scores, args.output)
