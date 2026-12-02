"""Add detailed Amap coordinates to the step 3 monthly records."""
import argparse
import csv
import fcntl
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests

ENDPOINT = "https://restapi.amap.com/v3/geocode/geo"
COLUMNS = ("GeoNames经度", "GeoNames纬度", "高德经度", "高德纬度")
SEPARATORS = re.compile(r"[·・•‧]")
HAN_NAME = re.compile(r"[\u3400-\u9fff]+")


def open_csv(path, mode):
    return path.open(mode, encoding="utf-8-sig", newline="")


def city_name(name):
    return name.removesuffix("市")


@lru_cache(maxsize=1)
def county_parents():
    project = Path(__file__).resolve().parent.parent
    archives = (project / "post_to_record/data/CN.zip", project / "former/post_to_record/data/CN.zip")
    archive_path = next((path for path in archives if path.is_file()), None)
    if archive_path is None:
        raise FileNotFoundError("缺少用于识别县级市上级地市的 GeoNames CN.zip")
    prefectures = {}
    counties = defaultdict(set)
    with ZipFile(archive_path) as archive, archive.open("CN.txt") as stream:
        for line in stream:
            fields = line.decode("utf-8").rstrip("\n").split("\t")
            level = fields[7]
            if level not in {"ADM2", "ADM3"} or not fields[11]:
                continue
            code = tuple(fields[10:12])
            names = [name for name in fields[3].split(",") if HAN_NAME.fullmatch(name)]
            cities = [city_name(name) for name in names if name.endswith("市")]
            if level == "ADM2" and names:
                # Prefer the full prefectural-city alias within each administrative code.
                formal_region = next((name for name in names if name.endswith(("自治州", "地区", "盟"))), names[0])
                canonical = next(iter(cities), formal_region)
                prefectures[code] = canonical, set(names) | {city_name(name) for name in names}
            elif level == "ADM3" and cities:
                for name in cities:
                    counties[name].add(code)
                    counties[name + "市"].add(code)
    prefecture_names = {alias for _, aliases in prefectures.values() for alias in aliases}
    return {county: prefectures[next(iter(codes))][0] for county, codes in counties.items()
            if county not in prefecture_names and len(codes) == 1 and next(iter(codes)) in prefectures}


def address_pair(location):
    parts = SEPARATORS.split(location, maxsplit=1)
    if len(parts) != 2:
        return None
    city = parts[0].strip()
    address = "".join(part.strip() for part in SEPARATORS.split(parts[1]))
    if not city or not address:
        return None
    return county_parents().get(city, city), address


def interpret(payload, city, address):
    if not isinstance(payload, dict) or payload.get("status") != "1":
        code = payload.get("infocode") if isinstance(payload, dict) else None
        code = code if isinstance(code, str) and re.fullmatch(r"[0-9]{5,6}", code) else "未知"
        return "接口错误", "", "", "", "", code
    matches = payload.get("geocodes")
    if not isinstance(matches, list):
        return "响应未确认", "", "", "", "", ""
    for match in matches:
        if not isinstance(match, dict) or not isinstance(location := match.get("location"), str):
            continue
        try:
            lon, lat = (part.strip() for part in location.split(","))
            x, y = float(lon), float(lat)
        except ValueError:
            continue
        if math.isfinite(x) and math.isfinite(y) and -180 <= x <= 180 and -90 <= y <= 90:
            return "成功", lon, lat, match.get("level") or "", match.get("formatted_address") or "", ""
    return "无结果" if not matches else "无有效坐标", "", "", "", "", ""


def cache_results(db):
    results = {(city, address): (status, lon, lat, level, formatted, code)
               for city, address, status, lon, lat, level, formatted, code in db.execute("SELECT * FROM geocodes")}
    for city, address, candidates in db.execute("SELECT * FROM responses"):
        if results[city, address][0] not in {"接口错误", "响应未确认"}:
            results[city, address] = interpret({"status": "1", "geocodes": json.loads(candidates)}, city, address)
    return results


def scan(records):
    paths = sorted(records.rglob("*_time_lat_lon.csv"))
    if not paths:
        raise ValueError("找不到步骤 3 的月度 CSV")
    pairs = Counter()
    for path in paths:
        with open_csv(path, "r") as source:
            reader = csv.DictReader(source, strict=True)
            if not {"经度", "纬度", "发布位置"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"坐标或发布位置列缺失：{path.name}")
            for row in reader:
                pair = address_pair(row["发布位置"])
                if pair:
                    pairs[pair] += 1
    return paths, pairs


def open_cache(path):
    db = sqlite3.connect(path)
    db.execute("""
        CREATE TABLE IF NOT EXISTS geocodes (
            city TEXT NOT NULL, address TEXT NOT NULL, status TEXT NOT NULL,
            lon TEXT NOT NULL DEFAULT '', lat TEXT NOT NULL DEFAULT '', level TEXT NOT NULL DEFAULT '',
            formatted TEXT NOT NULL DEFAULT '', code TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (city, address)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS responses (
            city TEXT NOT NULL, address TEXT NOT NULL, candidates_json TEXT NOT NULL,
            PRIMARY KEY (city, address)
        )
    """)
    return db


def run_queries(db, pairs, key, limit, delay, checkpoint):
    cached = set(db.execute("SELECT city, address FROM geocodes"))
    attempts = 0
    stop = ""
    provider_streak = 0
    with requests.Session() as session:
        for (city, address), _ in pairs.most_common():
            if attempts >= limit:
                break
            if (city, address) in cached:
                continue
            db.execute("INSERT INTO geocodes(city, address, status) VALUES (?, ?, '响应未确认')", (city, address))
            db.commit()
            attempts += 1
            try:
                response = session.get(
                    ENDPOINT,
                    params={"key": key, "city": city, "address": address, "output": "json"},
                    timeout=(10, 20),
                    allow_redirects=False,
                )
                if response.status_code == 200:
                    payload = response.json()
                    result = interpret(payload, city, address)
                    if (isinstance(payload, dict) and payload.get("status") == "1"
                            and isinstance(payload.get("geocodes"), list)):
                        fields = ("level", "location", "formatted_address", "province", "city", "district", "adcode")
                        candidates = [{field: candidate.get(field) for field in fields}
                                      for candidate in payload["geocodes"] if isinstance(candidate, dict)]
                        db.execute("INSERT INTO responses VALUES (?, ?, ?)",
                                   (city, address, json.dumps(candidates, ensure_ascii=False)))
                else:
                    result = ("接口错误", "", "", "", "", f"HTTP {response.status_code}")
            except (requests.RequestException, ValueError):
                result = ("响应未确认", "", "", "", "", "")
            db.execute(
                "UPDATE geocodes SET status=?, lon=?, lat=?, level=?, formatted=?, code=? WHERE city=? AND address=?",
                (*result, city, address),
            )
            db.commit()
            provider_error = result[0] == "接口错误" and result[-1].startswith("3")
            provider_streak = provider_streak + 1 if provider_error else 0
            if (result[0] in {"接口错误", "响应未确认"} and not provider_error) or provider_streak >= 5:
                stop = result[0] + (f"（{result[-1]}）" if result[-1] else "")
                print(f"第 {attempts:,} 次正式请求后暂停：{stop}", flush=True)
                break
            if attempts % 100 == 0:
                print(f"本次已发送 {attempts:,} 次正式查询", flush=True)
            if attempts % 500 == 0:
                checkpoint(attempts, "查询进行中")
            time.sleep(delay)
    return attempts, stop


def export(records, paths, output, pairs, db, attempts, stop):
    cached = cache_results(db)
    missing = ("待查询", "", "", "", "", "")
    totals = Counter()
    with TemporaryDirectory(prefix=".step4-", dir=output) as temp:
        stage = Path(temp)
        with open_csv(stage / "address_queries.csv", "w") as report:
            writer = csv.writer(report)
            writer.writerow(("city", "address", "引用行数", "查询状态", *COLUMNS[2:], "匹配级别", "高德匹配地址", "接口状态码"))
            for pair, count in pairs.items():
                writer.writerow((*pair, count, *cached.get(pair, missing)))
        with open_csv(stage / "monthly_counts.csv", "w") as report:
            stats = csv.writer(report)
            fields = ("输入行数", "含有效分隔地址", "无详细地址", "已填详细坐标", "有地址但详细坐标留空")
            stats.writerow(("输入文件", *fields))
            for path in paths:
                relative = path.relative_to(records)
                target = stage / "records" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                counts = Counter()
                with open_csv(path, "r") as source, open_csv(target, "w") as dest:
                    reader = csv.DictReader(source, strict=True)
                    columns = []
                    for name in reader.fieldnames:
                        if name == "经度":
                            columns.append(COLUMNS[0])
                        elif name == "纬度":
                            columns.extend(COLUMNS[1:])
                        else:
                            columns.append(name)
                    writer = csv.DictWriter(dest, columns)
                    writer.writeheader()
                    for row in reader:
                        counts["输入行数"] += 1
                        pair = address_pair(row["发布位置"])
                        if pair:
                            counts["含有效分隔地址"] += 1
                            status, lon, lat, *_ = cached.get(pair, missing)
                            counts["已填详细坐标" if status == "成功" else "有地址但详细坐标留空"] += 1
                        else:
                            counts["无详细地址"] += 1
                            lon = lat = ""
                        row.update(zip(COLUMNS, (row.pop("经度"), row.pop("纬度"), lon, lat), strict=True))
                        writer.writerow(row)
                stats.writerow((relative.as_posix(), *(counts[field] for field in fields)))
                totals.update(counts)
            stats.writerow(("合计", *(totals[field] for field in fields)))
        statuses = Counter(cached.get(pair, missing)[0] for pair in pairs)
        summary = {
            "月度文件": len(paths), "不同查询组合": len(pairs), "本次已发送API请求": attempts,
            "本批累计登记查询": len(pairs) - statuses["待查询"],
            "查询组合统计": dict(statuses), "微博行数统计": dict(totals),
            "详细坐标系": "GCJ-02", "暂停原因": stop,
        }
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for source in sorted(stage.rglob("*")):
            if source.is_file():
                target = output / source.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main(args):
    records, output = args.records.resolve(), args.output.resolve()
    if output == records or records in output.parents or output in records.parents:
        raise ValueError("输出目录与输入目录不能互相包含")
    key = os.environ.get("AMAP_WEB_KEY", "").strip()
    if args.max_requests and not key:
        raise ValueError("付费查询需要通过环境变量 AMAP_WEB_KEY 提供 Web 服务 Key")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".geocode.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths, pairs = scan(records)
        db = open_cache(output / "amap_cache.sqlite3")
        try:
            checkpoint = partial(export, records, paths, output, pairs, db)
            attempts, stop = run_queries(db, pairs, key, args.max_requests, args.delay, checkpoint)
            checkpoint(attempts, stop)
        finally:
            db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-requests", type=int, default=0, help="本轮付费查询上限，默认不发请求")
    parser.add_argument("--delay", type=float, default=1.1, help="正式请求之间额外等待的秒数")
    args = parser.parse_args()
    if args.max_requests < 0 or not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--max-requests 和 --delay 必须非负")
    main(args)
