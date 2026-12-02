"""Download public Weibo images referenced by the final monthly CSV records."""

import argparse
import csv
import fcntl
import json
import os
import re
import sqlite3
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_RECORDS = HERE.parent / "sunset_records/step3_results/inference/records"
URL_COLUMN = re.compile(r"微博图片url(?:[0-9]+)?")
MONTHLY_FILE = re.compile(r"weibo_results_([0-9]{4})([0-9]{2})_time_lat_lon\.csv")
IMAGE_NAME = re.compile(r"[A-Za-z0-9_-]+\.(?:jpe?g|png|gif|webp|bmp|tiff?|avif)", re.I)
CDN = re.compile(r"w[xw][1-4]\.sinaimg\.cn")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Referer": "https://weibo.com/",
    "Accept-Encoding": "identity",
}
TIMEOUT = (12, 60)
THREAD = threading.local()
FIELDS = ("图片文件名", "本地图片路径", "首选图片URL")


@dataclass(frozen=True)
class Photo:
    name: str
    path: str
    url: str


@dataclass(frozen=True)
class Result:
    status: str
    size: int = 0
    error: str = ""
    connection_problem: bool = False


class NetworkUnavailable(RuntimeError):
    pass


def parse_url(value):
    markdown = re.fullmatch(r"\[https?://[^\]]+\]\((https?://[^)]+)\)", value)
    url = markdown.group(1) if markdown else value
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"https", "http"}
        or not parsed.hostname
        or not CDN.fullmatch(parsed.hostname)
        or parsed.netloc != parsed.hostname
    ):
        raise ValueError("无法识别的微博图片主机或 URL")
    name = unquote(parsed.path.rsplit("/", 1)[-1])
    if not IMAGE_NAME.fullmatch(name):
        raise ValueError("无法识别的图片文件名")
    return parsed._replace(scheme="https").geturl(), name


def open_csv(path, mode):
    return path.open(mode, encoding="utf-8-sig", newline="")


def make_manifest(records, work):
    photos = {}
    counts = Counter()
    target = work / "image_manifest.csv"
    temp = target.with_suffix(".csv.tmp")
    sources = sorted(records.rglob("*_time_lat_lon.csv"))
    if not sources:
        raise ValueError(f"找不到最终月度 CSV：{records}")
    image_dir = work / "图片"
    legacy_names = {path.name for path in image_dir.iterdir() if path.is_file()} if image_dir.is_dir() else set()
    with open_csv(temp, "w") as f:
        output = csv.writer(f)
        output.writerow(("输入文件", "CSV记录序号", "图片列", "原始图片URL", *FIELDS))
        for source in sources:
            match = MONTHLY_FILE.fullmatch(source.name)
            if not match:
                raise ValueError(f"无法识别月度文件名：{source}")
            year, month = match.groups()
            filename = source.relative_to(records).as_posix()
            counts["月度CSV"] += 1
            with open_csv(source, "r") as f:
                reader = csv.DictReader(f, strict=True)
                columns = [field for field in reader.fieldnames or [] if URL_COLUMN.fullmatch(field)]
                if not columns:
                    raise ValueError(f"缺少图片列：{source}")
                for number, row in enumerate(reader, 1):
                    counts["微博行数"] += 1
                    for column in columns:
                        raw = row[column].strip()
                        if not raw or raw.lower() in {"nan", "none"}:
                            continue
                        counts["链接数"] += 1
                        try:
                            url, name = parse_url(raw)
                        except ValueError as error:
                            raise ValueError(f"{filename} 第 {number} 条 {column}：{error}") from error
                        if name not in photos:
                            if name in legacy_names:
                                relative = Path("图片") / name
                            else:
                                relative = Path("图片") / year / month / name
                            photos[name] = Photo(name, relative.as_posix(), url)
                        photo = photos[name]
                        if urlsplit(url).path != urlsplit(photo.url).path:
                            raise ValueError(f"同名图片有不同 CDN 路径：{name}")
                        output.writerow((filename, number, column, raw, photo.name, photo.path, photo.url))
    temp.replace(target)
    counts["独立图片"] = len(photos)
    counts["重复引用"] = counts["链接数"] - len(photos)
    return photos, counts


def validate_image(path):
    with Image.open(path) as image:
        if image.width < 1 or image.height < 1:
            raise ValueError("图片尺寸异常")
        image.verify()


def session():
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
        THREAD.session.headers.update(HEADERS)
    return THREAD.session


def fetch(url, target):
    for _ in range(5):
        url, _ = parse_url(url)
        with session().get(url, timeout=TIMEOUT, stream=True, allow_redirects=False) as response:
            status = response.status_code
            if status in {301, 302, 303, 307, 308} and response.headers.get("Location"):
                url = urljoin(url, response.headers["Location"])
                continue
            if status in {404, 410}:
                return Result("未找到", error=f"HTTP {status}")
            if status in {429, 502, 503, 504}:
                raise NetworkUnavailable(f"HTTP {status}")
            if status != 200:
                raise ValueError(f"HTTP {status}")
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
            if content_type and not (content_type.startswith("image/") or content_type == "application/octet-stream"):
                raise ValueError(f"响应类型 {content_type}")
            with target.open("wb") as f:
                for chunk in response.iter_content(256 * 1024):
                    f.write(chunk)
            size = target.stat().st_size
            length = response.headers.get("Content-Length")
            if size == 0 or (length and not response.headers.get("Content-Encoding") and size != int(length)):
                raise ValueError("图片为空或下载不完整")
            validate_image(target)
            return Result("下载成功", size)
    raise ValueError("CDN 重定向次数过多")


def download(photo, work, attempts):
    target = work / photo.path
    temp = target.with_name(target.name + ".part")
    error = ""
    connection_problem = False
    for attempt in range(attempts):
        try:
            result = fetch(photo.url, temp)
            if result.status == "下载成功":
                temp.replace(target)
            return result
        except (OSError, ValueError, NetworkUnavailable) as exc:
            error = str(exc)
            connection_problem = isinstance(exc, (NetworkUnavailable, requests.ConnectionError, requests.Timeout))
            if isinstance(exc, OSError) and exc.errno in {28, 30, 122}:
                raise
        finally:
            temp.unlink(missing_ok=True)
        if attempt + 1 < attempts:
            time.sleep(1.5 * (attempt + 1))
    return Result("失败", error=error, connection_problem=connection_problem)


def init_database(work):
    db = sqlite3.connect(work / "download_state.sqlite3")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""
        CREATE TABLE IF NOT EXISTS images (
          name TEXT PRIMARY KEY, path TEXT NOT NULL, url TEXT NOT NULL,
          status TEXT NOT NULL, bytes INTEGER NOT NULL, error TEXT NOT NULL
        )
    """)
    return db


def store_result(db, photo, result):
    db.execute("INSERT OR REPLACE INTO images VALUES (?, ?, ?, ?, ?, ?)",
               (photo.name, photo.path, photo.url, result.status, result.size, result.error))


def pending_photos(db, photos, work, report, retry_missing):
    old = {r[0]: r[1:] for r in db.execute("SELECT name, path, url, status, bytes FROM images")}
    pending = []
    parents = set()
    for photo in photos.values():
        previous = old.get(photo.name)
        target = work / photo.path
        if target.is_file():
            size = target.stat().st_size
            if previous and previous[:2] == (photo.path, photo.url) and previous[2] in {"下载成功", "复用图片"} and previous[3] == size:
                report[previous[2]] += 1
                report["图片字节数"] += size
                continue
            try:
                validate_image(target)
            except (OSError, ValueError):
                pass
            else:
                store_result(db, photo, Result("复用图片", size))
                report["复用图片"] += 1
                report["图片字节数"] += size
                continue
        if previous and previous[:2] == (photo.path, photo.url) and previous[2] == "未找到" and not retry_missing:
            report["未找到"] += 1
            continue
        if previous:
            db.execute("DELETE FROM images WHERE name = ?", (photo.name,))
        pending.append(photo)
        parents.add(target.parent)
    for parent in parents:
        parent.mkdir(parents=True, exist_ok=True)
    db.commit()
    report["待处理"] = len(pending)
    return pending


def save_summary(work, report):
    dest = work / "download_summary.json"
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(dict(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(dest)


def download_queue(db, pending, work, report, workers, attempts):
    initial = len(pending)
    print(f"待下载 {initial:,} 张，复用 {report['复用图片']:,} 张", flush=True)
    iterator = iter(pending)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}

        def queue_next():
            photo = next(iterator, None)
            if photo:
                active[pool.submit(download, photo, work, attempts)] = photo

        for _ in range(min(workers * 2, initial)):
            queue_next()
        completed = 0
        started = time.monotonic()
        recent = deque(maxlen=64)
        network_paused = False
        try:
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    photo = active.pop(future)
                    result = future.result()
                    store_result(db, photo, result)
                    report[result.status] += 1
                    report["待处理"] -= 1
                    report["图片字节数"] += result.size
                    completed += 1
                    recent.append(result.connection_problem)
                    if not network_paused and len(recent) == recent.maxlen and sum(recent) >= 56:
                        network_paused = True
                        report["暂停原因"] = "近期多数连接失败"
                        print("近期多数请求连接失败，停止派发新任务并保存进度。", flush=True)
                    if not network_paused:
                        queue_next()
                    if completed % 250 == 0:
                        db.commit()
                        save_summary(work, report)
                        elapsed = time.monotonic() - started
                        print(f"本次已处理 {completed:,}/{initial:,}，{completed / elapsed:.1f} 张/秒，"
                              f"成功 {report['下载成功']:,}，未找到 {report['未找到']:,}，失败 {report['失败']:,}", flush=True)
        finally:
            db.commit()
            save_summary(work, report)
            for future in active:
                future.cancel()


def write_failures(db, work, photos):
    target = work / "failed_downloads.csv"
    temp = target.with_suffix(".csv.tmp")
    with open_csv(temp, "w") as f:
        writer = csv.writer(f)
        writer.writerow((*FIELDS, "状态", "错误"))
        for row in db.execute("SELECT name, path, url, status, error FROM images WHERE status IN ('失败','未找到') ORDER BY name"):
            if row[0] in photos and photos[row[0]].path == row[1] and photos[row[0]].url == row[2]:
                writer.writerow(row)
    temp.replace(target)


def main(args):
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        photos, report = make_manifest(args.records.resolve(), work)
        print(dict(report), flush=True)
        if args.manifest_only:
            return
        for key in ("下载成功", "复用图片", "未找到", "失败", "待处理", "图片字节数"):
            report[key] = 0
        db = init_database(work)
        try:
            pending = pending_photos(db, photos, work, report, args.retry_missing)
            save_summary(work, report)
            try:
                download_queue(db, pending, work, report, args.workers, args.attempts)
            finally:
                write_failures(db, work, photos)
        finally:
            db.close()
        print(dict(report), flush=True)
        if report["失败"] or report["未找到"] or report["待处理"]:
            raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--output", type=Path, default=HERE, help="图片、明细和下载状态目录")
    parser.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    parser.add_argument("--attempts", type=int, default=3, help="每张图片的最大请求尝试次数")
    parser.add_argument("--manifest-only", action="store_true", help="只生成 CSV 行与图片文件的对应清单")
    parser.add_argument("--retry-missing", action="store_true", help="重新请求之前返回 404 或 410 的图片")
    options = parser.parse_args()
    if options.workers < 1 or options.attempts < 1:
        parser.error("--workers 和 --attempts 须为正整数")
    try:
        main(options)
    except KeyboardInterrupt:
        print("中断，已保存进度。", flush=True)
        raise SystemExit(130) from None
