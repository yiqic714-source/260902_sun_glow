"""Shared image manifest and manual sunset score I/O."""
import csv
import re
from pathlib import Path

STEP5 = Path(__file__).resolve().parent.parent
PROJECT = STEP5.parent
DOWNLOADS = PROJECT / "weibo_image_download"
MANIFEST = DOWNLOADS / "image_manifest.csv"
RECORDS = STEP5 / "step4_results/records"
OUTPUT = STEP5 / "step5_results/ranking"
URL_COLUMN = re.compile(r"微博图片url[0-9]+")
IMAGE_ID = re.compile(r"[A-Za-z0-9_.-]+")


def open_csv(path, mode):
    return path.open(mode, encoding="utf-8-sig", newline="")


def image_rows(manifest):
    with open_csv(manifest, "r") as f:
        for row in csv.DictReader(f, strict=True):
            name = row["图片文件名"]
            path = Path(row["本地图片路径"])
            if (not IMAGE_ID.fullmatch(name) or path.is_absolute() or ".." in path.parts
                    or not path.parts or path.parts[0] != "图片" or path.name != name):
                raise ValueError(f"图片清单路径异常：{path}")
            yield name, path.as_posix(), row


def image_index(manifest):
    images = {}
    for name, path, row in image_rows(manifest):
        post = (row["输入文件"], int(row["CSV记录序号"]))
        if images.setdefault(name, (path, post))[0] != path:
            raise ValueError(f"同一张图片有不同本地路径：{name}")
    if not images:
        raise ValueError("图片清单为空")
    return images
