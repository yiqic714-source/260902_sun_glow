"""Prepare sunset ranking thumbnails and anonymous participant links."""
import argparse
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from image_data import DOWNLOADS, MANIFEST, OUTPUT, image_index, open_csv
from store import GROUP_SIZE, GROUPS, initialize


def thumbnail(path):
    try:
        with Image.open(path) as source:
            source.draft("RGB", (1000, 750))
            photo = ImageOps.exif_transpose(source)
            photo.thumbnail((1000, 750), Image.Resampling.LANCZOS)
            return photo.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def prepare(manifest, downloads, output, size, people, seed):
    if output.exists():
        raise FileExistsError(f"评分目录已存在：{output}")
    if size < GROUP_SIZE * GROUPS:
        raise ValueError("图片池至少应容纳一个人的四组")
    output.parent.mkdir(parents=True, exist_ok=True)
    originals = image_index(manifest)
    names = list(originals)
    random.Random(seed).shuffle(names)
    with TemporaryDirectory(prefix=".ranking-", dir=output.parent) as temp:
        stage = Path(temp) / "ranking"
        stage.mkdir(mode=0o700)
        (stage / "thumbnails").mkdir()
        images, rows, posts = [], [], set()
        with ThreadPoolExecutor(max_workers=12) as pool:
            def preview(name):
                return thumbnail(downloads / originals[name][0])

            for start in range(0, len(names), 60):
                batch = names[start:start + 60]
                for name, photo in zip(batch, pool.map(preview, batch), strict=True):
                    path, post = originals[name]
                    if photo is None or post in posts:
                        continue
                    posts.add(post)
                    images.append((name, path))
                    rows.append((name, path, *post))
                    photo.save(stage / "thumbnails" / f"{len(images)}.jpg", quality=82)
                    if len(images) == size:
                        break
                if len(images) == size:
                    break
        if len(images) < size:
            raise ValueError(f"可用的独立微博图片只有 {len(images)} 张")
        invites = initialize(stage / "ranking.sqlite3", images, people)
        invitations = stage / "participant_links.csv"
        with open_csv(invitations, "w") as f:
            writer = csv.writer(f)
            writer.writerow(("参与者编号", "邀请路径"))
            writer.writerows((number, f"/#{token}") for number, token in invites)
        invitations.chmod(0o600)
        with open_csv(stage / "image_pool.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(("image_id", "image_path", "输入文件", "CSV记录序号"))
            writer.writerows(rows)
        stage.rename(output)
    print(f"已准备 {size:,} 张图片和 {people} 个独立邀请链接", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--images", type=int, default=900)
    parser.add_argument("--participants", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.participants < 1:
        parser.error("--participants 必须为正整数")
    prepare(args.manifest, args.downloads, args.output, args.images, args.participants, args.seed)
