"""Download public data and encoder files into the project's ignored paths."""
import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BGE = "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/"
BGE_FILES = {
    "config.json": "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "model.safetensors": "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
}


def matches_hash(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest() == expected


def valid_cities(path):
    with ZipFile(path) as archive:
        return "cities500.txt" in archive.namelist() and archive.testzip() is None


def ensure(url, target, validate):
    if target.is_file():
        if not validate(target):
            raise ValueError(f"现有文件校验失败：{target}")
        print(f"已存在且通过校验：{target}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        partial = Path(stream.name)
        try:
            with urlopen(url, timeout=60) as body:
                shutil.copyfileobj(body, stream)
            stream.close()
            if not validate(partial):
                raise ValueError(f"下载文件校验失败：{url}")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    print(f"已下载：{target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=("embedding", "geonames", "all"))
    args = parser.parse_args()
    if args.asset in ("embedding", "all"):
        for name, sha in BGE_FILES.items():
            ensure(BGE + name, HERE / "model/assets/bge/encoder" / name,
                   lambda path, sha=sha: matches_hash(path, sha))
    if args.asset in ("geonames", "all"):
        ensure("https://download.geonames.org/export/dump/cities500.zip",
               HERE / "preprocess/data/cities500.zip", valid_cities)


if __name__ == "__main__":
    main()
