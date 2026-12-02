"""Preserve reviewed step-3 samples and draw more unique posts from the window pool."""
import argparse
import csv
import random
from pathlib import Path

from prepare_step3 import TRAINING_FIELDS, open_csv, text_key


def extend(candidates, labels, output, size, seed):
    with open_csv(labels, "r") as stream:
        existing = list(csv.DictReader(stream, strict=True))
    seen = {text_key(row["微博正文"]) for row in existing}
    ids = [int(row["样本编号"]) for row in existing]
    if (len(seen) != len(existing) or sorted(ids) != list(range(1, len(ids) + 1))
            or any(row["是否描述今天"] not in {"是", "否"} for row in existing)):
        raise ValueError("原标注须有连续且唯一的样本编号、无重复正文，且已填完是或否")
    needed = size - len(existing)
    if needed < 1:
        raise ValueError("目标样本数须大于原标注数")
    paths = sorted(candidates.rglob("*_window.csv"))
    if not paths:
        raise ValueError("找不到窗口内候选文件")
    rng = random.Random(seed)
    count = 0
    sampled = []
    for path in paths:
        with open_csv(path, "r") as stream:
            for row in csv.DictReader(stream, strict=True):
                key = text_key(row["微博正文"])
                if key in seen:
                    continue
                seen.add(key)
                count += 1
                if len(sampled) < needed:
                    sampled.append(row)
                else:
                    index = rng.randrange(count)
                    if index < needed:
                        sampled[index] = row
    if len(sampled) != needed:
        raise ValueError(f"可扩充的独立正文只有 {count} 条")
    rng.shuffle(sampled)
    with open_csv(output, "x") as stream:
        writer = csv.DictWriter(stream, TRAINING_FIELDS)
        writer.writeheader()
        writer.writerows({**row, "是否描述今天": ""} for row in existing)
        for number, row in enumerate(sampled, start=len(existing) + 1):
            item = {field: row[field] for field in TRAINING_FIELDS[1:-1]}
            writer.writerow({"样本编号": number, **item, "是否描述今天": ""})
    print(f"保留 {len(existing)} 条已标注样本，新增 {needed} 条待标注样本")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    extend(args.candidates, args.labels, args.output, args.size, args.seed)
