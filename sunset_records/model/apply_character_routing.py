"""Train the character model and export records allowed into date recognition."""
import argparse
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from compare_routing import bodies_of, labeled_rows, predict, truth_of
from cross_validate_routing import fit


def export_month(source, target, relative, model, deleted):
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        fields = rows.fieldnames or []
        if "微博正文" not in fields:
            raise ValueError(f"{source} 缺少微博正文列")
        with target.open("w", encoding="utf-8-sig", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=fields)
            writer.writeheader()
            total = kept = 0
            for batch in iter(lambda: list(islice(rows, 512)), []):
                if any(None in row or any(value is None for value in row.values()) for row in batch):
                    raise ValueError(f"{source} 的字段数异常，位于第 {total+1} 条附近")
                decisions = predict(bodies_of(batch), model)
                for row, (label, score) in zip(batch, decisions, strict=True):
                    total += 1
                    if label == "进入删除行":
                        deleted.writerow([relative.as_posix(), total, f"{score:.9f}"])
                    else:
                        writer.writerow(row)
                        kept += 1
    return total, total-kept, kept


def apply(labels, inputs, output, threshold):
    inputs, output = inputs.resolve(), output.resolve()
    if output == inputs or inputs in output.parents:
        raise ValueError("输出目录须位于输入目录之外")
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    sources = sorted(inputs.rglob("*_dedup_domestic.csv"))
    if not sources:
        raise ValueError(f"没有找到月度预处理 CSV：{inputs}")
    labels_hash = hashlib.sha256(labels.read_bytes()).hexdigest()
    rows = labeled_rows(labels)
    if hashlib.sha256(labels.read_bytes()).hexdigest() != labels_hash:
        raise ValueError("标注文件在读取期间发生变化")
    targets = truth_of(rows)
    model = {
        "classifier": fit("character", np.asarray(bodies_of(rows), dtype=object),
                          targets, np.arange(len(rows))),
        "method": "character",
        "threshold": threshold,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".routing-", dir=output.parent) as stage:
        root = Path(stage)/"export"
        root.mkdir()
        joblib.dump(model, root/"character.joblib", compress=3)
        total = removed = kept = 0
        with (root/"monthly_counts.csv").open("w", encoding="utf-8-sig", newline="") as counts_file, (
            root/"deleted_rows.csv"
        ).open("w", encoding="utf-8-sig", newline="") as deleted_file:
            counts = csv.writer(counts_file)
            deleted = csv.writer(deleted_file)
            counts.writerow(["输入文件", "输出文件", "输入行数", "模型删除行数", "保留行数"])
            deleted.writerow(["输入文件", "预处理记录序号", "删除分数"])
            for source in sources:
                relative = source.relative_to(inputs)
                target = relative.with_name(relative.stem + "_date_candidates.csv")
                n, rejected, accepted = export_month(source, root/target, relative, model, deleted)
                counts.writerow([relative.as_posix(), target.as_posix(), n, rejected, accepted])
                total += n
                removed += rejected
                kept += accepted
            counts.writerow(["合计", "", total, removed, kept])
        meta = {
            "labels": labels.name, "labels_sha256": labels_hash, "training_rows": len(rows),
            "method": "character", "threshold": threshold, "files": len(sources),
            "input_rows": total, "deleted_rows": removed, "kept_rows": kept,
        }
        (root/"summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2)+"\n",
                                         encoding="utf-8")
        root.rename(output)
    print(json.dumps(meta, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.30)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold 必须介于 0 和 1 之间")
    apply(args.labels, args.inputs, args.output, args.threshold)


if __name__ == "__main__":
    main()
