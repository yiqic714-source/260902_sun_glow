"""Train sunset-scene selection and sky-beauty ranking from exported annotations."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps
import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torchvision.models import resnet18

from image_data import DOWNLOADS, OUTPUT, open_csv

WEIGHTS = OUTPUT.parent / "assets/resnet18-f37072fd.pth"
SEED = 42
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def read_csv(path):
    with open_csv(path, "r") as f:
        return list(csv.DictReader(f, strict=True))


def write_csv(path, fields, rows):
    with open_csv(path, "w") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_annotations(directory):
    votes = read_csv(directory / "presence_votes.csv")
    rankings = read_csv(directory / "rankings.csv")
    groups = defaultdict(dict)
    counts = defaultdict(Counter)
    seen = set()
    for row in votes:
        name, decision = row["image_id"], row["decision"]
        key = (row["participant_id"], row["group"], name)
        if key in seen or decision not in {"has_sunset", "no_sunset", "uncertain"}:
            raise ValueError(f"无效、重复的人工判断：{key}")
        seen.add(key)
        counts[name][decision] += 1
    positive_votes = {(row["participant_id"], row["group"], row["image_id"])
                      for row in votes if row["decision"] == "has_sunset"}
    ranked_votes = set()
    for row in rankings:
        key = row["participant_id"], row["group"]
        rank, name = int(row["rank"]), row["image_id"]
        if rank in groups[key] or (*key, name) in ranked_votes:
            raise ValueError(f"组内名次或图片重复：{key}")
        groups[key][rank] = name
        ranked_votes.add((*key, name))
    if ranked_votes != positive_votes or any(set(ranks) != set(range(1, 13)) for ranks in groups.values()):
        raise ValueError("排序组不完整或与有落日投票不一致，请使用同次导出的两个 CSV")
    labels = {}
    for name, verdict in counts.items():
        yes, no = verdict["has_sunset"], verdict["no_sunset"]
        if yes != no:
            labels[name] = int(yes > no)
    ordered = [(key, tuple(ranks[i] for i in sorted(ranks))) for key, ranks in sorted(groups.items())]
    return labels, counts, ordered, len(votes), len({row["participant_id"] for row in votes})


def make_input(photo):
    pixels = ImageOps.contain(photo, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    padded = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), tuple(round(255 * v) for v in MEAN))
    padded.paste(pixels, ((IMAGE_SIZE - pixels.width) // 2, (IMAGE_SIZE - pixels.height) // 2))
    array = np.asarray(padded, dtype=np.float32) / 255
    array = (array - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1))


class Photos:
    def __init__(self, names, pool, downloads):
        self.names, self.pool, self.downloads = names, pool, downloads

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(self.downloads / self.pool[name]["image_path"]) as image:
            image.draft("RGB", (448, 448))
            photo = ImageOps.exif_transpose(image).convert("RGB")
            gray = np.asarray(photo.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            signature = np.packbits((gray[:, 1:] > gray[:, :-1]).ravel()).tobytes().hex()
            top = photo.crop((0, 0, photo.width, max(1, round(photo.height * 0.60))))
            return name, torch.stack((make_input(photo), make_input(top))), signature


def encode(names, pool, downloads, weights, workers, threads):
    torch.set_num_threads(threads)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    dataset = Photos(names, pool, downloads)
    features, signatures = [], []
    loader = ThreadPoolExecutor(max_workers=workers) if workers else nullcontext()
    with loader as pool, torch.inference_mode():
        for start in range(0, len(names), 32):
            batch = range(start, min(start + 32, len(names)))
            load = pool.map if pool else map
            batch_names, tensors, marks = zip(*load(dataset.__getitem__, batch))
            if batch_names != tuple(names[start:start + len(batch_names)]):
                raise ValueError("图片特征顺序发生变化")
            outputs = model(torch.stack(tensors).flatten(0, 1)).reshape(len(batch_names), 1024)
            features.append(outputs.numpy())
            signatures.extend(int(mark, 16) for mark in marks)
            if len(features) % 8 == 0 or len(signatures) == len(names):
                print(f"已提取图像特征 {len(signatures):,}/{len(names):,}", flush=True)
    return np.concatenate(features), signatures


def split_groups(names, pool, hashes):
    parents = list(range(len(names)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    posts = {}
    for i, name in enumerate(names):
        row = pool[name]
        post = row["输入文件"], row["CSV记录序号"]
        parents[find(i)] = find(posts.setdefault(post, i))
        for j in range(i):
            if (hashes[i] ^ hashes[j]).bit_count() <= 4:
                parents[find(i)] = find(j)
    return np.array([find(i) for i in range(len(names))])


def partition(labels, groups):
    indexes = np.arange(len(labels))
    outer = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    remaining, test = next(outer.split(indexes, labels, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 1)
    ti, vi = next(inner.split(remaining, labels[remaining], groups[remaining]))
    train, val = remaining[ti], remaining[vi]
    for split in (train, val, test):
        if len(np.unique(labels[split])) != 2:
            raise ValueError("划分得不到同时含两类的训练、验证和测试集")
    return train, val, test


def image_pairs(rankings, index, split, labels):
    subset = set(split)
    pairs = []
    for (participant, group), ranked in rankings:
        positions = [index[name] for name in ranked if name in index and
                     index[name] in subset and labels[index[name]] == 1]
        pairs.extend((participant, group, left, right) for left, right in combinations(positions, 2))
    return pairs


def fit_presence(x, y):
    scale = StandardScaler()
    z = scale.fit_transform(x)
    model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(z, y)
    return scale, model


def presence_probability(head, x):
    scale, model = head
    return model.predict_proba(scale.transform(x))[:, 1]


def fit_rank(features, pairs, split):
    if not pairs:
        raise ValueError("训练集缺少有效的美感比较")
    scale = StandardScaler().fit(features[split])
    z = scale.transform(features)
    left, right = zip(*[(l, r) for _, _, l, r in pairs])
    diff = z[list(left)] - z[list(right)]
    group_sizes = Counter((person, group) for person, group, *_ in pairs)
    weights = np.array([1 / group_sizes[person, group] for person, group, *_ in pairs])
    weights /= weights.mean()
    ranker = LogisticRegression(fit_intercept=False, max_iter=1000, C=0.1)
    ranker.fit(np.concatenate((diff, -diff)), np.repeat((1, 0), len(pairs)),
               sample_weight=np.tile(weights, 2))
    return scale, ranker


def ranking_value(head, x):
    scale, model = head
    return model.decision_function(scale.transform(x))


def rank_percentile(values, reference):
    left = np.searchsorted(reference, values, side="left")
    right = np.searchsorted(reference, values, side="right")
    return np.clip(10 * (left + right) / (2 * len(reference)), 5 / len(reference), 10)


def score_features(bundle, features):
    probability = presence_probability(bundle["presence"], features)
    keep = probability >= bundle["threshold"]
    beauty = rank_percentile(ranking_value(bundle["ranking"], features), bundle["score_reference"])
    return probability, keep, np.where(keep, beauty, np.nan)


def threshold_from_validation(y, probability, metric):
    options = np.linspace(0.05, 0.95, 91)
    return float(max(options, key=lambda cut: (metric(y, probability >= cut), -abs(cut - 0.5))))


def ranking_metrics(values, pairs):
    if not pairs:
        raise ValueError("测试集没有可用的美感比较")
    margins = np.array([values[l] - values[r] for _, _, l, r in pairs])
    return {"pairs": len(pairs), "groups": len({(p, g) for p, g, *_ in pairs}),
            "pairwise_accuracy": float(np.mean((margins > 0) + 0.5 * (margins == 0)))}


def train(annotations, pool_file, downloads, weights, output, workers, threads):
    if output.exists():
        raise FileExistsError(output)
    paths = {name: annotations / name for name in ("presence_votes.csv", "rankings.csv")}
    fingerprints = {name: digest(path) for name, path in paths.items()}
    labels, counts, rankings, n_votes, n_people = load_annotations(annotations)
    names = sorted(labels)
    pool = {row["image_id"]: row for row in read_csv(pool_file)}
    if not set(names).issubset(pool):
        raise ValueError("人工得分包含图片池以外的图片")
    if min(Counter(labels.values()).get(label, 0) for label in (0, 1)) < 12:
        raise ValueError("每类至少需要 12 张有明确多数判断的图片")
    print(f"人工导出 {n_people} 人、{len(rankings)} 组；{len(names)} 张图片有明确多数判断", flush=True)
    features, hashes = encode(names, pool, downloads, weights, workers, threads)
    y = np.array([labels[name] for name in names])
    index = {name: i for i, name in enumerate(names)}
    groups = split_groups(names, pool, hashes)
    train_ids, val_ids, test_ids = partition(y, groups)
    train_pairs, val_pairs, test_pairs = [image_pairs(rankings, index, sample, y)
                                         for sample in (train_ids, val_ids, test_ids)]
    presence = fit_presence(features[train_ids], y[train_ids])
    threshold = threshold_from_validation(y[val_ids], presence_probability(presence, features[val_ids]), f1_score)
    ranker = fit_rank(features, train_pairs, train_ids)
    comparison = ranking_value(ranker, features)
    heldout_bundle = {"presence": presence, "threshold": threshold, "ranking": ranker,
                      "score_reference": np.sort(comparison[train_ids[y[train_ids] == 1]])}
    probabilities, test_pred, test_scores = score_features(heldout_bundle, features[test_ids])
    metrics = {
        "participant_count": n_people, "ranking_group_count": len(rankings), "presence_votes": n_votes,
        "labeled_images": len(names), "unresolved_images": len(counts) - len(names),
        "positive_images": int(y.sum()), "negative_images": int((y == 0).sum()),
        "splits": {name: {"images": len(ids), "positive": int(y[ids].sum()), "negative": int((y[ids] == 0).sum())}
                   for name, ids in zip(("train", "validation", "test"), (train_ids, val_ids, test_ids), strict=True)},
        "presence_threshold": threshold,
        "validation_ranking": ranking_metrics(comparison, val_pairs),
        "test_presence": {"accuracy": accuracy_score(y[test_ids], test_pred),
                          "balanced_accuracy": balanced_accuracy_score(y[test_ids], test_pred),
                          "precision": precision_score(y[test_ids], test_pred, zero_division=0),
                          "recall": recall_score(y[test_ids], test_pred, zero_division=0),
                          "f1": f1_score(y[test_ids], test_pred, zero_division=0),
                          "roc_auc": roc_auc_score(y[test_ids], probabilities)},
        "test_ranking": ranking_metrics(comparison, test_pairs),
        "train_rank_pairs": len(train_pairs), "fingerprints": fingerprints,
        "backbone_sha256": digest(weights),
    }
    full = np.arange(len(y))
    all_pairs = image_pairs(rankings, index, full, y)
    final_rank = fit_rank(features, all_pairs, full)
    reference = np.sort(ranking_value(final_rank, features[y == 1]))
    bundle = {"schema": 1, "encoder": "resnet18_full_and_top60", "backbone_sha256": metrics["backbone_sha256"],
              "presence": fit_presence(features, y), "threshold": threshold, "ranking": final_rank,
              "score_reference": reference}
    metrics["refit_rank_pairs"] = len(all_pairs)
    if any(digest(paths[name]) != checksum for name, checksum in fingerprints.items()):
        raise ValueError("人工导出在训练中更新，请用固定版本重跑")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rank-model-", dir=output.parent) as directory:
        stage = Path(directory) / "model"
        stage.mkdir()
        joblib.dump(bundle, stage / "model.joblib", compress=3)
        (stage / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
        write_csv(stage / "test_images.csv", ("image_id", "人工判断", "有落日景象概率", "模型判断", "美感原始排序值", "晚霞得分"),
                  ((names[i], y[i], p, int(pred), comparison[i], score)
                   for i, p, pred, score in zip(test_ids, probabilities, test_pred, test_scores, strict=True)))
        write_csv(stage / "test_rank_pairs.csv", ("participant_id", "group", "人工认为更美的图片", "人工排在后面的图片", "模型分差"),
                  ((person, group, names[left], names[right], comparison[left] - comparison[right])
                   for person, group, left, right in test_pairs))
        stage.rename(output)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=OUTPUT / "annotations")
    parser.add_argument("--pool", type=Path, default=OUTPUT / "image_pool.csv")
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=OUTPUT.parent / "models/ranking_v1")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 0 or args.threads < 1:
        parser.error("--workers 须非负，--threads 须为正数")
    train(args.annotations, args.pool, args.downloads, args.weights, args.output,args.workers,args.threads)
