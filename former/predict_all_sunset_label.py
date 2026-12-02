# -*- coding: utf-8 -*-
"""
Created on Thu Sep  3 15:55:38 2026

@author: admin
"""

# -*- coding: utf-8 -*-

from pathlib import Path
import re

import numpy as np
import pandas as pd

from PIL import Image

import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.models import (
    resnet18,
    ResNet18_Weights,
)


# ============================================================
# 设置
# ============================================================

IMAGE_DIR = Path(
    "/home/chenyiqi/260902_sun_glow/weibo-search/结果文件/落日/图片"
)

INPUT_CSV = Path(
    "/home/chenyiqi/260902_sun_glow/weibo-search/结果文件/落日/落日_待评分.csv"
)

OUTPUT_CSV = Path(
    "/home/chenyiqi/260902_sun_glow/weibo-search/结果文件/落日/落日_模型评分.csv"
)

MODEL_FILE = Path(
    "/home/chenyiqi/260902_sun_glow/weibo_fig_process/best_sunset_model.pt"
)

BATCH_SIZE = 64


# ============================================================
# 模型
# ============================================================

class SunsetMultiTaskModel(nn.Module):

    def __init__(self):

        super().__init__()

        backbone = resnet18(
            weights=None
        )

        feature_dim = (
            backbone.fc.in_features
        )

        backbone.fc = nn.Identity()

        self.backbone = backbone

        self.dropout = nn.Dropout(0.2)

        self.classifier = nn.Linear(
            feature_dim,
            1,
        )

        self.regressor = nn.Linear(
            feature_dim,
            1,
        )

    def forward(self, x):

        features = self.backbone(x)

        features = self.dropout(
            features
        )

        logits = self.classifier(
            features
        ).squeeze(1)

        raw_score = self.regressor(
            features
        ).squeeze(1)

        score = (
            0
            + 10.0
            * torch.sigmoid(
                raw_score
            )
        )

        return logits, score


# ============================================================
# transform
# ============================================================

transform = transforms.Compose(
    [
        transforms.Resize(256),

        transforms.CenterCrop(224),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ]
)


# ============================================================
# 解析文件名
# ============================================================

def parse_filename(path):

    match = re.match(
        r"^(.*)_(\d{2})$",
        path.stem,
    )

    if match is None:

        return None, None

    weibo_id = match.group(1)

    image_index = int(
        match.group(2)
    )

    return (
        weibo_id,
        image_index,
    )


# ============================================================
# 主程序
# ============================================================

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: {device}"
    )

    # --------------------------------------------------------
    # 模型
    # --------------------------------------------------------

    model = SunsetMultiTaskModel().to(
        device
    )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    threshold = checkpoint.get(
        "classification_threshold",
        0.5,
    )

    print(
        f"分类阈值：{threshold:.2f}"
    )

    # --------------------------------------------------------
    # 找所有图片
    # --------------------------------------------------------

    image_files = sorted(
        [
            p
            for p in IMAGE_DIR.iterdir()
            if p.suffix.lower()
            in {
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
                ".bmp",
            }
        ]
    )

    results = []

    # --------------------------------------------------------
    # 批量预测
    # --------------------------------------------------------

    for start in range(
        0,
        len(image_files),
        BATCH_SIZE,
    ):

        batch_files = image_files[
            start:
            start + BATCH_SIZE
        ]

        tensors = []

        valid_files = []

        for path in batch_files:

            try:

                image = Image.open(
                    path
                ).convert("RGB")

                tensors.append(
                    transform(image)
                )

                valid_files.append(
                    path
                )

            except Exception as exc:

                print(
                    f"读取失败："
                    f"{path} "
                    f"{exc}"
                )

        if not tensors:

            continue

        images = torch.stack(
            tensors
        ).to(device)

        with torch.no_grad():

            logits, scores = model(
                images
            )

            probabilities = (
                torch.sigmoid(logits)
                .cpu()
                .numpy()
            )

            scores = (
                scores
                .cpu()
                .numpy()
            )

        for (
            path,
            probability,
            score,
        ) in zip(
            valid_files,
            probabilities,
            scores,
        ):

            weibo_id, image_index = (
                parse_filename(path)
            )

            if weibo_id is None:

                continue

            has_sunset = int(
                probability >= threshold
            )

            if has_sunset == 0:

                final_score = 0.0

            else:

                final_score = float(
                    score
                )

            results.append(
                {
                    "weibo_id":
                    str(weibo_id),

                    "image_index":
                    image_index,

                    "image_path":
                    str(path),

                    "sunset_probability":
                    float(probability),

                    "pred_has_sunset":
                    has_sunset,

                    "pred_beauty_score":
                    final_score,
                }
            )

    result_df = pd.DataFrame(
        results
    )

    # --------------------------------------------------------
    # 单独保存图片级结果
    # --------------------------------------------------------

    image_result_file = (
        OUTPUT_CSV.parent
        / "所有图片_模型评分.csv"
    )

    result_df.to_csv(
        image_result_file,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # 写回微博 CSV
    # ========================================================

    df = pd.read_csv(
        INPUT_CSV,
        dtype={
            "id": str,
        },
    )

    # --------------------------------------------------------
    # 创建 18 组输出
    # --------------------------------------------------------

    for i in range(
        1,
        19,
    ):

        sunset_column = (
            f"sunset_{i:02d}"
        )

        score_column = (
            f"score_{i:02d}"
        )

        probability_column = (
            f"sunset_prob_{i:02d}"
        )

        if sunset_column not in df:

            df[sunset_column] = np.nan

        if score_column not in df:

            df[score_column] = np.nan

        if probability_column not in df:

            df[
                probability_column
            ] = np.nan

    # --------------------------------------------------------
    # id -> CSV row
    # --------------------------------------------------------

    id_to_index = {
        str(value): index
        for index, value
        in df["id"].items()
    }

    # --------------------------------------------------------
    # 填结果
    # --------------------------------------------------------

    for _, row in result_df.iterrows():

        weibo_id = str(
            row["weibo_id"]
        )

        image_index = int(
            row["image_index"]
        )

        if weibo_id not in id_to_index:

            continue

        if (
            image_index < 1
            or image_index > 18
        ):

            continue

        dataframe_index = (
            id_to_index[
                weibo_id
            ]
        )

        df.loc[
            dataframe_index,
            f"sunset_{image_index:02d}",
        ] = row[
            "pred_has_sunset"
        ]

        df.loc[
            dataframe_index,
            f"score_{image_index:02d}",
        ] = round(
            row[
                "pred_beauty_score"
            ],
            2,
        )

        df.loc[
            dataframe_index,
            f"sunset_prob_{image_index:02d}",
        ] = round(
            row[
                "sunset_probability"
            ],
            4,
        )

    # --------------------------------------------------------
    # 保存
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("=" * 60)

    print(
        f"图片数量：{len(result_df)}"
    )

    print(
        f"判断有落日："
        f"{result_df['pred_has_sunset'].sum()}"
    )

    print()
    print(
        f"图片级结果："
        f"{image_result_file}"
    )

    print(
        f"微博级结果："
        f"{OUTPUT_CSV}"
    )


if __name__ == "__main__":

    main()