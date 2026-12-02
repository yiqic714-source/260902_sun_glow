# -*- coding: utf-8 -*-
"""
Created on Thu Sep  3 15:53:26 2026

@author: admin
"""

# -*- coding: utf-8 -*-

from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import (
    resnet18,
    ResNet18_Weights,
)

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    mean_absolute_error,
)

from tqdm import tqdm


# ============================================================
# 设置
# ============================================================

LABEL_CSV = Path(
    "/home/chenyiqi/260902_sun_glow/weibo_fig_process/sunset_labels.csv"
)

MODEL_FILE = Path(
    "/home/chenyiqi/260902_sun_glow/weibo_fig_process/best_sunset_model.pt"
)

RANDOM_SEED = 42

BATCH_SIZE = 32

NUM_WORKERS = 4

N_EPOCHS = 30

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

EARLY_STOPPING_PATIENCE = 6

# 分类损失 + REG_LOSS_WEIGHT × 评分损失
REG_LOSS_WEIGHT = 0.5


# ============================================================
# 随机种子
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_SEED)


# ============================================================
# Dataset
# ============================================================

class SunsetDataset(Dataset):

    def __init__(
        self,
        dataframe,
        transform,
    ):

        self.df = dataframe.reset_index(
            drop=True
        )

        self.transform = transform

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = row["image_path"]

        image = Image.open(
            image_path
        ).convert("RGB")

        image = self.transform(image)

        has_sunset = torch.tensor(
            float(row["has_sunset"]),
            dtype=torch.float32,
        )

        # ----------------------------------------------------
        # 没有落日时 beauty_score 并不存在
        # 这里暂时填 0，但训练时会通过 mask 排除
        # ----------------------------------------------------

        if pd.isna(row["beauty_score"]):

            beauty_score = 0.0

        else:

            beauty_score = float(
                row["beauty_score"]
            )

        beauty_score = torch.tensor(
            beauty_score,
            dtype=torch.float32,
        )

        return (
            image,
            has_sunset,
            beauty_score,
        )


# ============================================================
# 数据增强
#
# 注意：
# 落日的颜色本身就是重要信息，
# 因此这里故意不做强烈 ColorJitter。
# ============================================================

train_transform = transforms.Compose(
    [
        transforms.RandomResizedCrop(
            224,
            scale=(0.85, 1.0),
        ),

        transforms.RandomHorizontalFlip(),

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


val_transform = transforms.Compose(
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
# 模型
# ============================================================

class SunsetMultiTaskModel(nn.Module):

    def __init__(self):

        super().__init__()

        weights = ResNet18_Weights.DEFAULT

        backbone = resnet18(
            weights=weights
        )

        feature_dim = backbone.fc.in_features

        backbone.fc = nn.Identity()

        self.backbone = backbone

        self.dropout = nn.Dropout(0.2)

        # 有没有落日
        self.classifier = nn.Linear(
            feature_dim,
            1,
        )

        # 好看程度
        self.regressor = nn.Linear(
            feature_dim,
            1,
        )

    def forward(self, x):

        features = self.backbone(x)

        features = self.dropout(
            features
        )

        sunset_logit = self.classifier(
            features
        ).squeeze(1)

        raw_score = self.regressor(
            features
        ).squeeze(1)

        # ----------------------------------------------------
        # 强制评分在 0 - 10 范围
        # ----------------------------------------------------

        beauty_score = (
            0.0
            + 10.0
            * torch.sigmoid(raw_score)
        )

        return (
            sunset_logit,
            beauty_score,
        )


# ============================================================
# 按微博 ID 分组划分
# ============================================================

def split_dataframe(df):

    # --------------------------------------------------------
    # 80% train+val / 20% test
    # --------------------------------------------------------

    splitter1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED,
    )

    trainval_idx, test_idx = next(
        splitter1.split(
            df,
            groups=df["weibo_id"],
        )
    )

    trainval_df = df.iloc[
        trainval_idx
    ].reset_index(drop=True)

    test_df = df.iloc[
        test_idx
    ].reset_index(drop=True)

    # --------------------------------------------------------
    # trainval 中再取约 20% 做 validation
    #
    # 最终约：
    # train 64%
    # val   16%
    # test  20%
    # --------------------------------------------------------

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED + 1,
    )

    train_idx, val_idx = next(
        splitter2.split(
            trainval_df,
            groups=trainval_df["weibo_id"],
        )
    )

    train_df = trainval_df.iloc[
        train_idx
    ].reset_index(drop=True)

    val_df = trainval_df.iloc[
        val_idx
    ].reset_index(drop=True)

    return (
        train_df,
        val_df,
        test_df,
    )


# ============================================================
# 找 F1 最优分类阈值
# ============================================================

def find_best_threshold(
    labels,
    probabilities,
):

    best_threshold = 0.5

    best_f1 = -1

    for threshold in np.arange(
        0.10,
        0.91,
        0.01,
    ):

        prediction = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            labels,
            prediction,
            zero_division=0,
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = threshold

    return (
        float(best_threshold),
        float(best_f1),
    )


# ============================================================
# 评估
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    classification_loss,
):

    model.eval()

    all_labels = []
    all_probabilities = []

    true_scores = []
    predicted_scores = []

    losses = []

    for (
        images,
        labels,
        beauty_scores,
    ) in loader:

        images = images.to(device)

        labels = labels.to(device)

        beauty_scores = beauty_scores.to(
            device
        )

        logits, score_pred = model(
            images
        )

        cls_loss = classification_loss(
            logits,
            labels,
        )

        positive_mask = labels > 0.5

        if positive_mask.any():

            reg_loss = nn.functional.mse_loss(
                score_pred[positive_mask],
                beauty_scores[positive_mask],
            )

            true_scores.extend(
                beauty_scores[
                    positive_mask
                ]
                .cpu()
                .numpy()
                .tolist()
            )

            predicted_scores.extend(
                score_pred[
                    positive_mask
                ]
                .cpu()
                .numpy()
                .tolist()
            )

        else:

            reg_loss = torch.tensor(
                0.0,
                device=device,
            )

        loss = (
            cls_loss
            + REG_LOSS_WEIGHT
            * reg_loss
        )

        losses.append(
            loss.item()
        )

        probabilities = torch.sigmoid(
            logits
        )

        all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities
            .cpu()
            .numpy()
            .tolist()
        )

    labels = np.asarray(
        all_labels
    )

    probabilities = np.asarray(
        all_probabilities
    )

    if len(np.unique(labels)) == 2:

        auc = roc_auc_score(
            labels,
            probabilities,
        )

    else:

        auc = np.nan

    if len(true_scores) > 0:

        mae = mean_absolute_error(
            true_scores,
            predicted_scores,
        )

    else:

        mae = np.nan

    return {
        "loss": np.mean(losses),
        "auc": auc,
        "beauty_mae": mae,
        "labels": labels,
        "probabilities": probabilities,
    }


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
    # 读取人工标签
    # --------------------------------------------------------

    df = pd.read_csv(
        LABEL_CSV,
        dtype={
            "weibo_id": str
        },
    )

    # 只使用已经确定标注的图片
    df = df[
        df["has_sunset"].notna()
        & (df["skip"] == 0)
    ].copy()

    df["has_sunset"] = (
        df["has_sunset"].astype(int)
    )

    print(
        f"有效人工标签：{len(df)}"
    )

    print(
        f"有落日：{(df['has_sunset'] == 1).sum()}"
    )

    print(
        f"无落日：{(df['has_sunset'] == 0).sum()}"
    )

    if len(df) < 100:

        raise RuntimeError(
            "有效标注不足 100 张，"
            "建议继续人工标注后再训练。"
        )

    # --------------------------------------------------------
    # 划分
    # --------------------------------------------------------

    (
        train_df,
        val_df,
        test_df,
    ) = split_dataframe(df)

    print()
    print(
        f"Train: {len(train_df)}"
    )

    print(
        f"Validation: {len(val_df)}"
    )

    print(
        f"Test: {len(test_df)}"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = SunsetDataset(
        train_df,
        train_transform,
    )

    val_dataset = SunsetDataset(
        val_df,
        val_transform,
    )

    test_dataset = SunsetDataset(
        test_df,
        val_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # --------------------------------------------------------
    # 模型
    # --------------------------------------------------------

    model = SunsetMultiTaskModel().to(
        device
    )

    # --------------------------------------------------------
    # 类别不平衡
    # --------------------------------------------------------

    n_positive = (
        train_df["has_sunset"] == 1
    ).sum()

    n_negative = (
        train_df["has_sunset"] == 0
    ).sum()

    pos_weight = (
        n_negative
        / max(n_positive, 1)
    )

    classification_loss = (
        nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                pos_weight,
                dtype=torch.float32,
                device=device,
            )
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # 训练
    # --------------------------------------------------------

    best_val_loss = np.inf

    patience = 0

    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for epoch in range(
        1,
        N_EPOCHS + 1,
    ):

        model.train()

        train_losses = []

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{N_EPOCHS}",
        )

        for (
            images,
            labels,
            beauty_scores,
        ) in progress:

            images = images.to(device)

            labels = labels.to(device)

            beauty_scores = beauty_scores.to(
                device
            )

            optimizer.zero_grad()

            logits, score_pred = model(
                images
            )

            # 分类
            cls_loss = classification_loss(
                logits,
                labels,
            )

            # --------------------------------------------
            # 评分：
            # 只有真正存在落日的训练样本参与
            # --------------------------------------------

            positive_mask = labels > 0.5

            if positive_mask.any():

                reg_loss = (
                    nn.functional.mse_loss(
                        score_pred[
                            positive_mask
                        ],
                        beauty_scores[
                            positive_mask
                        ],
                    )
                )

            else:

                reg_loss = torch.tensor(
                    0.0,
                    device=device,
                )

            loss = (
                cls_loss
                + REG_LOSS_WEIGHT
                * reg_loss
            )

            loss.backward()

            optimizer.step()

            train_losses.append(
                loss.item()
            )

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        # ----------------------------------------------------
        # validation
        # ----------------------------------------------------

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            classification_loss,
        )

        print(
            f"\nEpoch {epoch}"
        )

        print(
            f"Train loss: "
            f"{np.mean(train_losses):.4f}"
        )

        print(
            f"Val loss: "
            f"{val_metrics['loss']:.4f}"
        )

        print(
            f"Val AUC: "
            f"{val_metrics['auc']:.4f}"
        )

        print(
            f"Val beauty MAE: "
            f"{val_metrics['beauty_mae']:.4f}"
        )

        # ----------------------------------------------------
        # 保存最好模型
        # ----------------------------------------------------

        if (
            val_metrics["loss"]
            < best_val_loss
        ):

            best_val_loss = (
                val_metrics["loss"]
            )

            patience = 0

            torch.save(
                {
                    "model_state_dict":
                    model.state_dict(),

                    "epoch":
                    epoch,

                    "val_loss":
                    best_val_loss,
                },
                MODEL_FILE,
            )

            print(
                "保存当前最好模型。"
            )

        else:

            patience += 1

            if (
                patience
                >= EARLY_STOPPING_PATIENCE
            ):

                print(
                    "Early stopping."
                )

                break

    # ========================================================
    # 加载最好模型
    # ========================================================

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    # ========================================================
    # 用 validation 选择分类阈值
    # ========================================================

    val_metrics = evaluate(
        model,
        val_loader,
        device,
        classification_loss,
    )

    threshold, val_f1 = (
        find_best_threshold(
            val_metrics["labels"],
            val_metrics[
                "probabilities"
            ],
        )
    )

    print()
    print(
        f"最佳分类阈值："
        f"{threshold:.2f}"
    )

    print(
        f"Validation F1："
        f"{val_f1:.4f}"
    )

    # ========================================================
    # 最终 Test
    # ========================================================

    test_metrics = evaluate(
        model,
        test_loader,
        device,
        classification_loss,
    )

    prediction = (
        test_metrics["probabilities"]
        >= threshold
    ).astype(int)

    test_accuracy = accuracy_score(
        test_metrics["labels"],
        prediction,
    )

    test_f1 = f1_score(
        test_metrics["labels"],
        prediction,
        zero_division=0,
    )

    print()
    print("=" * 60)

    print("FINAL TEST")

    print("=" * 60)

    print(
        f"AUC: "
        f"{test_metrics['auc']:.4f}"
    )

    print(
        f"Accuracy: "
        f"{test_accuracy:.4f}"
    )

    print(
        f"F1: "
        f"{test_f1:.4f}"
    )

    print(
        f"Beauty MAE: "
        f"{test_metrics['beauty_mae']:.4f}"
    )

    # --------------------------------------------------------
    # 把最终分类阈值写入 checkpoint
    # --------------------------------------------------------

    checkpoint[
        "classification_threshold"
    ] = threshold

    torch.save(
        checkpoint,
        MODEL_FILE,
    )

    print()
    print(
        f"模型保存至：{MODEL_FILE}"
    )


if __name__ == "__main__":

    main()