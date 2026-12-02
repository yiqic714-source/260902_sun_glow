# -*- coding: utf-8 -*-
"""
Created on Thu Sep  3 15:07:55 2026

@author: admin
"""

# -*- coding: utf-8 -*-

from pathlib import Path
import re

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 设置
# ============================================================

IMAGE_DIR = Path(
    "e:/cloud/260902_sun_glow/weibo_fig_process/fig/"
)

LABEL_CSV = Path(
    "e:/cloud/260902_sun_glow/weibo_fig_process/sunset_labels.csv"
)

# 第一次准备人工标注多少张
# 如果图片数量不足，就全部使用
N_TO_LABEL = 600

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}


# ============================================================
# 从图片文件名获得微博 ID 和图片序号
# ============================================================

def parse_filename(path):
    """
    例如：

    5338458685968529_01.jpg

    得到：

    weibo_id = 5338458685968529
    image_index = 1
    """

    stem = path.stem

    match = re.match(r"^(.*)_(\d{2})$", stem)

    if match is None:
        return stem, -1

    weibo_id = match.group(1)
    image_index = int(match.group(2))

    return weibo_id, image_index


# ============================================================
# 创建标注 CSV
# ============================================================

def initialize_label_csv():

    image_files = sorted(
        [
            p
            for p in IMAGE_DIR.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )

    if len(image_files) == 0:
        raise RuntimeError(
            f"没有在 {IMAGE_DIR} 中找到图片"
        )

    rows = []

    for path in image_files:

        weibo_id, image_index = parse_filename(path)

        rows.append(
            {
                "image_path": str(path),
                "file_name": path.name,
                "weibo_id": weibo_id,
                "image_index": image_index,
            }
        )

    df = pd.DataFrame(rows)

    # --------------------------------------------------------
    # 随机抽取一部分进行人工标注
    # --------------------------------------------------------

    if N_TO_LABEL > 0 and len(df) > N_TO_LABEL:

        df = df.sample(
            n=N_TO_LABEL,
            random_state=RANDOM_SEED,
        ).reset_index(drop=True)

    else:

        df = df.sample(
            frac=1,
            random_state=RANDOM_SEED,
        ).reset_index(drop=True)

    # --------------------------------------------------------
    # 标签
    # --------------------------------------------------------

    df["has_sunset"] = np.nan

    # 没有落日时 beauty_score 保持空值
    df["beauty_score"] = np.nan

    # 无法判断的图
    df["skip"] = 0

    LABEL_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        LABEL_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    return df


# ============================================================
# 读取标注数据
# ============================================================

def load_labels():

    if not LABEL_CSV.exists():

        return initialize_label_csv()

    return pd.read_csv(
        LABEL_CSV,
        dtype={
            "weibo_id": str,
        },
    )


# ============================================================
# 保存一次评分
# ============================================================

def save_label(
    df,
    row_index,
    has_sunset,
    beauty_score,
    skip=0,
):

    df.loc[
        row_index,
        "has_sunset",
    ] = has_sunset

    df.loc[
        row_index,
        "beauty_score",
    ] = beauty_score

    df.loc[
        row_index,
        "skip",
    ] = skip

    df.to_csv(
        LABEL_CSV,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# Streamlit
# ============================================================

st.set_page_config(
    page_title="落日图片人工评分",
    layout="wide",
)

st.title("落日图片人工评分")


df = load_labels()


# ============================================================
# 统计
# ============================================================

valid_labeled = (
    df["has_sunset"].notna()
    & (df["skip"] == 0)
)

n_labeled = int(valid_labeled.sum())

n_total = len(df)

n_positive = int(
    (
        (df["has_sunset"] == 1)
        & (df["skip"] == 0)
    ).sum()
)

n_negative = int(
    (
        (df["has_sunset"] == 0)
        & (df["skip"] == 0)
    ).sum()
)

n_skip = int(
    (df["skip"] == 1).sum()
)


st.write(
    f"""
    已标注：**{n_labeled}/{n_total}**

    有落日：**{n_positive}**

    无落日：**{n_negative}**

    无法判断：**{n_skip}**
    """
)

st.progress(
    min(
        n_labeled / max(n_total, 1),
        1.0,
    )
)


# ============================================================
# 找下一张未标注图片
# ============================================================

unlabeled_mask = (
    df["has_sunset"].isna()
    & (df["skip"] == 0)
)

unlabeled_indices = df.index[
    unlabeled_mask
].tolist()


if len(unlabeled_indices) == 0:

    st.success("所有选择的图片已经标注完成。")

    st.stop()


row_index = unlabeled_indices[0]

row = df.loc[row_index]

image_path = Path(row["image_path"])


# ============================================================
# 显示图片
# ============================================================

st.subheader(
    f"{n_labeled + 1} / {n_total}"
)

st.write(
    f"微博 ID：{row['weibo_id']}"
)

st.write(
    f"图片：{row['file_name']}"
)

if image_path.exists():

    st.image(
        str(image_path),
        use_container_width=True,
    )

else:

    st.error(
        f"图片不存在：{image_path}"
    )


# ============================================================
# 按钮
# ============================================================

st.markdown(
    """
    ### 评分标准

    **无落日**：图中没有明显落日/夕阳现象。

    如果有落日：请打分
    """
)


cols = st.columns(13)


# ------------------------------------------------------------
# 无落日
# ------------------------------------------------------------

if cols[0].button(
    "无落日",
    use_container_width=True,
):

    save_label(
        df,
        row_index,
        has_sunset=0,
        beauty_score=np.nan,
    )

    st.rerun()


# ------------------------------------------------------------
# 0 - 10 分
# ------------------------------------------------------------

for score in range(0, 11):

    if cols[score].button(
        f"{score} 分",
        use_container_width=True,
    ):

        save_label(
            df,
            row_index,
            has_sunset=1,
            beauty_score=score,
        )

        st.rerun()


# ------------------------------------------------------------
# 无法判断
# ------------------------------------------------------------

if cols[6].button(
    "无法判断",
    use_container_width=True,
):

    save_label(
        df,
        row_index,
        has_sunset=np.nan,
        beauty_score=np.nan,
        skip=1,
    )

    st.rerun()