# 微博晚霞处理代码

从仓库根目录运行。激活你平时使用的 Conda 环境；如果新机器还没有这个环境，先创建一次。

```bash
conda create -n my_env python=3.10
conda activate my_env
python -m pip install -r filter/model/requirements.txt
```

字符滑窗只使用基础依赖。运行句向量时，另安装 PyTorch 和 Transformers，并下载公开的 BGE 中文权重到本机：

```bash
python -m pip install -r filter/model/requirements-embedding.txt
python filter/setup_assets.py embedding
```

运行预处理前，准备自己的原始微博 CSV，并下载公开城市地名表：

```bash
python filter/setup_assets.py geonames
python filter/preprocess/preprocess_weibo.py 原始CSV目录 filter/preprocess/results
```

`teacher_labels_v2.csv` 放在 `filter/teacher/`。没有「数据划分」列的版本可以直接用于下列 5 折实验：

```bash
python filter/model/cross_validate_routing.py filter/teacher/teacher_labels_v2.csv --folds 5
```

输出位于 `filter/model/routing_cv/`。地名表、编码器权重、本地 Python 依赖、模型二进制、标签和逐条微博预测均保存在本机的 Git 忽略路径。运行时使用上面的依赖和资产下载命令，训练及评估所需的微博数据由使用者自行准备。

公开资产来自 [BAAI BGE 中文小模型](https://huggingface.co/BAAI/bge-small-zh-v1.5) 和 [GeoNames](https://www.geonames.org/export/)。
