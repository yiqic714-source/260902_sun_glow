# 步骤 4 微博图片下载

以 `sunset_records/step3_results/inference/records/` 下的最终月度 CSV 为输入。脚本读取 `微博图片url1` 至 `微博图片url9` 等图片列，同一 CDN 图片文件只保存一次。新图片保存在 `图片/年/月/` 下，年月取首次引用它的 CSV 月份，文件名沿用 CDN 原始文件名。已有的平铺图片可直接复用。原有的 `落日_待评分.csv` 保留在本目录。

## 执行与续跑

```bash
cd /home/chenyiqi/260902_sun_glow/project1009/weibo_image_download
conda activate my_env
python -B download_weibo_imagess.py --workers 8
```

用同一条命令续跑。脚本会识别已有完整文件，并重试之前失败的下载。加 `--retry-missing` 可重新请求之前返回 HTTP 404 或 410 的图片。用 `--manifest-only` 可只生成微博与图片的对应清单。

## 输出

- `image_manifest.csv` 每行对应一个图片引用，包含来源月度 CSV、从 1 开始的数据行号、图片列名、原 URL 和相对于本目录的本地路径。同一图片被多条微博引用时保留每条对应关系。
- `download_summary.json` 保存进度和汇总。下载期间定期更新。
- `download_state.sqlite3` 保存每张图片的状态，供恢复和续跑使用。最终图片通过读取校验后由临时文件更名。
- `failed_downloads.csv` 保存未成功的图片及原因，在一次下载运行结束后生成。
