# -*- coding: utf-8 -*-
"""从微博 CSV 的图片 URL 列下载图片，按 URL 中的原始文件名保存。"""
import csv
import os
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

CSV_FILE = Path('/home/chenyiqi/260902_sun_glow/project1009/weibo_results_2026-09-30.csv')
IMAGE_DIR = Path('./图片')
DOWNLOAD_DELAY = 0.3
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36',
    'Referer': 'https://weibo.com/',
}


def get_image_name(url):
    """例如 https://wx1.sinaimg.cn/large/abc.jpg -> abc.jpg。"""
    name = Path(unquote(urlparse(url).path)).name
    if not name or name in {'.', '..'} or not re.search(r'\.(jpg|jpeg|png|webp|gif|bmp)$', name, re.I):
        return None
    return name


def download_image(session, url, target):
    if target.exists() and target.stat().st_size > 0:
        return '跳过（已存在）'
    for attempt in range(1, MAX_RETRIES + 1):
        temp = target.with_name(target.name + '.part')
        try:
            with session.get(url, timeout=REQUEST_TIMEOUT, stream=True) as response:
                response.raise_for_status()
                content_type = response.headers.get('Content-Type', '').lower()
                if content_type and not (content_type.startswith('image/') or 'octet-stream' in content_type):
                    raise ValueError(f'响应不是图片：{content_type}')
                with temp.open('wb') as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if temp.stat().st_size == 0:
                raise ValueError('下载结果为空')
            temp.replace(target)
            return '成功'
        except (requests.RequestException, OSError, ValueError) as exc:
            temp.unlink(missing_ok=True)
            print(f'    第 {attempt}/{MAX_RETRIES} 次失败：{exc}')
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)
    return '失败'


def main():
    if not CSV_FILE.is_file():
        raise FileNotFoundError(f'CSV 文件不存在：{CSV_FILE}')
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    # 先扫描已下载文件，避免再次运行或不同URL指向同名图片时重复下载。
    existing_names = {p.name for p in IMAGE_DIR.iterdir() if p.is_file() and p.stat().st_size > 0}
    print(f'图片目录已有 {len(existing_names)} 个非空文件，将跳过同名图片。')
    with CSV_FILE.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        columns = sorted(
            [c for c in (reader.fieldnames or []) if re.fullmatch(r'微博图片url\d+', c)],
            key=lambda c: int(c.removeprefix('微博图片url'))
        )
        if not columns:
            raise ValueError('CSV 中没有微博图片url1、微博图片url2 等图片列')
        print('读取图片列：' + ', '.join(columns))
        total = success = skipped = failed = 0
        seen_urls = set()
        seen_names = set()
        with requests.Session() as session:
            session.headers.update(HEADERS)
            for row_number, row in enumerate(reader, start=1):
                for column in columns:
                    value = (row.get(column) or '').strip()
                    if not value or value.lower() in {'nan', 'none'}:
                        continue
                    # 兼容误存成 Markdown 链接的单元格：[url](url)
                    match = re.fullmatch(r'\[(https?://[^\]]+)\]\(https?://[^)]+\)', value)
                    url = match.group(1) if match else value
                    if not url.startswith(('https://', 'http://')):
                        print(f'第 {row_number} 行 {column}：无效URL，跳过')
                        continue
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)
                    name = get_image_name(url)
                    if not name:
                        print(f'第 {row_number} 行 {column}：无法提取图片文件名，跳过：{url}')
                        continue
                    # 按文件名判断，优先在发送HTTP请求前跳过已经存在的图片。
                    if name in seen_names:
                        continue
                    seen_names.add(name)
                    total += 1
                    if name in existing_names:
                        result = '跳过（已存在）'
                    else:
                        result = download_image(session, url, IMAGE_DIR / name)
                        if result == '成功':
                            existing_names.add(name)
                    success += result == '成功'
                    skipped += result.startswith('跳过')
                    failed += result == '失败'
                    print(f'第 {row_number} 行 {column}：{name} → {result}', flush=True)
                    if result == '成功':
                        time.sleep(DOWNLOAD_DELAY)
    print(f'完成：图片 {total} 张，下载 {success} 张，已存在 {skipped} 张，失败 {failed} 张')
    print(f'保存目录：{IMAGE_DIR.resolve()}')
    print('原CSV未修改。')


if __name__ == '__main__':
    main()
