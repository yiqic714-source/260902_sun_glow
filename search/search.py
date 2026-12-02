# -*- coding: utf-8 -*-
"""微博关键词搜索：分页、按小时分段、严格发布时间筛选与CSV去重。"""
import csv
import sys
import calendar
import shutil
import hashlib
import os
import random
import re
import time
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urljoin, urlparse
import requests
from lxml import html
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
COOKIE = os.getenv('WEIBO_COOKIE', '').strip()
if not COOKIE:
    raise SystemExit('请在 run_search_monthly.sh 中设置并导出 WEIBO_COOKIE，或先设置同名环境变量')
KEYWORD = os.getenv('WEIBO_KEYWORD', '晚霞')
if len(sys.argv) != 3:
    raise SystemExit('用法: python search.py yyyy mm，例如 python search.py 2026 09')
try:
    YEAR = int(sys.argv[1])
    MONTH = int(sys.argv[2])
    datetime(YEAR, MONTH, 1)
except (ValueError, OverflowError):
    raise SystemExit('年份或月份无效，例如 python search.py 2026 09')
yyyy, mm = f'{YEAR:04d}', f'{MONTH:02d}'
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
OUTPUT_FILE = os.path.join(SCRIPT_DIR, 'weibo_results', yyyy, f'weibo_results_{yyyy}{mm}.csv')
SLICE_HOURS = int(os.getenv('WEIBO_SLICE_HOURS', '1'))
MAX_PAGES = int(os.getenv('WEIBO_MAX_PAGES', '500'))
MIN_DELAY = float(os.getenv('WEIBO_MIN_DELAY', '2'))
MAX_DELAY = float(os.getenv('WEIBO_MAX_DELAY', '9'))
MAX_IMAGES = 9  # 微博图文帖常见上限；若出现超限，明确报错而不丢失链接
LEGACY_FIELDS = ['用户昵称', '微博正文', '发布位置', '话题', '转发数', '评论数', '点赞数', '发布时间'] + [f'微博图片url{i}' for i in range(1, MAX_IMAGES + 1)]
FIELDS = LEGACY_FIELDS[:1] + ['用户ID'] + LEGACY_FIELDS[1:]
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    'Referer': 'https://s.weibo.com/',
    'Cookie': COOKIE,
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
}

def norm(x):
    return re.sub(r'\s+', ' ', x or '').strip()

def parse_time(s, window_start, retrieved_at):
    """仅解析真实时间文本。无年份格式仅在与窗口合理邻近时补全年份。"""
    s = norm(s).replace('·', ' ')
    if not s:
        return None
    patterns = [
        r'(?<!\d)(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})(?:日)?\s*(\d{1,2}):(\d{2})(?::\d{2})?',
        r'(?<!\d)(\d{1,2})月(\d{1,2})日\s*(\d{1,2}):(\d{2})',
        r'(?<!\d)(\d{1,2})[-/](\d{1,2})\s+(\d{1,2}):(\d{2})',
    ]
    for index, pattern in enumerate(patterns):
        m = re.search(pattern, s)
        if not m:
            continue
        try:
            nums = list(map(int, m.groups()))
            if index == 0:
                return datetime(*nums)
            month, day, hour, minute = nums
            candidates = []
            for year in (window_start.year - 1, window_start.year, window_start.year + 1):
                try:
                    candidates.append(datetime(year, month, day, hour, minute))
                except ValueError:
                    pass
            return min(candidates, key=lambda x: abs(x - window_start)) if candidates else None
        except ValueError:
            pass
    m = re.search(r'今天\s*(\d{1,2}):(\d{2})', s)
    if m:
        return retrieved_at.replace(hour=int(m[1]), minute=int(m[2]), second=0, microsecond=0)
    m = re.search(r'昨天\s*(\d{1,2}):(\d{2})', s)
    if m:
        d = retrieved_at - timedelta(days=1)
        return d.replace(hour=int(m[1]), minute=int(m[2]), second=0, microsecond=0)
    for name, delta in [('秒前', 'seconds'), ('分钟前', 'minutes'), ('小时前', 'hours'), ('天前', 'days')]:
        m = re.search(r'(\d+)\s*' + re.escape(name), s)
        if m:
            return retrieved_at - timedelta(**{delta: int(m[1])})
    if '刚刚' in s:
        return retrieved_at
    return None

def extract_publish_info(card, window_start, retrieved_at):
    """仅提取发布时间，不解析发布工具。"""
    blocks = card.xpath('./div[contains(@class,"card")]//div[contains(concat(" ",normalize-space(@class)," ")," from ")]')
    if not blocks:
        blocks = card.xpath('.//div[contains(concat(" ",normalize-space(@class)," ")," from ")]')
    if not blocks:
        return None, '<没有from节点>'
    block = blocks[0]
    anchors = block.xpath('./a')
    if not anchors:
        anchors = block.xpath('.//a')
    if not anchors:
        return None, norm(block.xpath('string(.)'))
    # 第一链接是发帖时间；额外校验标题、date属性
    first = anchors[0]
    raw = norm(first.xpath('string(.)'))
    candidates = [raw, first.get('title', ''), first.get('date', '')]
    publish_time = next((dt for s in candidates if (dt := parse_time(s, window_start, retrieved_at)) is not None), None)
    return publish_time, ' | '.join(x for x in candidates if x) or '<时间链接为空>'

def count_value(raw):
    s = norm(raw).replace(',', '')
    m = re.search(r'(\d+(?:\.\d+)?)\s*万', s)
    if m:
        return str(int(float(m[1]) * 10000))
    m = re.search(r'\d+', s)
    return m[0] if m else '0'

def get_location(card):
    for a in card.xpath('.//a'):
        t = a.xpath('./i[contains(@class,"wbicon")]/text()')
        if t and norm(t[0]) == '2':
            loc = norm(a.xpath('string(.)'))
            return loc[1:].strip() if loc.startswith('2') else loc
    return ''

def get_text(card):
    full = card.xpath('.//p[@node-type="feed_list_content_full"]')
    nodes = full or card.xpath('.//p[contains(concat(" ",normalize-space(@class)," ")," txt ")]')
    return norm(nodes[0].xpath('string(.)')).replace('\u200b', '').replace('\ue627', '') if nodes else ''

def get_images(card):
    sources = card.xpath('.//div[contains(@class,"media-piclist")]//img/@src')
    images = []
    for src in sources:
        if src.startswith('//'):
            src = 'https:' + src
        if not src.startswith('http'):
            continue
        for old in ('/small/', '/mw690/', '/orj360/', '/thumb150/'):
            src = src.replace(old, '/large/', 1)
        if src not in images:
            images.append(src)
    return images

def get_author(card):
    """仅从作者节点取 UID，避免使用正文或转发内容中其他用户的 ID。"""
    info = card.xpath('.//div[contains(concat(" ",normalize-space(@class)," ")," info ")]')
    authors = info[0].xpath('.//a[@nick-name]') if info else []
    if not authors and info:
        authors = info[0].xpath('.//a[contains(concat(" ",normalize-space(@class)," ")," name ")]')
    if not authors:
        return '', ''
    author = authors[0]
    nickname = norm(author.get('nick-name') or author.xpath('string(.)'))
    ids = set()
    for attribute in ('usercard', 'action-data'):
        values = parse_qs(author.get(attribute, ''))
        for key in ('id', 'uid'):
            ids.update(value for value in values.get(key, []) if re.fullmatch(r'[0-9]+', value))
    url = urlparse(urljoin('https://s.weibo.com/', author.get('href', '')))
    if url.hostname in ('weibo.com', 'www.weibo.com', 'weibo.cn', 'm.weibo.cn'):
        match = re.fullmatch(r'/(?:u/)?([0-9]+)/?', url.path)
        if match:
            ids.add(match[1])
    return nickname, next(iter(ids)) if len(ids) == 1 else ''

def row_hash(row):
    s = '|'.join((row['用户昵称'], row['微博正文'], row['发布时间']))
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

def extract_rows(page_html, window_start, window_end_exclusive, retrieved_at):
    root = html.fromstring(page_html)
    cards = root.xpath('//div[contains(concat(" ",normalize-space(@class)," ")," card-wrap ")][.//p[contains(@class,"txt")]]')
    rows = []
    failed_examples = []
    for card in cards:
        # 优先进行时间检验，不依赖服务器是否正确遵守 timescope
        dt, raw_time = extract_publish_info(card, window_start, retrieved_at)
        if dt is None:
            continue
        if not (window_start <= dt < window_end_exclusive):
            continue
        body = get_text(card)
        if not body or '@' in body:
            continue
        loc = get_location(card)
        if not loc:
            continue
        pics = get_images(card)
        if not pics:
            continue
        nickname, uid = get_author(card)
        if not nickname or not uid:
            failed_examples.append(f'作者={nickname or "<缺失>"}，时间={dt:%Y-%m-%d %H:%M}，无法唯一确定作者UID')
            continue
        reposts = ' '.join(card.xpath('.//a[contains(@action-type,"feed_list_forward")]//text()'))
        comments = ' '.join(card.xpath('.//a[contains(@action-type,"feed_list_comment")]//text()'))
        likes = ' '.join(card.xpath('.//a[contains(@action-type,"feed_list_like")]//text()'))
        rows.append({
            '用户昵称': nickname, '用户ID': uid, '微博正文': body, '发布位置': loc,
            '话题': ','.join(re.findall(r'#([^#]+)#', body)),
            '转发数': count_value(reposts), '评论数': count_value(comments),
            '点赞数': count_value(likes), '发布时间': dt.strftime('%Y-%m-%d %H:%M'),
            **{f'微博图片url{i}': pics[i - 1] if i <= len(pics) else ''
               for i in range(1, MAX_IMAGES + 1)},
        })
    return root, rows, failed_examples

def has_next_page(root, current_page):
    # 参考项目直接寻找 a.next，同时兼容其他分页结构
    for link in root.xpath('//a[contains(concat(" ",normalize-space(@class)," ")," next ")] | //div[contains(@class,"m-page")]//a[@href]'):
        href = link.get('href', '')
        if not href or href.lower().startswith('javascript:'):
            continue
        text = norm(link.xpath('string(.)'))
        if '下一页' in text or 'next' in link.get('class', '').split():
            return True
        pages = parse_qs(urlparse(urljoin('https://s.weibo.com', href)).query).get('page', [])
        if pages and pages[0].isdigit() and int(pages[0]) > current_page:
            return True
    return False

def update_latest_datetime(latest_datetime, row):
    """根据CSV已有记录中的真实发布时间确定续爬小时，忽略空值或非法日期。"""
    raw = (row.get('发布时间') or '').strip()
    try:
        dt = datetime.strptime(raw, '%Y-%m-%d %H:%M')
    except ValueError:
        return latest_datetime
    month_start = datetime(YEAR, MONTH, 1)
    month_end = (
        datetime(YEAR + 1, 1, 1)
        if MONTH == 12
        else datetime(YEAR, MONTH + 1, 1)
    )
    if not month_start <= dt < month_end:
        return latest_datetime
    return max(latest_datetime, dt) if latest_datetime is not None else dt

def iter_windows(resume_datetime=None):
    start = resume_datetime if resume_datetime is not None else datetime(YEAR, MONTH, 1)
    end = (
        datetime(YEAR + 1, 1, 1)
        if MONTH == 12
        else datetime(YEAR, MONTH + 1, 1)
    )
    if SLICE_HOURS <= 0 or start >= end:
        raise ValueError('续爬时间或SLICE_HOURS设置不正确')
    while start < end:
        next_start = min(start + timedelta(hours=SLICE_HOURS), end)
        yield start, next_start
        start = next_start

def search_time(dt):
    # 参考代码中的 -H；无需拼分钟秒，减少微博服务端忽略timescope的风险
    return f'{dt:%Y-%m-%d}-{dt.hour}'

def rewrite_output_csv(uid_updates=None):
    """升级表头或补齐旧 UID；读写完成后再原子替换原文件。"""
    uid_updates = uid_updates or {}
    temporary = OUTPUT_FILE + '.tmp'
    updated = 0
    with open(OUTPUT_FILE, encoding='utf-8-sig', newline='') as source:
        with open(temporary, 'w', encoding='utf-8-sig', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=FIELDS)
            writer.writeheader()
            for raw in csv.DictReader(source):
                row = {key: raw.get(key) or '' for key in FIELDS}
                uid = uid_updates.get(row_hash(row))
                if uid and not row['用户ID'].strip():
                    row['用户ID'] = uid
                    updated += 1
                writer.writerow(row)
    os.replace(temporary, OUTPUT_FILE)
    return updated

def prepare_output():
    seen, missing_uid = set(), set()
    latest_datetime, existing_count = None, 0
    if not os.path.isfile(OUTPUT_FILE) or not os.path.getsize(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'w', encoding='utf-8-sig', newline='') as handle:
            csv.DictWriter(handle, fieldnames=FIELDS).writeheader()
        return seen, missing_uid, latest_datetime, existing_count
    with open(OUTPUT_FILE, encoding='utf-8-sig', newline='') as handle:
        existing_fields = csv.DictReader(handle).fieldnames or []
    base_fields = [key for key in existing_fields if key not in ('用户ID', '发布工具')]
    if base_fields != LEGACY_FIELDS or len(set(existing_fields)) != len(existing_fields):
        raise ValueError('已存在CSV的字段与程序不一致，请检查字段或更换输出文件名')
    if existing_fields != FIELDS:
        backup = OUTPUT_FILE + '.before_uid.bak'
        number = 1
        while os.path.exists(backup):
            backup = OUTPUT_FILE + f'.before_uid.{number}.bak'
            number += 1
        shutil.copy2(OUTPUT_FILE, backup)
        rewrite_output_csv()
        print(f'已升级CSV，新增用户ID列并移除旧发布工具列；原文件备份：{backup}', flush=True)
    with open(OUTPUT_FILE, encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = row_hash(row)
            seen.add(key)
            if not row.get('用户ID', '').strip():
                missing_uid.add(key)
            existing_count += 1
            latest_datetime = update_latest_datetime(latest_datetime, row)
    return seen, missing_uid, latest_datetime, existing_count

def main():
    if MIN_DELAY < 0 or MAX_DELAY < MIN_DELAY:
        raise ValueError('请求间隔参数不正确')
    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_FILE)), exist_ok=True)
    seen, missing_uid, latest_datetime, existing_count = prepare_output()
    # CSV中最新的发布时间不一定是最后一行，因此遍历全部记录取最大时间。
    # 从最新记录所在小时重新搜索；该小时内已保存的记录会由 seen 自动去重。
    month_start = datetime(YEAR, MONTH, 1)
    month_end = (
        datetime(YEAR + 1, 1, 1)
        if MONTH == 12
        else datetime(YEAR, MONTH + 1, 1)
    )
    if latest_datetime is None or missing_uid:
        resume_datetime = month_start
    else:
        # 按小时向下取整，例如 14:35 -> 14:00。
        resume_datetime = latest_datetime.replace(minute=0, second=0, microsecond=0)
    if not (month_start <= resume_datetime < month_end):
        resume_datetime = month_start
    print(f'已有CSV记录：{existing_count} 条')
    if missing_uid:
        print(f'已有{len(missing_uid)}条记录缺少UID，从月初重新搜索并按原记录补齐；不会重复追加已有微博', flush=True)
    elif latest_datetime is None:
        print(f'没有可用的历史发布时间，从本月1日开始：{resume_datetime}', flush=True)
    else:
        print(
            f'CSV中最新发布时间：{latest_datetime:%Y-%m-%d %H:%M}；'
            f'从 {resume_datetime:%Y-%m-%d %H:00} 重新搜索该小时，已有记录自动去重',
            flush=True,
        )
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(total=3, backoff_factor=2, status_forcelist=[500, 502, 503, 504], allowed_methods=['GET'])
    session.mount('https://', HTTPAdapter(max_retries=retry))
    total = 0
    uid_updates = {}
    try:
        with open(OUTPUT_FILE, 'a', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            for start, stop in iter_windows(resume_datetime):
                print(f'搜索时间段：{start} 至 {stop}', flush=True)
                for page in range(1, MAX_PAGES + 1):
                    params = {
                        'q': KEYWORD, 'scope': 'ori', 'haspic': '1', 'page': page,
                        'timescope': f'custom:{search_time(start)}:{search_time(stop)}',
                    }
                    response = session.get('https://s.weibo.com/weibo', params=params, timeout=30)
                    response.raise_for_status()
                    response.encoding = response.apparent_encoding or 'utf-8'
                    if any(x in response.url.lower() for x in ('login.sina.com', 'passport.weibo', 'security.weibo')):
                        raise RuntimeError('重定向到登录或验证页面')
                    fetched_at = datetime.now()
                    root, rows, examples = extract_rows(response.text, start, stop, fetched_at)
                    body_text = norm(root.xpath('string(.)'))
                    if any(x in body_text for x in ('请输入验证码', '请完成验证', '访问频次过高', '访问过于频繁')):
                        raise RuntimeError('搜索页面要求验证，采集已停止')
                    if examples:
                        raise RuntimeError('搜索结果有无法确定作者UID的微博，已停止以免静默遗漏：' + '；'.join(examples[:3]))
                    added = 0
                    for row in rows:
                        key = row_hash(row)
                        if key in seen:
                            if key in uid_updates and uid_updates[key] != row['用户ID']:
                                del uid_updates[key]
                                missing_uid.add(key)
                                raise RuntimeError('旧记录匹配到多个不同UID，停止自动补齐：' + row['用户昵称'])
                            if key in missing_uid:
                                uid_updates[key] = row['用户ID']
                                missing_uid.discard(key)
                            continue
                        writer.writerow(row)
                        seen.add(key)
                        added += 1
                        total += 1
                    handle.flush()
                    print(f'第{page}页：通过筛选{len(rows)}', flush=True)
                    if not has_next_page(root, page):
                        break
                    if page == MAX_PAGES:
                        print('警告：达到MAX_PAGES，当前时间段可能未获取完整')
                    time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
                time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
    finally:
        session.close()
        if uid_updates:
            updated = rewrite_output_csv(uid_updates)
            print(f'已为{updated}条旧记录补齐UID', flush=True)
    if missing_uid:
        print(f'仍有{len(missing_uid)}条旧记录未在当前搜索结果中找到，UID保留为空；未按昵称猜测UID', flush=True)
    print(f'完成。新增 {total} 条，全部有可解析发布时间且位于指定查询区间：{OUTPUT_FILE}')

if __name__ == '__main__':
    main()
