"""Deduplicate Weibo CSVs and exclude foreign or undetermined locations."""
import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo
from zipfile import ZipFile

from observation_places import build_place_checker, strip_posting_address

DATA = Path(__file__).resolve().parent / "data"
DOMESTIC = {"CN", "HK", "MO", "TW"}
BEIJING = ZoneInfo("Asia/Shanghai")
SEPARATOR = re.compile(r"[·・•‧]|\s*[,，、/|｜]\s*")
HAN = re.compile(r"[\u3400-\u9fff]+")
DOMESTIC_REGIONS = """
北京 天津 上海 重庆 河北 山西 内蒙古 辽宁 吉林 黑龙江 江苏 浙江 安徽 福建 江西 山东 河南 湖北
湖南 广东 广西 海南 四川 贵州 云南 西藏 陕西 甘肃 青海 宁夏 新疆 香港 澳门 澳門 台湾 臺灣 台灣
北京市 天津市 上海市 重庆市 河北省 山西省 内蒙古自治区 辽宁省 吉林省 黑龙江省 江苏省 浙江省
安徽省 福建省 江西省 山东省 河南省 湖北省 湖南省 广东省 广西壮族自治区 海南省 四川省 贵州省
云南省 西藏自治区 陕西省 甘肃省 青海省 宁夏回族自治区 新疆维吾尔自治区
"""
# These Chinese spellings are sufficiently distinctive and cover common aliases
# missing from the city table. Short or locally ambiguous aliases stay pending.
FOREIGN_CITIES = {
    "JP": "东京 大阪 京都 横滨 名古屋 札幌 冲绳 神户 镰仓 富士山",
    "KR": "首尔 釜山 济州岛", "GB": "伦敦 爱丁堡 曼彻斯特 格拉斯哥",
    "US": "纽约 洛杉矶 旧金山 拉斯维加斯 西雅图 波士顿 芝加哥 圣地亚哥 关岛 塞班岛",
    "AU": "墨尔本 悉尼 布里斯班 堪培拉 阿德莱德 珀斯",
    "CA": "温哥华 多伦多 蒙特利尔 渥太华 卡尔加里",
    "TH": "曼谷 芭堤雅 普吉岛 苏梅岛", "MY": "吉隆坡 槟城 沙巴 亚庇 兰卡威",
    "ID": "巴厘岛 雅加达", "NZ": "奥克兰 皇后镇", "FR": "巴黎 马赛",
    "DE": "柏林 慕尼黑 法兰克福", "RU": "莫斯科 圣彼得堡 海参崴",
    "VN": "胡志明市 芽庄", "IT": "佛罗伦萨 威尼斯", "ES": "马德里 巴塞罗那",
    "PT": "里斯本", "AE": "阿布扎比", "TR": "伊斯坦布尔", "EG": "开罗",
    "PH": "马尼拉 长滩岛", "KH": "金边 暹粒 吴哥窟", "NL": "阿姆斯特丹",
    "CH": "苏黎世 日内瓦", "AT": "维也纳", "CZ": "布拉格",
}
QUALIFIED_FOREIGN = {
    "黑山": ("ME", {"布德瓦", "布德瓦老城", "科托尔", "科托尔湾", "佩拉斯特", "巴尔", "波德戈里察", "安缦圣斯特凡", "扎布利亚克"}),
    "巴林": ("BH", {"巴林堡", "麦纳麦"}),
}
LOCATION_OVERRIDES = {
    "帕劳palau": ("国外", "PW"), "美国.塞班岛": ("国外", "MP"),
    "phuket": ("国外", "TH"), "similan island": ("国外", "TH"),
    "jimbaran bay": ("国外", "ID"), "kuta beach": ("国外", "ID"),
    "lalomanu beach": ("国外", "WS"), "schiphol boulevard": ("国外", "NL"),
    "springhill suites by marriott, seattle south-renton": ("国外", "US"),
    "clarion suites downtown anchorage": ("国外", "US"),
    "holiday inn express & suites cedar city": ("国外", "US"),
    "jumeirah dhevanafushi": ("国外", "MV"),
    "共青城": ("国内", "CN"), "共青城·珍珠湖公园": ("国内", "CN"),
    "南区·赤柱": ("国内", "HK"), "阿拉尔·幸福花园": ("国内", "CN"),
    "芒·勐焕街区": ("国内", "CN"), "芒·潞西": ("国内", "CN"),
    "芒·芒市镇": ("国内", "CN"), "芒·风平镇": ("国内", "CN"),
}
COMPOUND_COUNTRIES = {
    "美国": "US", "新西兰": "NZ", "柬埔寨": "KH", "马来西亚": "MY", "菲律宾": "PH",
    "印尼": "ID", "加拿大": "CA", "日本": "JP", "法国": "FR", "土耳其": "TR", "捷克": "CZ",
}
AMBIGUOUS = {"皇后镇", "圣地亚哥", "柏林", "金边", "马赛", "牛津", "剑桥", "罗马", "汉堡", "长滩岛"}


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def load_places():
    with (DATA / "country_aliases.csv").open(encoding="utf-8", newline="") as stream:
        countries = {
            normalize(row["alias"]): row["country_code"] for row in csv.DictReader(stream)
        }
    city_codes = defaultdict(set)
    domestic = set(DOMESTIC_REGIONS.split())
    local_aliases = (DATA / "domestic_aliases.txt").read_text(encoding="utf-8")
    domestic.update(normalize(alias) for alias in local_aliases.split())
    for code, cities in FOREIGN_CITIES.items():
        for city in cities.split():
            city_codes[city].add(code)
    with ZipFile(DATA / "cities500.zip") as archive, archive.open("cities500.txt") as records:
        for raw in records:
            item = raw.decode("utf-8").rstrip("\n").split("\t")
            code = item[8]
            names = (item[1], item[2], *item[3].split(","))
            for alias in names:
                key = normalize(alias)
                if code in DOMESTIC and len(key) >= 2:
                    domestic.add(key)
                    if HAN.fullmatch(key) and len(key) >= 3 and key.endswith(("市", "县", "縣")):
                        domestic.add(key[:-1])
                elif HAN.fullmatch(key) and len(key) >= 3:
                    city_codes[key].add(code)
    return countries, domestic, city_codes


def make_classifier():
    countries, domestic, city_codes = load_places()

    @lru_cache(maxsize=None)
    def classify(location):
        normalized = normalize(location)
        if normalized in LOCATION_OVERRIDES:
            status, code = LOCATION_OVERRIDES[normalized]
            return status, code, "核对原始位置名称"
        parts = [part.strip() for part in SEPARATOR.split(normalized) if part.strip()]
        if not parts:
            return "待复核", "", "发布位置为空"
        head = parts[0]
        if len(parts) > 1 and head in QUALIFIED_FOREIGN:
            code, known_places = QUALIFIED_FOREIGN[head]
            if parts[1] in known_places:
                return "国外", code, "国家和下级地点联合匹配"
        country = countries.get(head)
        if country:
            if country not in DOMESTIC and head in domestic:
                return "待复核", country, "首段同时匹配国内地名和国外名称"
            if len(parts) > 1:
                next_country = countries.get(parts[1])
                if next_country and (country in DOMESTIC) != (next_country in DOMESTIC):
                    return "待复核", f"{country}/{next_country}", "相邻两段国家或地区标记冲突"
            return ("国内" if country in DOMESTIC else "国外"), country, "首段国家或地区名称"
        for prefix, code in COMPOUND_COUNTRIES.items():
            if head.startswith(prefix) and re.match(r"[a-zà-ž]", head[len(prefix):].lstrip()):
                return "国外", code, "国家前缀紧接拉丁字母地名"
        candidates = city_codes.get(head, set())
        if head in {"共青城", "阿拉尔"} and len(parts) > 1 and any(
            marker in parts[1] for marker in ("南昌", "江西", "共青", "塔里木", "新疆", "阿拉尔")
        ):
            return "国内", "CN", "国内上级地名与下级地点联合匹配"
        if head in AMBIGUOUS or (candidates and head in domestic):
            return "待复核", "/".join(sorted(candidates)), "同名地点或常见歧义"
        if head in domestic:
            return "国内", "", "国内地名表匹配"
        # Gazetteer-only foreign aliases are candidates. Automatic exclusion
        # for city-only locations requires a curated spelling.
        if len(candidates) == 1 and any(head in names.split() for names in FOREIGN_CITIES.values()):
            return "国外", next(iter(candidates)), "已核对的明确国外地名"
        return "待复核", "/".join(sorted(candidates)), (
            "国外地名候选，缺少国家前缀" if candidates else "未匹配到明确国家或国内地点"
        )

    return classify


def open_output(path, stack):
    stream = stack.enter_context(path.open("w", encoding="utf-8-sig", newline=""))
    return csv.writer(stream)


def preprocess(source, output):
    from contextlib import ExitStack

    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError("输出目录必须位于输入目录之外")
    files = sorted(source.rglob("*.csv"))
    if not files:
        raise ValueError(f"输入目录无 CSV：{source}")
    output.mkdir(parents=True, exist_ok=True)
    classify = make_classifier()
    check_place = build_place_checker()
    seen = {}
    totals = Counter()
    place_counts = Counter()
    with ExitStack() as stack:
        duplicates = open_output(output / "duplicates.csv", stack)
        foreign = open_output(output / "foreign_removed.csv", stack)
        undetermined = open_output(output / "location_undetermined_removed.csv", stack)
        mismatch = open_output(output / "observation_location_mismatch_removed.csv", stack)
        mismatch.writerow(["源文件", "原记录序号", "发布时间", "发布位置", "晚霞出现地", "正文地点依据", "判定规则", "微博正文"])
        footer_removed = open_output(output / "address_tail_removed.csv", stack)
        footer_removed.writerow(["源文件", "原记录序号", "发布时间", "发布位置", "删除理由"])
        counts = open_output(output / "monthly_counts.csv", stack)
        duplicates.writerow(["保留文件", "保留记录序号", "重复文件", "重复记录序号", "北京时间发布日期"])
        foreign.writerow(["源文件", "原记录序号", "发布时间", "发布位置", "国家或地区代码", "判定依据"])
        undetermined.writerow([
            "源文件", "原记录序号", "发布时间", "发布位置", "候选国家或地区代码", "删除理由", "判定依据"
        ])
        counts.writerow(["源文件", "输出文件", "输入行数", "重复删除", "国外删除", "地点无法确定删除", "观测地与发布地不同删除", "移除地址尾巴删除行数", "最终输出行数"])
        for path in files:
            relative = path.relative_to(source)
            target = relative.with_name(relative.stem + "_dedup_domestic.csv")
            export = output / target
            export.parent.mkdir(parents=True, exist_ok=True)
            count = Counter()
            with path.open(encoding="utf-8-sig", newline="") as src, export.open(
                "w", encoding="utf-8-sig", newline=""
            ) as dest:
                reader = csv.reader(src, strict=True)
                writer = csv.writer(dest)
                headers = next(reader)
                writer.writerow(headers)
                user, body, time, place = [
                    headers.index(name) for name in ("用户昵称", "微博正文", "发布时间", "发布位置")
                ]
                for number, row in enumerate(reader, 1):
                    count["input"] += 1
                    if len(row) != len(headers):
                        raise ValueError(f"{relative} 第 {number} 条记录字段数异常")
                    day = datetime.strptime(row[time], "%Y-%m-%d %H:%M").replace(tzinfo=BEIJING).date()
                    key = day, row[user], row[body]
                    original = seen.get(key)
                    if original is not None:
                        duplicates.writerow([*original, relative, number, day])
                        count["duplicate"] += 1
                        continue
                    seen[key] = relative, number
                    status, code, reason = classify(row[place])
                    place_counts[row[place], status, code, reason] += 1
                    if status == "国外":
                        foreign.writerow([relative, number, row[time], row[place], code, reason])
                        count["foreign"] += 1
                        continue
                    if status == "待复核":
                        undetermined.writerow([relative, number, row[time], row[place], code, "地点无法确定", reason])
                        count["undetermined"] += 1
                        continue
                    cleaned = strip_posting_address(row[body], row[place])
                    conflict = check_place(cleaned, row[place])
                    if conflict:
                        mismatch.writerow([relative, number, row[time], row[place], *conflict, cleaned])
                        count["mismatch"] += 1
                        continue
                    if cleaned == row[body]:
                        footer_removed.writerow([relative, number, row[time], row[place], "正文末尾无可确认并移除的地址"])
                        count["footer_removed"] += 1
                        continue
                    row[body] = cleaned
                    writer.writerow(row)
                    count["output"] += 1
            assert count["input"] == count["duplicate"] + count["foreign"] + count["undetermined"] + count["mismatch"] + count["footer_removed"] + count["output"]
            counts.writerow([relative, target, *[count[k] for k in ("input", "duplicate", "foreign", "undetermined", "mismatch", "footer_removed", "output")]])
            totals.update(count)
        counts.writerow(["合计", "", *[totals[k] for k in ("input", "duplicate", "foreign", "undetermined", "mismatch", "footer_removed", "output")]])
        locations = open_output(output / "location_review.csv", stack)
        locations.writerow(["发布位置", "去重后行数", "候选国家或地区代码", "判定依据"])
        for (place, status, code, reason), count in place_counts.most_common():
            if status == "待复核":
                locations.writerow([place, count, code, reason])
    print(dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    preprocess(args.source, args.output)
