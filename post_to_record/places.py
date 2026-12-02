"""Resolve published place names using the domestic GeoNames gazetteers."""
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from pypinyin import lazy_pinyin
from observation_places import PROVINCES, region_key

SPLIT = re.compile(r"[·・•‧]")
SUFFIX = re.compile(r"(?:特别行政区|壮族自治区|回族自治区|维吾尔自治区|自治州|地区|省|市|县|縣|区|區)$")
CITIES = {city: province for province, values in PROVINCES.items() for city in values.split()}
COUNTY_PARENT = {
    "连州":"清远","龙口":"烟台","海阳":"烟台","招远":"烟台","莱州":"烟台","蓬莱":"烟台",
    "永城":"商丘","海林":"牡丹江","安宁":"昆明","汾阳":"吕梁","孝义":"吕梁",
    "兴城":"葫芦岛","阿尔山":"兴安","五大连池":"黑河","北安":"黑河",
    "巩义":"郑州","禹州":"许昌","孟州":"焦作","邛崃":"成都","彭州":"成都",
    "富阳":"杭州","建德":"杭州","临安":"杭州","诸城":"潍坊","青州":"潍坊",
    "武安":"邯郸","清镇":"贵阳","济阳":"济南","长乐":"福州","福安":"宁德",
    "南安":"泉州","巢湖":"合肥","额尔古纳":"呼伦贝尔","丹阳":"镇江","吴川":"湛江",
    "澄江":"玉溪","兴义":"黔西南","弥勒":"红河","荥阳":"郑州","高邮":"扬州","阳春":"阳江",
    "平湖":"嘉兴","庄河":"大连","北流":"玉林","江山":"衢州","宣威":"曲靖","东台":"盐城",
    "瓦房店":"大连","都匀":"黔南","华阴":"渭南","丰城":"宜春",
    "雷州":"湛江","化州":"茂名","南雄":"韶关","乐平":"景德镇","共青城":"九江",
}
CITY_IDS = {
    "敦化":"2037534","兴化":"1784820",
    "台北":"1668341","臺北":"1668341","新北":"12908892",
    "台中":"1668399","臺中":"1668399","台南":"1668355","臺南":"1668355","高雄":"1673820",
}
LOCALITY_IDS = {
    ("杭州","西湖风景名胜区"):"1789431",
    ("日喀则地区","仲巴县"):"1279461",
}
# The former town had a broader extent than the modern subdistrict.
# Use central Xinghua as the representative point for the historical label.
HISTORIC_LOCALITY_IDS = {("兴化","昭阳镇"):"1784820"}
REGION_COUNTRY = {"香港": "HK", "澳门": "MO", "台湾": "TW"}


@dataclass(frozen=True)
class Point:
    id: str
    name: str
    lat: float
    lon: float
    kind: str
    feature: str
    country: str
    admin: tuple
    population: int


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def pinyin(s):
    return "".join(lazy_pinyin(s))


def plain_pinyin(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.casefold()) if "a" <= c <= "z")


def nearby(a, b, km):
    dlat = (a.lat-b.lat)*111
    dlon = (a.lon-b.lon)*111*math.cos(math.radians((a.lat+b.lat)/2))
    return dlat*dlat + dlon*dlon <= km*km


class PlaceIndex:
    def __init__(self, directory, locations):
        self.exact = defaultdict(list)
        self.roman = defaultdict(list)
        self.provinces = {}
        self.by_id = {}
        preferred_ids = set(CITY_IDS.values()) | set(LOCALITY_IDS.values()) | set(HISTORIC_LOCALITY_IDS.values())
        normalized = {part for value in locations for part in self.parts(value)}
        wanted = normalized | {SUFFIX.sub("", part) for part in normalized} | set(PROVINCES) | set(CITIES)
        romans = {pinyin(part) for part in wanted if re.fullmatch(r"[一-鿿]+", part)}
        for archive_path in sorted(directory.glob("*.zip")):
            with ZipFile(archive_path) as archive, archive.open(archive_path.stem+".txt") as stream:
                for raw in stream:
                    g = raw.decode("utf-8").rstrip("\n").split("\t")
                    if g[8] not in {"CN","HK","MO","TW"} or g[6] not in {"A","P","S","H","T","L","V"}:
                        continue
                    if g[7] in {"PPLX","PPLH","PPLQ","PPLW","PPLCH","PPLS"}:
                        continue
                    names = {normalize(n) for n in [g[1],g[2],*g[3].split(",")] if n}
                    admin = g[6]=="A" or g[6]=="P"
                    exact = names & wanted
                    if admin:
                        exact |= {SUFFIX.sub("", n) for n in names if len(n)>2} & wanted
                    if admin:
                        roman_names = {plain_pinyin(n) for n in names if n.isascii()}
                        if g[6]=="A":
                            roman_names |= {re.sub(r"(?:shi|sheng|xian|diqu)$","",n) for n in roman_names}
                        roman = roman_names & romans
                    else:
                        roman = set()
                    if not exact and not roman and g[0] not in preferred_ids:
                        continue
                    point = Point(g[0],g[1],float(g[4]),float(g[5]),g[6],g[7],g[8],tuple(g[10:14]),int(g[14] or 0))
                    if point.id in preferred_ids:
                        self.by_id[point.id] = point
                    for name in exact:
                        self.exact[name].append(point)
                    for name in roman:
                        self.roman[name].append(point)
                    if point.feature=="ADM1":
                        for province in exact & PROVINCES.keys():
                            if point.country == REGION_COUNTRY.get(province,"CN"):
                                self.provinces[province] = point.admin[0]

    @staticmethod
    def parts(location):
        parts = [normalize(s) for s in SPLIT.split(location) if s.strip()]
        if parts and parts[0] in {"中国","中华人民共和国","中国大陆","中国内地"}:
            return parts[1:]
        return parts

    def candidates(self, name, roman=False):
        values = self.exact.get(name, []) + self.exact.get(SUFFIX.sub("",name), [])
        if roman:
            values += self.roman.get(pinyin(SUFFIX.sub("",name)), [])
        return list({p.id:p for p in values}.values())

    @lru_cache(maxsize=None)
    def choose_head(self, name):
        preferred = self.by_id.get(CITY_IDS.get(SUFFIX.sub("",name)))
        if preferred:
            return preferred
        region = region_key(name, CITIES)
        if not region and (parent := COUNTY_PARENT.get(SUFFIX.sub("",name))):
            region = (CITIES[parent], parent)
        canonical = region[1] if region else None
        province = region[0] if region else None
        preferred_country = REGION_COUNTRY.get(province,"CN") if region else None
        known_admin = self.provinces.get(province) if preferred_country=="CN" else None
        is_province = bool(region and canonical is None)
        for token in dict.fromkeys([name,canonical,province]):
            if not token: continue
            matches = [p for p in self.candidates(token,roman=True)
                       if p.kind in {"P","A"} and (not preferred_country or p.country==preferred_country)
                       and (not known_admin or p.admin[0]==known_admin)]
            if not matches: continue
            if is_province:
                matches = [p for p in matches if p.feature=="ADM1" or (p.country=="TW" and p.feature=="PCLI")]
                if not matches: continue
            if not region:
                matches = [p for p in matches if p in self.exact.get(token,[]) or p in self.exact.get(SUFFIX.sub("",token),[])]
                if not matches: continue
            matches.sort(key=lambda p:(p.feature in {"PPLC","PPLA","PPLA2","PPLA3"},p.population,p.feature.startswith("ADM")),reverse=True)
            top=matches[0]
            if region and known_admin and top.feature in {"PPLC","PPLA","PPLA2","PPLA3","ADM1","ADM2"}:
                return top
            if region and top.population>=100000 and (len(matches)==1 or top.population>4*matches[1].population):
                return top
            # Several entries may describe the same city or a nearby administrative center.
            if all(nearby(top,p,35) for p in matches):
                return top
        return None

    @lru_cache(maxsize=None)
    def resolve(self, location):
        parts=self.parts(location)
        if not parts:
            return None, ""
        if preferred := self.by_id.get(LOCALITY_IDS.get(tuple(parts))):
            return preferred,"地名精确匹配"
        if approximate := self.by_id.get(HISTORIC_LOCALITY_IDS.get(tuple(parts))):
            return approximate,"城市或地区近似"
        head=self.choose_head(parts[0])
        for name in reversed(parts[1:] or parts):
            candidates=self.exact.get(name, [])
            if not candidates:
                continue
            candidates=list({p.id:p for p in candidates}.values())
            if head and len(parts)>1:
                candidates=[p for p in candidates if p.country==head.country and
                            ((head.admin[1] and p.admin[:2]==head.admin[:2]) or nearby(head,p,55))]
            elif head:
                return head, "城市或地区近似"
            if candidates and all(nearby(candidates[0],p,3) for p in candidates):
                point=max(candidates,key=lambda p:p.population)
                return point, "地名精确匹配"
        return (head,"城市或地区近似") if head else (None,"")
