"""Deterministic rules for linking text dates to a sunset observation."""
import calendar
import re
import sys
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT / "post_to_record"), str(PROJECT / "sunset_records/model")]
BUNDLED = PROJECT / "post_to_record/.deps"
if BUNDLED.is_dir():
    sys.path.append(str(BUNDLED))

import sxtwl
from astral import Observer
from astral.sun import sunset
from dates import parse_date
from lunardate import LunarDate

BEIJING = ZoneInfo("Asia/Shanghai")
HOUR = timedelta(hours=1)
TODAY = r"今天|今日|今晚|今夜|今儿|今夕|(?<![a-z])(?:today|tonight)(?![a-z])"
PAST = r"前天晚上|前天|前日|前晚|昨天晚上|昨天|昨日|昨晚|昨夜|(?<![a-z])yesterday(?![a-z])"
YEAR = r"(?:19|20)\d{2}"
NUMBER = r"[\d零〇一二三四五六七八九十廿两]+"
TERMS = "冬至 小寒 大寒 立春 雨水 惊蛰 春分 清明 谷雨 立夏 小满 芒种 夏至 小暑 大暑 立秋 处暑 白露 秋分 寒露 霜降 立冬 小雪 大雪".split()
HOLIDAYS = (
    r"农历跨年夜|农历跨年|跨年夜|跨年|元旦|大年初一|大年三十|除夕|春节|小年|元宵节?|端午节?|"
    r"中秋节?|七夕|重阳节?|腊八节?|中元节?|国庆节?|五一|劳动节|六一|儿童节|双十一|"
    r"万圣节前夜|万圣节|平安夜|圣诞夜|圣诞节?|情人节|愚人节|母亲节|父亲节|法国国庆节|"
    r"美国独立日|(?:美国|加拿大)?感恩节|(?:西方|东正教)?复活节|开斋节|古尔邦节|排灯节|清明节"
)
YEAR_PREFIX = rf"(?:(?:{YEAR}年|今年|去年|去岁|前年)(?:的)?)?"
OFFSETS = rf"(?:假期(?:前|后)?第{NUMBER}[天日]|(?:前|后)?第{NUMBER}[天日]|前一晚|后一晚|前一天|后一天|前夜|当天|假期)?"
NEW_YEAR = r"(?:(?:农历|阴历|新历|公历|阳历)(?:的)?)?(?:新年|新的一年)(?:的)?第[一1]天"
PATTERN = re.compile(
    rf"(?P<lunar>{YEAR_PREFIX}(?:(?:农历|阴历)(?:闰)?(?:正|腊|冬|{NUMBER})月|(?:闰)?(?:正|腊|冬)月|(?:闰)?{NUMBER}月(?=初))(?:初)?{NUMBER}[日号]?)"
    rf"|(?P<anniversary>(?:去年的?|去岁的?|前年的?|一年前的?)(?:今天|今日|今晚))"
    rf"|(?P<new_year>{YEAR_PREFIX}{NEW_YEAR})"
    rf"|(?P<dated_year>{YEAR}(?:年)?(?:的)?(?:第[一1]天|(?:第[一1]|最后一)[个场次抹](?=晚霞|日落|夕阳)))"
    rf"|(?P<date>(?<![\d.])(?:{YEAR}年)?{NUMBER}月(?:最后一天|{NUMBER}[日号])"
    rf"|(?<![\d.]){YEAR}(?:[-./]\d{{1,2}}[-./]\d{{1,2}}|\d{{4}})(?![\d.]))"
    rf"|(?P<short>(?<![\d.:/-])(?:0?[1-9]|1[0-2])[./-](?:0?[1-9]|[12]\d|3[01])(?![\d.:/-]))"
    rf"|(?P<now>此时此刻|此刻)|(?P<today>{TODAY})|(?P<past>{PAST})"
    rf"|(?P<calendar>{YEAR_PREFIX}(?:{HOLIDAYS}|{'|'.join(TERMS)}){OFFSETS})"
    r"|(?P<weekday>(?:上周|本周|上星期|本星期|周|星期)[一二三四五六日天])",
    re.I,
)
SIGHT = re.compile(r"晚霞(?!湖|路|街|古寺|站|行动|项目|乡|镇|社区|村|公园|老年|行千里)|霞光|日落|落日|火烧云|夕阳|云霞")
BREAK = re.compile(r"[,。！？!?;；\n]+|(?<!\d)\.(?!\d)")
GREET = re.compile(r"(?:提前)?(?:祝(?:大家|各位|你[们]?)?|预祝|恭祝|迎接|准备迎接|期待)\s*$")
GREET_AFTER = re.compile(r"^[\s#]*(?:节日)?(?:快乐|安康|愉快)")
POSITIVE = re.compile(r"出现|看见|看到|拍摄|拍到|拍下|拍了|遇见|遇到|赏到|等到|观测到|有(?:一[场片抹])?")
NEGATIVE = re.compile(r"(?:没有|未能|并未|没能|没|未|不曾|并非|不是|并不)(?:看到|看见|拍到|拍下|出现|有|能见|在)|看不到|错过|遮住|挡住|不在|无晚霞")
CONTRAST = re.compile(r"却|但是|但|反而|而是|而今天|而昨|不过|并非|不是")
MEASURES = re.compile(r"^\s*(?:公里|千米|米|厘米|毫米|英里|千克|公斤|斤|克|吨|升|卡路里|千卡|大卡|小时|分钟|万|亿|度|%|(?:km|kg|mm|cm|kcal|g|m)(?![a-z]))", re.I)
NON_DATE_BEFORE = re.compile(r"(?:图|图片|编号|型号|镜头|设备|[Pp]|[a-zA-Z])\s*$")
NON_DATE_AFTER = re.compile(r"^\s*(?:版本|号图|倍|分|秒|元|块钱|人民币|起步|镜头|焦距|光圈)")
OTHER_ACTIVITY = re.compile(r"^(?:的)?\s*(?:要|会去|想去|打算|计划|将去|去看展|去上班|去开会|吃饭|开会|上班|上课|考试|过生日|发工资|放假|约好|想看)")
FORECAST = re.compile(r"(?:明天|明晚|未来|预报|预计|也许|可能|希望(?:能|看到|拍到|有)|想看|想拍|期待|等着看)")
RETELL = re.compile(r"旧照|旧图|库存|补发|补档|回顾|翻相册|以前拍|那天|那晚|去年拍|当时拍")
RANGE = re.compile(r"这[几些三四五六七两二\d]+天|最近几天|前几天|最近|近日|多日|假期期间|整个假期|连(?:着|续).{0,5}天")
CAPTURE_BEFORE = re.compile(r"(?:拍摄日期\s*[:：]?|拍摄于|摄于|拍于|摄自)\s*$")
UNRESOLVED_CONFLICT = "多个日期关键词无法选出唯一日期"
UNRESOLVED_RANGE = "多日范围或回顾语境无法确定单日"
HISTORICAL_SIGHT = re.compile(r"旧照|旧图|库存|回顾|翻相册|以前拍|那天|那晚|去年拍|当时拍")
RANGE_CONNECTOR = re.compile(r"\s*(?:至|到|~|～|－|—|–|-)\s*")
RELATIVE_BRIDGE = re.compile(r"^(?:的)?(?:天气|天空|天色|云量|云层|傍晚|晚上|晚间|黄昏)|^贴纸打卡#")
SHORT_GAP = re.compile(r"[\s#·、,:。.!！？…()\[\]-]*")
SEASONAL_NOISE = re.compile(r"^(?:小雪|大雪|雨水|白露|霜降)(?:天气|纷飞|飘|转|后转|打湿|很大|落下|覆盖)")


@dataclass(frozen=True)
class Cue:
    text: str
    kind: str
    start: int
    end: int


@dataclass(frozen=True)
class Decision:
    day: date | None
    status: str
    evidence: str = ""
    setting: datetime | None = None


def find_candidates(text):
    for match in PATTERN.finditer(text):
        kind, word = match.lastgroup, match.group()
        after = text[match.end():match.end() + 10]
        before = text[max(0, match.start() - 14):match.start()]
        if kind in {"date", "short"} and word[0].isdigit():
            if MEASURES.match(after) or NON_DATE_AFTER.match(after):
                continue
            if NON_DATE_BEFORE.search(before) and (kind == "short" or word.isdigit()):
                continue
        if GREET.search(before) or (kind in {"calendar", "new_year"} and GREET_AFTER.match(after)):
            continue
        if kind == "calendar" and SEASONAL_NOISE.match(word + after):
            continue
        yield Cue(word, kind, match.start(), match.end())


@lru_cache(maxsize=32)
def solar_terms(year):
    first = date(year, 1, 1)
    days = {}
    for offset in range(365 + calendar.isleap(year)):
        day = first + timedelta(days=offset)
        info = sxtwl.fromSolar(day.year, day.month, day.day)
        if info.hasJieQi():
            days[TERMS[info.getJieQi()]] = day
    return days


@lru_cache(maxsize=160000)
def local_sunset(latitude, longitude, day):
    return sunset(Observer(latitude=latitude, longitude=longitude), date=day, tzinfo=BEIJING)


def sunset_window(published, latitude, longitude, *, near_sunset=False):
    """Return the sunset date when the post falls within the cue’s time window."""
    cutoff = datetime.combine(published.date(), time(2), tzinfo=BEIJING)
    day = published.date() - timedelta(days=1) if published < cutoff else published.date()
    setting = local_sunset(latitude, longitude, day)
    start = setting - HOUR
    if near_sunset:
        return (day if start <= published <= setting + HOUR else None), setting
    end = datetime.combine(day + timedelta(days=1), time(2), tzinfo=BEIJING)
    return (day if start <= published < end else None), setting


def year_for(prefix, base):
    if prefix[:4].isdigit() and len(prefix) >= 4:
        return int(prefix[:4])
    if prefix in {"去年", "去岁"}:
        return base.year - 1
    if prefix == "前年":
        return base.year - 2
    return base.year


YEAR_MARK = re.compile(rf"^({YEAR}年|今年|去年|去岁|前年)的?")
TERM_PREFIX = re.compile(r"^(" + "|".join(TERMS) + r")(?:节)?(前一晚|前一天|前夜|后一晚|后一天|当天)?$")
TERM_OFFSETS = {"前一晚": -1, "前一天": -1, "前夜": -1, "后一晚": 1, "后一天": 1, "当天": 0, None: 0}


def convert(cue, published, text, latitude, longitude):
    base = published.date()
    token = cue.text
    if cue.kind in {"today", "now"}:
        try:
            day, setting = sunset_window(published, latitude, longitude, near_sunset=cue.kind == "now")
        except ValueError:
            return Decision(None, "无法计算当地日落", token)
        reason = "此刻线索超出日落窗口" if cue.kind == "now" else "当日线索超出日落窗口"
        return Decision(day, "日落窗口" if day else reason, token, setting)
    if cue.kind == "past":
        delta = 2 if token.startswith("前") else 1
        return Decision(base - timedelta(days=delta), "正文日期", token)
    year_mark = YEAR_MARK.match(token)
    prefix = year_mark[1] if year_mark else ""
    year = year_for(prefix, base)
    name = token[year_mark.end():] if year_mark else token
    day = None
    try:
        if cue.kind == "anniversary":
            day = base.replace(year=base.year - (2 if token.startswith("前年") else 1))
        elif cue.kind == "dated_year":
            year = int(token[:4])
            day = date(year, 12, 31) if "最后" in token else date(year, 1, 1)
        elif cue.kind == "new_year":
            if name.startswith(("农历", "阴历")) and prefix:
                day = LunarDate(year, 1, 1).toSolarDate()
            elif name.startswith(("新历", "公历", "阳历")) and prefix:
                day = date(year, 1, 1)
            else:
                years = [year] if prefix else [base.year - 1, base.year, base.year + 1]
                options = []
                for candidate_year in years:
                    if not name.startswith(("农历", "阴历")):
                        options.append(date(candidate_year, 1, 1))
                    if not name.startswith(("新历", "公历", "阳历")):
                        options.append(LunarDate(candidate_year, 1, 1).toSolarDate())
                recent = {value for value in options if 0 <= (base - value).days <= 7}
                if len(recent) == 1:
                    day, = recent
        elif cue.kind == "calendar" and (term := TERM_PREFIX.fullmatch(name)):
            day = solar_terms(year)[term[1]] + timedelta(days=TERM_OFFSETS[term[2]])
            if not prefix and day > base:
                day = solar_terms(year - 1)[term[1]] + timedelta(days=TERM_OFFSETS[term[2]])
            if not prefix and (base - day).days > 14:
                day = None
        else:
            selected = token if not year_mark else prefix + name
            if selected.startswith(("上星期", "本星期")):
                selected = selected[0] + "周" + selected[-1]
            if cue.kind == "lunar":
                day = lunar_day(name, year, bool(prefix), base)
            else:
                day = parse_date(selected, base, text)[0]
    except (ValueError, KeyError, OverflowError, TypeError):
        day = None
    if day and day <= base:
        return Decision(day, "正文日期", token)
    return Decision(None, "日期或历法无法唯一换算", token)


def lunar_day(name, year, explicit_year, base):
    from dates import number

    parsed = re.fullmatch(rf"(?:农历|阴历)?(闰)?(正|腊|冬|{NUMBER})月(初?{NUMBER})[日号]?", name)
    if not parsed:
        return None
    month = {"正": 1, "腊": 12, "冬": 11}.get(parsed[2]) or number(parsed[2])
    day = number(parsed[3])
    lunar_year = LunarDate.fromSolarDate(base.year, base.month, base.day).year
    options = {LunarDate(year if explicit_year else lunar_year, month, day, bool(parsed[1])).toSolarDate()}
    if not explicit_year and min(options) > base:
        options = {LunarDate(lunar_year - 1, month, day, bool(parsed[1])).toSolarDate()}
    return min(options)


def clause_limits(text, cue, boundaries):
    left = max((stop.end() for stop in boundaries if stop.end() <= cue.start), default=0)
    right = min((stop.start() for stop in boundaries if stop.start() >= cue.end), default=len(text))
    return left, right


def association(text, cue, sights, boundaries, cues):
    """Return a linked clause and whether it reports an occurrence or absence."""
    left, right = clause_limits(text, cue, boundaries)
    after = text[cue.end:right]
    before = text[left:cue.start]
    phrase = text[left:right]
    local = [m for m in sights if m.start() >= left and m.end() <= right]
    if OTHER_ACTIVITY.match(after) or (FORECAST.search(after[:18]) and not RETELL.search(before)):
        return None
    if cue.kind in {"today", "now"} and (HISTORICAL_SIGHT.search(phrase) or (
        re.search(r"补发|补档", after)
        and any(other.kind == "past" and cue.end <= other.start < right for other in cues)
    )):
        return None
    if cue.kind in {"today", "now"} and re.search(r"补发|补档", before):
        if any(other.kind == "past" and left <= other.start < cue.start for other in cues):
            if any(tag.start() < cue.start < tag.end() and not SIGHT.search(tag.group())
                   for tag in PHOTO_TOPIC.finditer(text)):
                return None
    negative = bool(NEGATIVE.search(phrase))
    # A matched photo dateline, including a date after "晚霞。".
    if cue.kind in {"date", "short", "lunar"}:
        if CAPTURE_BEFORE.search(before) and sights:
            return negative
        starts_caption = all(c in " #【[(" for c in text[:cue.start]) and (
            bool(local) or bool(re.match(r"^[\s#)\]】]*(?:\d{1,2}:\d{2})?\s*$", after))
        )
        ends_caption = re.fullmatch(r"[\s。.!！)）\]】]*(?:#.*)?", text[cue.end:], re.S)
        if starts_caption or ends_caption:
            for sight in sights:
                gap = text[cue.end:sight.start()] if sight.start() >= cue.end else text[sight.end():cue.start]
                if SHORT_GAP.fullmatch(gap) or (starts_caption and len(gap) <= 20 and local):
                    return negative
    if local:
        for sight in local:
            if sight.start() >= cue.start and sight.start() - cue.end <= 26:
                return negative
            gap = text[sight.end():cue.start] if sight.end() <= cue.start else ""
            if sight.end() <= cue.start and len(gap) <= 16 and (
                SHORT_GAP.fullmatch(gap) or POSITIVE.search(gap) or NEGATIVE.search(gap)
                or re.fullmatch(r"(?:也|正好|恰好)?(?:是|在|摄于|拍于|拍摄于)\s*", gap)
            ):
                return negative
    if cue.kind in {"today", "now", "past"} and RELATIVE_BRIDGE.match(text[cue.end:cue.end + 16]):
        following = next((s for s in sights if 0 <= s.start() - cue.end <= 45), None)
        if following and not any(cue.end <= other.start < following.start() for other in cues if other != cue):
            between = text[cue.end:following.end()]
            if not RETELL.search(between) and (POSITIVE.search(between) or NEGATIVE.search(between) or
                                             RELATIVE_BRIDGE.match(between)):
                return bool(NEGATIVE.search(between))
    if cue.text in {"此时此刻", "此刻"} and re.match(
        r"^[,\s]*(?:你|我们|大家)?(?:所)?(?:看见|看到).{0,16}天空", text[cue.end:cue.end + 26]
    ) and any(0 <= cue.start - sight.end() <= 18 for sight in sights):
        return negative
    if CONTRAST.search(text) and (POSITIVE.search(phrase) or NEGATIVE.search(phrase)):
        nearest = min((min(abs(cue.end - s.start()), abs(cue.start - s.end())) for s in sights), default=1000)
        if nearest <= 30 and (CONTRAST.search(phrase) or local):
            return negative
    return None


SKY_TOPIC = re.compile(
    r"^\s*(?:的|份|的份)?\s*(?:好天气|天气|天色|天空|天际|夜空|云(?:彩|朵|层|量)?(?:真|好|太|很|有|是|像|都|在|$)|"
    r"天(?:气|空|色|真|好|太|很|有|是|蓝|晴|阴|亮|黑))"
)
EVENING_TOPIC = re.compile(r"^\s*(?:的|的那个)?\s*(?:傍晚|黄昏|晚上|日暮|日落(?:时|前后)|日落时分|夕照时分)")
PLACE_IN_MOTION = re.compile(r"回[家校酒店单位县城市][^,。！？;；]{0,6}(?:时|路上|途中)|(?:路过|途经|走到|走出|下班回|在回)")
SAME_OUTING = re.compile(
    r"^\s*(?:(?:却|但(?:是)?|可|结果|刚好|碰巧|正好|没想到|然后)\s*)?"
    r"(?:走出|走到|走着|路过|路上|进门|出门|抬头|往外看|回家|回校|回去|回程|回来的路上|下班|下楼|放学|散步|开车|拐弯|"
    r"(?:又|还|就)?(?:看到|看见|拍到|拍下|遇到|遇见|等到|错过|没看到|没看见))"
)
OBSERVATION_WORD = re.compile(r"看到|看见|拍到|拍下|拍摄|遇到|遇见|等来|等到|追到|赏到|目睹|观测到|出现|呈现|没见到|错过")
PHOTO_AFTER = re.compile(r"^\s*(?:的|也|又|才|还|刚(?:刚)?|碰巧)?\s*(?:在[^,。！？;；]{1,10})?(?:随手)?拍(?:了|到|下|摄)")
GLOW_DESCRIPTION = re.compile(r"^\s*(?:(?:的)?晚霞|霞光|日落|落日|火烧云|夕阳|云霞)[^,。;；！？#!\n]{0,5}(?:美|漂亮|好看|迷人|凄美|绚丽|好|绝|灿烂|惊艳|壮观)")
PLAIN_GLOW = re.compile(r"^\s*(?:的|份)?\s*霞(?=太?美|真美|好美|好看|漂亮|很美|多美|漫天|染|映|真好看)")
HARD_BREAK = re.compile(r"[。！？!?;；\n]+|(?<!\d)\.(?!\d)")
OTHER_TIME = re.compile(r"今晨|今早|清晨|凌晨|早晨|一大早|上学期|上个月|上次|多年前|早些年|小时候|去年|前年|明天|明晚|(?:以后|过后|之后)的?(?:第|一场|某天|某晚)")
OLD_OR_REPOST = re.compile(r"旧照|旧图|库存|补档|翻相册|当时拍|以前拍|之前拍|去[年岁]拍|转发|转载|网上找|网图|别人拍|朋友发给|(?:在|从)(?:微博|朋友圈|网上|群里|小红书)(?:上面?|里)?[^,。]{0,6}(?:看到|刷到|看见)")
OTHER_SUBJECT = re.compile(r"花开|花朵|月球|月亮|朝霞|日出|美食|生日|烟花|宠物|猫咪|自拍")
ACTIVITY_TOPIC = re.compile(r"吃了什么|吃什么|穿什么|穿了什么|午餐|早餐|午饭|健身|入职|上班|开会|上课|生日|作业")
FIGURATIVE_DATE = re.compile(
    r"(?:你|她|他)就是[^,。！？!?;；\n]{0,12}(?:晚霞|夕阳|云霞)|晚霞在[^,。！？!?;；\n]{0,8}(?:双翅|翅膀)上|"
    r"送走晚霞.{0,5}暴露年龄|一起看愚蠢的晚霞吧"
)
PHOTO_TOPIC = re.compile(r"#[^#\n]{1,80}#")
EVENT_TAG = re.compile(r"求婚|婚礼|布置|生日|纪念日|活动预告|假期(?:期间|后|过后)")


def narrative_association(text, cue, sights, cues):
    """Bridge only recognizable observation narratives missed by clause rules."""
    topics = tuple(PHOTO_TOPIC.finditer(text))
    containing_tag = next((tag for tag in topics if tag.start() <= cue.start < tag.end()), None)
    if containing_tag and (ACTIVITY_TOPIC.search(containing_tag.group()) or EVENT_TAG.search(containing_tag.group())):
        return None
    tail = text[cue.end:cue.end + 100]
    sky = SKY_TOPIC.match(tail)
    evening = EVENING_TOPIC.match(tail)
    for sight in sights:
        if cue.end <= sight.start():
            gap = text[cue.end:sight.start()]
            if len(gap) > 86:
                break
            if any(cue.end <= other.start < sight.start() for other in cues if other != cue):
                continue
            if OLD_OR_REPOST.search(gap) or OTHER_TIME.search(gap) or FORECAST.search(gap):
                continue
            sentence_breaks = len(HARD_BREAK.findall(gap))
            pieces = BREAK.split(gap)
            sight_phrase = text[sight.start():sight.end() + 14]
            described = bool(GLOW_DESCRIPTION.match(sight_phrase))
            observed = any(
                (OBSERVATION_WORD.search(piece) or NEGATIVE.search(piece))
                and not re.search(r"(?:遇见|遇到|看见|看到)(?:了)?(?:你|他|她|朋友|同学)(?:\W|$|心情)", piece)
                for piece in pieces[-2:]
            )
            tagged_photo = (
                sky and re.search(r"原相机|直出|实拍|拍摄|玻璃照|#随手拍#", gap)
                and any(tag.start() < sight.start() < tag.end() for tag in topics)
            )
            weather = sky and len(gap) <= 60 and len(pieces) <= 4 and (sentence_breaks <= 1 or tagged_photo)
            timed_evening = evening and len(gap) <= 65 and sentence_breaks <= 1 and len(pieces) <= 4
            movement = len(gap) <= 82 and sentence_breaks <= 1 and (
                (any(SAME_OUTING.match(piece) for piece in pieces[1:]) and observed)
                or (PLACE_IN_MOTION.search(gap) and described)
            )
            if weather or timed_evening or movement:
                return bool(NEGATIVE.search(gap))
        elif sight.end() <= cue.start:
            gap = text[sight.end():cue.start]
            if len(gap) > 44 or any(sight.end() <= other.start < cue.start for other in cues if other != cue):
                continue
            sight_tag = next((tag for tag in topics if tag.start() < sight.start() < tag.end()), None)
            if not sight_tag or OLD_OR_REPOST.search(gap + tail[:20]) or OTHER_TIME.search(gap):
                continue
            if PHOTO_AFTER.match(tail) and not OTHER_SUBJECT.search(tail[:22]):
                return bool(NEGATIVE.search(tail[:22]))
            if sky and len(gap) <= 18 and SHORT_GAP.fullmatch(text[sight_tag.end():cue.start]):
                return bool(NEGATIVE.search(tail[:22]))
            if PLAIN_GLOW.match(tail) and len(gap) <= 36:
                return False
    return None


def ties_date_to_sight(text, cue, sights, boundaries):
    """Require a local link when a range or a retrospective cue could compete."""
    left, right = clause_limits(text, cue, boundaries)
    if CAPTURE_BEFORE.search(text[left:cue.start]):
        return True
    for sight in sights:
        if cue.end <= sight.start() < right:
            gap = text[cue.end:sight.start()]
            if not OTHER_TIME.search(gap) and (
                SHORT_GAP.fullmatch(gap)
                or re.fullmatch(r"的?(?:\s*[\u4e00-\u9fff]{0,5})?(?:的|份|之)?\s*", gap)
                and gap.startswith(("的", "份", "之", "傍晚", "黄昏"))
                or (len(gap) <= 28 and OBSERVATION_WORD.search(gap))
                or (len(gap) <= 18 and re.search(r"见到|抓拍|没看|未见|挡住|遮住", gap))
                or (re.fullmatch(r"[\u4e00-\u9fff]{1,6}的", gap) and not FORECAST.search(gap))
                or (cue.kind == "today" and re.fullmatch(r"\d{1,2}[日号]的?", gap))
            ):
                return True
        if left <= sight.start() and sight.end() <= cue.start:
            gap = text[sight.end():cue.start]
            if re.fullmatch(r"(?:是|正是|出现在|拍摄于|摄于|拍于)\s*", gap):
                return True
    return False


POSITIVE_OBSERVATION = r"有(?:出现)?|出现|看见|看到|拍到|拍下|遇见|遇到|见到|观测到"
PARALLEL_REPORT = re.compile(
    rf"\s*(?:的?(?:傍晚|晚上|黄昏)\s*)?(?P<leading_sight>{SIGHT.pattern})?\s*"
    rf"(?:还|也|就|终于|却|反倒|倒是)?\s*"
    rf"(?:(?P<negative>没有(?:能)?|没(?:有|能)?|并未|未能|未|不曾|无)"
    rf"(?:{POSITIVE_OBSERVATION})?|看不到(?P<cannot>)|(?P<positive>{POSITIVE_OBSERVATION}))"
    rf"[了过]?(?:\s*(?:[一两三][抹场片道]|[一两]次))?\s*(?P<trailing_sight>{SIGHT.pattern})?"
    r"\s*[啊呀呢啦哦哇吧诶耶]*[。.!！?？…🌇🌆✨🌅]*\s*"
)
PARALLEL_JOIN = re.compile(r"[\s,。！？!?;；.…]*(?:但是|可是|不过|而且|而|但|却|反倒|反而)?\s*$")
CONDITIONAL_REPORT = re.compile(r"(?:假如|如果|假设|要是|比如|例如|听说|据说)\s*$")


def contrasting_observations(text, cues, boundaries):
    """Find adjacent dated observations that report opposite outcomes."""
    for earlier, later in zip(cues, cues[1:]):
        if earlier.text == later.text:
            continue
        left, _ = clause_limits(text, earlier, boundaries)
        _, right = clause_limits(text, later, boundaries)
        if CONDITIONAL_REPORT.search(text[left:earlier.start]):
            continue
        gap = text[earlier.end:later.start]
        if len(gap) > 55 or right - later.end > 55:
            continue
        join = PARALLEL_JOIN.search(gap)
        first = PARALLEL_REPORT.fullmatch(gap[:join.start()])
        second = PARALLEL_REPORT.fullmatch(text[later.end:right])
        if not first or not second:
            continue
        if not any(match["leading_sight"] or match["trailing_sight"] for match in (first, second)):
            continue
        if bool(first["positive"]) != bool(second["positive"]):
            return earlier, later
    return None


def decide(body, published, latitude, longitude):
    text = unicodedata.normalize("NFKC", body)
    cues = list(find_candidates(text))
    if not cues:
        return Decision(None, "无有效日期关键词")
    sights = list(SIGHT.finditer(text))
    if not sights or (FIGURATIVE_DATE.search(text) and not OBSERVATION_WORD.search(text)):
        return Decision(None, "日期未能关联到晚霞", " / ".join(c.text for c in cues))
    # An adjacent calendar label in a single phrase such as 今日小年 is redundant.
    cues = [cue for index, cue in enumerate(cues) if not (
        cue.kind in {"calendar", "new_year"} and index and cues[index - 1].kind in {"today", "now"}
        and re.fullmatch(r"[\s#的]*", text[cues[index - 1].end:cue.start])
    )]
    range_endpoints = {
        cue
        for earlier, later in zip(cues, cues[1:])
        if RANGE_CONNECTOR.fullmatch(text[earlier.end:later.start])
        for cue in (earlier, later)
    }
    boundaries = tuple(BREAK.finditer(text))
    if range_endpoints:
        independent = [
            cue for cue in cues
            if cue not in range_endpoints and ties_date_to_sight(text, cue, sights, boundaries)
        ]
        if not independent:
            return Decision(None, UNRESOLVED_RANGE, " / ".join(c.text for c in cues if c in range_endpoints))
        cues = independent
    if pair := contrasting_observations(text, cues, boundaries):
        return Decision(None, UNRESOLVED_CONFLICT, " / ".join(cue.text for cue in pair))
    linked = []
    for cue in cues:
        negative = association(text, cue, sights, boundaries, cues)
        if negative is not None:
            linked.append((cue, negative))
    if not linked:
        for cue in cues:
            negative = narrative_association(text, cue, sights, cues)
            if negative is not None:
                linked.append((cue, negative))
    if not linked:
        if range_endpoints:
            return Decision(None, UNRESOLVED_RANGE, " / ".join(c.text for c in sorted(range_endpoints, key=lambda cue: cue.start)))
        return Decision(None, "日期未能关联到晚霞", " / ".join(c.text for c in cues))
    if CONTRAST.search(text) and any(not negative for _, negative in linked):
        linked = [item for item in linked if not item[1]]
    if RANGE.search(text) and all(c.kind in {"today", "now", "past", "short", "weekday"} for c, _ in linked):
        has_retelling = any(RETELL.search(text[max(0, c.start - 18):c.start]) for c, _ in linked)
        if has_retelling:
            anchored = [(c, negative) for c, negative in linked if ties_date_to_sight(text, c, sights, boundaries)]
            if not anchored:
                return Decision(None, UNRESOLVED_RANGE, " / ".join(c.text for c, _ in linked))
            linked = anchored
            # A later date in a separate observation can still make a recap ambiguous.
            tied_cues = {c for c, _ in linked}
            for cue in cues:
                if cue in tied_cues:
                    continue
                following = next((s for s in sights if cue.end <= s.start() <= cue.end + 45), None)
                if not following or any(cue.end <= c.start < following.start() for c in cues if c != cue):
                    continue
                passage = text[cue.end:following.end()]
                if not HARD_BREAK.search(passage) and not re.search(r"旧照|旧图|库存|补发|补档|之前拍", passage):
                    if re.search(r"拍了|拍到|拍下|捕捉|看见|看到|见到|遇见|遇到", passage):
                        linked.append((cue, bool(NEGATIVE.search(passage))))
    resolved = [convert(cue, published, text, latitude, longitude) for cue, _ in linked]
    known = {item.day for item in resolved if item.day}
    if len(resolved) == 1:
        return resolved[0]
    if len(known) == 1 and all(item.day for item in resolved):
        return next((item for item in resolved if item.status == "正文日期"), resolved[0])
    return Decision(None, UNRESOLVED_CONFLICT, " / ".join(item.evidence for item in resolved))
