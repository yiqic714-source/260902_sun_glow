"""Convert date expressions selected from Weibo text to Gregorian dates."""
import calendar
import re
import unicodedata
from datetime import date, timedelta

import holidays
from dateutil.easter import easter
from lunardate import LunarDate
from weibo_model import candidates, Candidate

RELATIVE = {
    "今天":0,"今日":0,"今晚":0,"今夜":0,"今儿":0,"今夕":0,"today":0,"tonight":0,
    "昨天":-1,"昨日":-1,"昨晚":-1,"昨夜":-1,"yesterday":-1,
    "前天":-2,"前日":-2,"前晚":-2,"此刻":0,"此时此刻":0,
}
LUNAR = {
    "春节":(1,1),"大年初一":(1,1),"元宵":(1,15),"端午":(5,5),"七夕":(7,7),
    "中元":(7,15),"中秋":(8,15),"重阳":(9,9),"腊八":(12,8),
}
FIXED = {
    "元旦":(1,1),"情人节":(2,14),"愚人节":(4,1),"五一":(5,1),"劳动节":(5,1),
    "六一":(6,1),"儿童节":(6,1),"国庆":(10,1),"国庆节":(10,1),"双十一":(11,11),
    "平安夜":(12,24),"圣诞夜":(12,24),"圣诞节":(12,25),"圣诞":(12,25),
    "万圣节前夜":(10,31),"万圣节":(10,31),"法国国庆节":(7,14),"美国独立日":(7,4),
    "跨年夜":(12,31),"跨年":(12,31),
}
SOLAR_TERMS = "冬至 小寒 大寒 立春 雨水 惊蛰 春分 清明 谷雨 立夏 小满 芒种 夏至 小暑 大暑 立秋 处暑 白露 秋分 寒露 霜降 立冬 小雪 大雪".split()
WEEKDAY = {v:i for i,v in enumerate("一二三四五六日")}
WEEKDAY["天"] = 6
DIGITS = dict(zip("零一二三四五六七八九",range(10))) | {"〇":0,"两":2}
EXTRA = re.compile(r"(?<!\d)(?:19|20)\d{2}[01]\d[0-3]\d(?!\d)|(?<!\d)(?:19|20)\d{2}[，,、]\d{1,2}[，,、]\d{1,2}(?!\d)|(?<!\d)(?:19|20)\d{2}年?(?:的)?最后(?:一[场次抹个])?的?晚霞|农历跨年(?:夜)?|(?:正月|腊月|冬月)初[一二三四五六七八九十]|(?:美国|加拿大)感恩节|(?:西方|东正教)复活节|(?:周|星期)[一二三四五六日天]|此时此刻|此刻|今儿|今夕")
SOLAR_TERM_CANDIDATE = re.compile(r"^(?:去岁|去年|今年|前年|\d{4}年)?(?:" + "|".join(SOLAR_TERMS) + ")")
MEASURE_UNIT = re.compile(
    r"\s*(?:公里|千米|百米|厘米|毫米|米|英里|千克|公斤|克|斤|升|毫升|卡路里|千卡|大卡|度|[％%]|"
    r"(?:km|cm|mm|kg|mg|kcal|m|g)(?![a-z]))", re.I
)
PUBLICATION_WINDOW_TERMS = {"今天", "今日", "今晚"}


def requires_publication_window(span):
    return unicodedata.normalize("NFKC", span).strip() in PUBLICATION_WINDOW_TERMS


def number(s):
    s = s.strip("初")
    if s.isdigit():
        return int(s)
    if s.startswith("廿"):
        return 20+(number(s[1:]) if s[1:] else 0)
    if "十" in s:
        left, right = s.split("十")
        return 10*(number(left) if left else 1)+(number(right) if right else 0)
    return int("".join(str(DIGITS[c]) for c in s))


def expanded(body):
    found = {}
    for c in candidates(body):
        if c.kind == "节日" and SOLAR_TERM_CANDIDATE.match(c.text):
            continue
        if c.kind in {"公历", "紧凑月日"} and MEASURE_UNIT.match(body, c.end):
            continue
        found[c.start, c.end] = c
    for match in EXTRA.finditer(body):
        if not MEASURE_UNIT.match(body, match.end()):
            found.setdefault(match.span(), Candidate(*match.span(), "补充日期", match.group()))
    return sorted(found.values(), key=lambda c: (c.start, c.end))


def nth_weekday(year, month, weekday, n):
    day=date(year,month,1)
    return day+timedelta(days=(weekday-day.weekday())%7+7*(n-1))


def festival(name, year, body):
    if name in FIXED: return [date(year,*FIXED[name])]
    if name in {"除夕","大年三十","农历跨年","农历跨年夜"}:
        return [LunarDate(year,1,1).toSolarDate()-timedelta(days=1)]
    if name in {"小年"}:
        return [LunarDate(year-1,12,d).toSolarDate() for d in (23,24)]
    if (lunar_name := name if name in LUNAR else name.removesuffix("节")) in LUNAR:
        return [LunarDate(year,*LUNAR[lunar_name]).toSolarDate()]
    if name.endswith("感恩节"):
        options = {
            "美国": nth_weekday(year,11,3,4),
            "加拿大": nth_weekday(year,10,0,2),
        }
        explicit = [d for place,d in options.items() if place in name or place in body]
        return list(set(explicit)) if explicit else list(options.values())
    if name.endswith("复活节"):
        if "东正教" in name or "东正教" in body: return [easter(year,method=2)]
        if "西方" in name or "天主教" in body: return [easter(year,method=3)]
        return list({easter(year,method=2), easter(year,method=3)})
    if name=="母亲节": return [nth_weekday(year,5,6,2)]
    if name=="父亲节": return [nth_weekday(year,6,6,3)]
    if name in {"开斋节","古尔邦节","排灯节"}:
        regions = {"马来西亚":"MY","新加坡":"SG","印度尼西亚":"ID","印度":"IN","巴基斯坦":"PK"}
        applicable = {code for place,code in regions.items() if place in body}
        if len(applicable)==1:
            holiday_calendar = holidays.country_holidays(applicable.pop(),years=year,language="en_US")
            phrase = {"开斋节":r"Fitr|Puasa","古尔邦节":r"Adha|Haji","排灯节":r"Diwali|Deepavali"}[name]
            dates=[d for d,label in holiday_calendar.items() if re.search(phrase,label,re.I)]
            return [min(dates)] if dates else []
    return []


def parse_date(span,published,body):
    """Return a unique day or a conservative reason and candidate days."""
    s=unicodedata.normalize("NFKC",span).strip().casefold()
    try:
        options, reason = _parse(s,published,body)
    except (ValueError, KeyError, OverflowError, TypeError, NotImplementedError):
        return None,"日期格式或历法换算失败",[]
    choices=sorted({d for d in options if d<=published})
    if len(choices)==1 and not reason:
        return choices[0],"",choices
    return None,reason or "日期候选不唯一或晚于发布时间",choices


def _parse(s, base, body):
    if s in RELATIVE:
        return [base+timedelta(days=RELATIVE[s])],""
    m=re.fullmatch(r"(上周|本周|周|星期)([一二三四五六日天])",s)
    if m:
        wd=WEEKDAY[m[2]]
        if m[1] in {"上周","本周"}:
            return [base-timedelta(days=base.weekday()+(7 if m[1]=="上周" else 0)-wd)],""
        return [base-timedelta(days=(base.weekday()-wd)%7)],""
    if m:=re.fullmatch(r"(\d{4})\s*年?\s*的?\s*第[一1]个晚霞",s):
        return [date(int(m[1]),1,1)],""
    if m:=re.fullmatch(r"(\d{4})年?(?:的)?最后(?:一[场次抹个])?的?晚霞",s):
        return [date(int(m[1]),12,31)],""
    if m:=re.fullmatch(r"(上个?月)(?:最后一天|第([0-9一二三四五六七八九十]+)天)",s):
        last=base.replace(day=1)-timedelta(days=1)
        return [last if not m[2] else last.replace(day=number(m[2]))],""
    if re.fullmatch(r"(?:19|20)\d{6}",s):
        return [date(int(s[:4]),int(s[4:6]),int(s[6:]))],""
    if re.fullmatch(r"\d{4}",s) and 1<=int(s[:2])<=12:
        return month_day(base,int(s[:2]),int(s[2:]))
    if m:=re.fullmatch(r"(?:(\d{2,4})[-./,、])?(\d{1,2})[-./,、](\d{1,2})",s):
        if m[1]:
            y=int(m[1]); return [date(y if y>=100 else 2000+y,int(m[2]),int(m[3]))],""
        return month_day(base,int(m[2]),int(m[3]))
    if m:=re.fullmatch(r"(?:(\d{4})年)?([\d一二三四五六七八九十两〇]+)月(最后一天|[\d一二三四五六七八九十廿两〇]+[日号])",s):
        month=number(m[2])
        y=int(m[1]) if m[1] else base.year
        day=calendar.monthrange(y,month)[1] if m[3]=="最后一天" else number(m[3][:-1])
        return ([date(y,month,day)],"") if m[1] else month_day(base,month,day)
    if m:=re.fullmatch(r"(?:(\d{4})年)?(?:农历|阴历)?([正腊冬\d一二三四五六七八九十]+)月(初[一二三四五六七八九十]|[\d一二三四五六七八九十廿]+)[日号]?",s):
        month={"正":1,"腊":12,"冬":11}.get(m[2])
        day=number(m[3])
        if not month and not re.search("农历|阴历|初",s):
            return [],"月份和日序的历法不明确"
        month=month or number(m[2])
        year=int(m[1]) if m[1] else LunarDate.fromSolarDate(base.year,base.month,base.day).year
        return [LunarDate(year,month,day).toSolarDate()], ""
    if s=="十五" and "中秋" in body:
        return festival("中秋",base.year,body),""
    m=re.match(r"(?:(\d{4})年|(去年|去岁|前年|今年))?(.+)",s)
    year=int(m[1]) if m[1] else base.year-{"去年":1,"去岁":1,"前年":2}.get(m[2],0)
    name=m[3]
    if "假期" in name:
        return [],"节日假期日序需核对当年放假安排"
    offsets={"前一晚":-1,"前一天":-1,"后一晚":1,"后一天":1,"当天":0}
    offset=0
    for suffix,value in offsets.items():
        if name.endswith(suffix):
            name=name[:-len(suffix)];offset=value;break
    if order:=re.search(r"(?P<direction>前|后)?第(?P<num>[\d一二三四五六七八九十]+)[天日]$",name):
        offset=number(order["num"])
        if order["direction"]=="前": offset=-offset
        elif not order["direction"]:
            if not name.startswith("国庆"):
                return [],"节日日序缺少明确定义"
            offset-=1
        name=name[:order.start()]
    options=[d+timedelta(days=offset) for d in festival(name,year,body)]
    if not (m[1] or m[2]):
        if name.startswith(("跨年","除夕","春节")):
            options += [d+timedelta(days=offset) for d in festival(name,year-1 if name.startswith("跨年") else year+1,body)]
        if len(set(options))>1 and not name.startswith(("跨年","除夕","春节")):
            return options,"节日地区或历法版本无法唯一确定"
        options=[d for d in options if 0<=(base-d).days<=14]
    return options,"" if options else "无法确认节日年份或适用的节日日历"


def month_day(base,month,day):
    result=date(base.year,month,day)
    if result>base:
        result=date(base.year-1,month,day)
    return ([result],"") if (base-result).days<=62 else ([result],"月日缺少年份且距发帖较远")
