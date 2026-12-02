"""Resolve date evidence conservatively before considering the sunset window."""
import re

from datetime import timedelta

from dates import expanded, parse_date, RELATIVE
from weibo_model import EXPLICIT, NO_DATE, SIGHT, date_features, candidate_features

RANGE = re.compile(r"这[几些三四五六七两二0-9]+天|这段时间|近日|最近|前些天|前几天|近几日|每天|旅程|行程回顾|多日|旧照|旧图|库存|补发|回顾|那天|那晚|当时|上次|去年|前年|小时候|翻相册|高中时期|大学时期|去年夏天|假期(?:前|后|期间)?|第一个中秋节|曾经|去年拍")
DIRECT_AFTER = re.compile(r"^(?:(?:份|傍晚|晚上|晚间|的|在[^，。！？；;#!\n]{1,10}){0,3})"
                          r"(?:看到|看见|看|遇见|遇到|拍到|拍下|没拍到|没看到|没有|有|错过)?(?:了)?"
                          r"(?:这|一场|一抹|一片|绝美的?|超美的?|最美的?|美丽的?|好看的?|粉色的?|红色的?)?"
                          r"(?:晚霞|霞光|火烧云|日落|落日)")
GREET_AFTER = re.compile(r"^(?:快乐|安康|好|彩蛋|准备|祝)")
GREET_BEFORE = re.compile(r"(?:提前|祝(?:大家|你们|你)?|迎接|准备)\s*$")
SAME_DAY_FESTIVAL = re.compile(r"^(?:小年|春节|端午节?|中秋节?|元旦|国庆节?|清明节?|冬至)[#，,、\s]*(?:这(?:次|场|次的)?|的)?(?:晚霞|霞光|火烧云)")
WEATHER_NO_GLOW = re.compile(
    r"^(?:的)?(?:天气|天色|云层|云量|天空)[^。！？；;#!\n]{0,24}?"
    r"(?:没有出现|没出现|未出现|没能看到|没看到|没有看到|未见)[^。！？；;，,#!\n]{0,12}(?:晚霞|霞光|火烧云)"
)
CHECK_IN = re.compile(r"^贴纸打卡#\s*[^#。！？；;，,\n]{0,18}(?:晚霞|霞光|火烧云)")
SKY_NOW = re.compile(r"^[，,\s]*(?:你|大家|我们)?(?:所)?(?:看见|看到)[^。！？；;#!\n]{0,18}天空")
COMPACT_DATE = re.compile(r"(?:19|20)[0-9]{6}")
CAPTION_SEPARATOR = re.compile(r"[\s，,。.!！:：、·]*")
CAPTION_END = re.compile(r"\s*(?:#.*)?$", re.S)
SCENE_AFTER = re.compile(r"^(?![^。！？；;，,]{0,12}(?:开会|发工资|吃饭|看展|活动|赛|电影|课程|上课|演出))"
                         r"[^。！？；;，,#!\n]{1,16}(?:晚霞|霞光|日落|落日|火烧云)")
EVENING_SCENE = re.compile(r"^(?:的)?(?:傍晚|晚上|晚间|黄昏|日落时)")
OBSERVATION_ACTION = re.compile(r"(?:顶着|迎着|伴着|看到|看见|遇见|遇到|拍到|拍下|没看到|没有|错过)(?:了|的)?[^。！？；;，,#!\n]{0,8}(?:晚霞|霞光|火烧云|日落|落日)")
RETELLING = re.compile(r"听说|听人|想起|回忆|转发|转载|朋友圈|旧照|旧图|以前|去年|昨天|昨晚|前天|那天|打算|希望|要去")


def local_narrative(after):
    sight = SIGHT.search(after)
    if not sight:
        return False
    lead = after[:sight.start()]
    if RETELLING.search(lead):
        return False
    if EVENING_SCENE.match(after):
        return True
    action = OBSERVATION_ACTION.search(after)
    return bool(action and action.end() == sight.end() and not re.search(r"[。！？；;#!\n]", lead))


def caption_date(candidate, text, sights):
    if not COMPACT_DATE.fullmatch(candidate.text):
        return False
    return bool(CAPTION_END.fullmatch(text[candidate.end:]) and any(
        sight.end() <= candidate.start and CAPTION_SEPARATOR.fullmatch(text[sight.end():candidate.start])
        for sight in sights
    ))


CAPTION_TIMESTAMP = re.compile(r"^\s*\d{1,2}[:：]\d{2}(?:\s*#.*)?\s*$")
CAPTURE_BEFORE = re.compile(r"(?:拍摄于|摄于|拍于|拍摄日期[:：]?)\s*$")
DIGIT_NOISE = re.compile(r"(?:图|相机|型号|编号|镜头|设备|第|[Pp])\s*$")


class DateSelector:
    def __init__(self, model):
        self.model = model

    def choose(self, text, published):
        options=expanded(text)
        sights=list(SIGHT.finditer(text))
        usable=[]
        for c in options:
            before=text[max(0,c.start-12):c.start]
            after=text[c.end:c.end+38]
            if GREET_BEFORE.search(before) or (not c.text in RELATIVE and GREET_AFTER.match(after)):
                continue
            if c.kind=="紧凑月日" and (DIGIT_NOISE.search(before) or c.start>10 and not DIRECT_AFTER.match(after)):
                continue
            usable.append(c)
        scores=[]
        if usable:
            encoder, ranker = self.model["ranker"]
            features=encoder.transform([candidate_features(text,c,sights) for c in usable])
            scores=ranker.predict_proba(features)[:,1]
        ranked=sorted(zip(usable,map(float,scores)),key=lambda item:item[1],reverse=True)
        direct = {}
        relative_spans = [c for c in usable if c.text in RELATIVE]
        for c, score in ranked:
            before=text[max(0,c.start-12):c.start]
            after=text[c.end:c.end+80]
            if (c.kind=="年初首场晚霞" or DIRECT_AFTER.match(after) or
                    caption_date(c,text,sights) or
                    (c.text in RELATIVE and WEATHER_NO_GLOW.match(after)) or
                    (c.text=="今日" and before.endswith("#") and CHECK_IN.match(after)) or
                    (c.text in {"此刻","此时此刻"} and SKY_NOW.match(after)
                     and any(0<=c.start-sight.end()<=18 for sight in sights)) or
                    (c.text in RELATIVE and SAME_DAY_FESTIVAL.match(after)) or
                    (len(relative_spans)==1 and c.text in RELATIVE and local_narrative(after)) or
                    (len(relative_spans)==1 and c.text in RELATIVE and score>=0.48
                     and SCENE_AFTER.match(after)) or
                    (sights and c.kind=="公历" and len(c.text)>=8 and CAPTION_TIMESTAMP.match(text[c.end:])) or
                    (sights and CAPTURE_BEFORE.search(before)) or
                    (sights and c.start<=3 and c.kind=="公历" and score>=0.75)):
                day,reason,options=parse_date(c.text,published,text)
                direct[c.start,c.end]=(c, day, reason, options)
        # Prefer the complete occurrence when regex patterns overlap.
        # A directly linked relative date can disambiguate a same-event festival.
        strong=[v for (a,b),v in direct.items()
                if not any(x<=a and b<=y and (x,y)!=(a,b) for x,y in direct)]
        known={v[1] for v in strong if v[1]}
        if len(known)>1:
            # An explicit date at the start prevails over an adjacent "today"
            # in a post completed shortly after midnight.
            for c, day, _, _ in strong:
                if (c.kind in {"公历","紧凑月日"} and c.start<=2
                        and day==published-timedelta(days=1)
                        and all(other==day or (other==published and rel.start-c.end in range(4)
                                              and rel.text in RELATIVE)
                                for rel,other,_,_ in strong)):
                    return day,"正文日期",c.text
            return None, "正文包含多个与晚霞直接关联的日期", " / ".join(v[0].text for v in strong)
        if strong and known:
            matches=[v for v in strong if v[1] in known]
            selected=max(matches,key=lambda v:(len(v[0].text)>=8 and v[0].kind=="公历", v[0].text in RELATIVE))
            if any(v[1] is None and selected[1] not in v[3] for v in strong):
                return None, "与晚霞关联的日期存在未解歧义", " / ".join(v[0].text for v in strong)
            return selected[1],"正文日期",selected[0].text
        if strong:
            return None,strong[0][2] or "正文日期未能唯一换算",strong[0][0].text
        if RANGE.search(text):
            return None,"多日、回顾或假期语境，未找到对应单日",RANGE.search(text).group()
        if not ranked:
            return None,"无日期线索",""
        enc, clf=self.model["date_status"]
        probs=dict(zip(clf.classes_,clf.predict_proba(enc.transform([date_features(text,ranked)]))[0]))
        best, score=ranked[0]
        if probs.get(EXPLICIT,0)>=0.78 and score>=0.78:
            day,reason,_=parse_date(best.text,published,text)
            competing=[c for c,p in ranked[1:] if p>=0.58 and score-p<0.2
                       and (c.end<=best.start or c.start>=best.end)]
            if day and any(other!=day for other,_,_ in (parse_date(c.text,published,text) for c in competing)):
                return None,"多个日期候选与观测关系不明",best.text
            return (day,"正文日期",best.text) if day else (None,reason,best.text)
        if probs.get(NO_DATE,0)>=0.70 and score<0.45:
            return None,"无日期线索",""
        return None,"正文日期线索存在但对应关系或换算不明确",best.text
