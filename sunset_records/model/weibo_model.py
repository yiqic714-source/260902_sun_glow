"""Train and run local Weibo observation and date-expression models."""
import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import unicodedata
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

OBSERVED = "实际观测"
EXCLUDED = "无具体观测"
EXPLICIT = "有明确日期表达"
NO_DATE = "无日期线索"
UNRESOLVED = "日期不可确定"
NUMBER = r"[0-9０-９一二三四五六七八九十两廿初〇零]+"
HOLIDAY = (
    r"万圣节前夜|平安夜|圣诞夜|圣诞节|圣诞|复活节|感恩节|开斋节|古尔邦节|排灯节|"
    r"情人节|母亲节|父亲节|愚人节|万圣节|法国国庆节|美国独立日|跨年夜|跨年|元旦|"
    r"春节|除夕|大年三十|大年初一|元宵节|元宵|端午节|端午|七夕|中秋节|中秋|"
    r"重阳节|重阳|腊八节|腊八|小年|中元节|国庆节|国庆|五一|劳动节|六一|儿童节|"
    r"双十一|清明节|清明|冬至|夏至|春分|秋分|白露|小暑|大暑|立春|立秋|立冬"
)
RELATIVE = r"今天|今日|今晚|今夜|昨天|昨日|昨晚|昨夜|前天|前晚|前日|上周[一二三四五六日天]|本周[一二三四五六日天]|上个?月(?:最后一天|第[一二三四五六七八九十0-9]+天)|(?<![A-Za-z])(?:today|yesterday|tonight)(?![A-Za-z])"
OFFSET = rf"(?:假期)?(?:前一晚|后一晚|前一天|后一天|当天|前夜|(?:前|后)?第{NUMBER}[天日]|最后一天)"
PATTERNS = [
    ("相对", RELATIVE),
    ("公历", rf"(?<!\d)(?:\d{{4}}年)?{NUMBER}月(?:最后一天|{NUMBER}[日号])"),
    ("公历", r"(?<![\d:：])(?:\d{4}[-./／．－])?(?:0?[1-9]|1[0-2])[-./／．－](?:0?[1-9]|[12]\d|3[01])(?![\d:：])"),
    ("紧凑月日", r"(?<!\d)(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])(?!\d)"),
    ("农历", rf"(?:农历|阴历){NUMBER}月{NUMBER}[日号]?|(?:正|腊|冬)月{NUMBER}[日号]?"),
    ("节日", rf"(?:去岁|去年|今年|前年|\d{{4}}年)?(?:美国|加拿大|日本)?(?:{HOLIDAY})(?:{OFFSET}|节气到了)?"),
]
FIRST_YEAR_GLOW = re.compile(r"(?<!\d)(?P<year>[12]\d{3})\s*年?\s*的?\s*第[一1]个晚霞")
MID_AUTUMN_WITHOUT_DAY = re.compile(r"第[一1]个中秋节[，,、\s]*第[一1]个(?:没|没有|未)回家的节日")
HABITUAL_GLOW = re.compile(r"晚霞(?:总是?|常常?|往往)出现在")
LITERARY_PASSAGE = re.compile(r"日月星辰[，,、\s]*斗转星移.{0,45}沙漠中的一粒小沙")
LYRIC_LINE = re.compile(r"一起看愚蠢的晚霞吧")
MUSIC_CUE = re.compile(r"音乐人|歌词|歌手|乐队|ComZ|Bad Sweetheart", re.I)
QUOTATION = re.compile(r"“([^”]*)”|「([^」]*)」|『([^』]*)』|\"([^\"]*)\"")
DATE_PATTERNS = [(kind,re.compile(pattern,re.I)) for kind,pattern in PATTERNS]
SIGHT = re.compile(r"晚霞|霞光|日落|落日|火烧云|余晖|夕阳")
MULTI_DAY = re.compile(r"这[几些三四五六七两二0-9]+天|(?:连续|连着|连上|连下)[一二三四五六七八九十两0-9]+天|[一二三四五六七八九十两0-9]+天的(?:假期|行程|旅行)|(?:多日|数日|假期期间|几日游)")
DIRECT_REPORT = re.compile(
    r"(?:实际|亲眼|终于|第一次|没|未)?(?:看(?:见|到)|拍(?:到|下)|遇(?:见|到)).{0,9}(?:晚霞|霞光)"
    r"|(?:晚霞|霞光).{0,9}(?:拍(?:到|下)|遮挡|挡住|没拍|没看到)"
)
RANGE = re.compile(r"这[几些三四五六七两二0-9]+天|多日|隔离第|假期[前后期间开始]*|旅程|游记|行程|那[天一晚]|当时|以前|上次|旧[照图]|好久没|期间|第[一二三四五六七八九十0-9]+天|去年|近期|近日|回顾|回忆|每天晚霞|夏季")
NON_SIGHT = re.compile(r"晚霞行千里|晚霞般|像晚霞|晚霞一样|歌词|纯属虚构|小说|诗[句词]|文案|比喻|晚霞行动|实践队|应援|贩卖.{0,5}晚霞|晚霞.{0,4}(?:送给|奔你)|(?:藏|偷|携).{0,5}晚霞")
ACTUAL = re.compile(r"看到|拍到|看见|拍下|拍摄|实拍|随手拍|随拍|照片|观[赏测]|看晚霞|#生活手记#|#生活点滴#")
BLOCKED = re.compile(r"(?:没|未|没有|并无|看不到|错过|挡住|遮住|遮挡|拍不出).{0,9}(?:晚霞|霞光)|晚霞.{0,9}(?:挡住|遮住|遮挡|没拍|没看到)")
GREET = re.compile(r"祝|快乐|提前|迎接|准备|快到|将到")
DATE_LINK = re.compile(r"(?:落山后|日落后|到了|就是)(?:就[是到])?\s*$")
STOP = re.compile(r"[。！？!？；;\n]")

@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    kind: str
    text: str


def candidates(body):
    spans = {}
    for kind, pattern in DATE_PATTERNS:
        for m in pattern.finditer(body):
            spans.setdefault(m.span(), Candidate(*m.span(), kind, m.group()))
            if kind == "节日":
                base = re.sub(r"(?:节气到了|节)$", "", m.group())
                if base != m.group() and (m.group().endswith("节气到了") or base.endswith(("端午","中秋","清明","元宵","重阳","腊八"))):
                    sub = m.start(), m.start()+len(base)
                    spans.setdefault(sub, Candidate(*sub, kind, base))
    if "中秋" in body:
        for m in re.finditer(r"(?<![二三四五六七八九])十五", body):
            spans.setdefault(m.span(), Candidate(*m.span(), "农历", m.group()))
    for m in FIRST_YEAR_GLOW.finditer(body):
        spans[m.span()] = Candidate(*m.span(), "年初首场晚霞", m.group())
    return sorted(spans.values(), key=lambda x: (x.start, x.end))


def candidate_features(body, cand, sights):
    before = body[max(0,cand.start-20):cand.start]
    after = body[cand.end:cand.end+24]
    nearest = min(sights,key=lambda m:min(abs(m.start()-cand.end),abs(cand.start-m.end())),default=None)
    gap = 200 if nearest is None else max(nearest.start()-cand.end,cand.start-nearest.end(),0)
    across_stop = False
    if nearest:
        if nearest.start()>=cand.end:
            across_stop = bool(STOP.search(body[cand.end:nearest.start()]))
        elif nearest.end()<=cand.start:
            across_stop = bool(STOP.search(body[nearest.end():cand.start]))
    f = {
        "type="+cand.kind:1, "gap":min(gap,80)/80, "near":gap<=7, "same_clause":not across_stop,
        "is_start":cand.start<9, "before_sight":bool(nearest and cand.end<=nearest.start()),
        "near_greeting":bool(GREET.search(before[-7:]+after[:10])),
        "greeting_after":bool(re.search(r"快乐|将到|快到", after[:9])),
        "describes_sight":bool(re.match(r"(?:的)?(?:晚霞|日落|天空|云霞)",after)),
        "holiday_sequence":bool(re.search(r"假期第|前夜|前一晚|最后一天",cand.text)),
        "holiday_context":bool(re.search(r"节气到了|日出后|落山后|就是",cand.text+before[-10:]+after[:9])) ,
        "prefix_hash":before.endswith("#"), "next_hash":after.startswith("#"),
        "relative_with_suffix":after.startswith(("份","的")), "timestamp_suffix":bool(re.match(r"\s*\d\d?:\d\d",after)),
        "takes_photo":bool(ACTUAL.search(before[-9:]+after[:12])),
        "event_suffix":bool(re.match(r"(?:去|到|出发|吃|开始|准备|打算|上班|听|的快乐)",after)),
        "end_modifier":bool(re.search(r"前|后|第|最后|夜",cand.text)), "length":min(len(cand.text),22)/22,
    }
    for marker in ("晚霞","今","昨","份","的","拍","图","快乐","预","祝","天","到","去"):
        if marker in before[-8:]: f["left:"+marker]=1
        if marker in after[:9]: f["right:"+marker]=1
    return f


def document_features(body):
    return {
        "actual":float(bool(ACTUAL.search(body))), "blocked":float(bool(BLOCKED.search(body))),
        "figurative":float(bool(NON_SIGHT.search(body))), "sights":min(len(SIGHT.findall(body)),4)/4,
        "hashes":min(body.count("#"),12)/12, "length":min(len(body),250)/250,
        "range":float(bool(RANGE.search(body))), "photo":float("摄影" in body or "随手拍" in body),
        "short_caption":len(body)<35 and bool(SIGHT.search(body)),
    }


def clean_for_vectorizer(body):
    # Crawled posts append their platform location label after “ 2”.
    return re.sub(r"\s+2[^\n]{1,120}(?:收起d)?\s*$","",body)


def exclusion_rule(body):
    """Recognize habitual statements and clearly literary use of 晚霞."""
    text = clean_for_vectorizer(body).strip()
    if DIRECT_REPORT.search(text) or BLOCKED.search(text) or FIRST_YEAR_GLOW.search(text):
        return False
    if HABITUAL_GLOW.search(text) or LITERARY_PASSAGE.search(text):
        return True
    if LYRIC_LINE.fullmatch(text.strip("“”「」『』\"。！？!? ")):
        return True
    if not MUSIC_CUE.search(text):
        return False
    quotations = list(QUOTATION.finditer(text))
    return bool(quotations and any(LYRIC_LINE.search(q.group()) for q in quotations)
                and all(any(q.start() <= m.start() < q.end() for q in quotations)
                        for m in SIGHT.finditer(text)))


def feature_text(body, structured):
    if not structured:
        return clean_for_vectorizer(body)
    repetitions = []
    for key,value in document_features(body).items():
        if value and key in {"actual","blocked","figurative","photo","short_caption"}:
            repetitions.append(" "+(" "+key+" ")*3)
    return clean_for_vectorizer(body)+"".join(repetitions)


def train_text(rows, structured):
    from sklearn.pipeline import make_pipeline
    texts=[feature_text(r["微博正文"],structured) for r in rows]
    return make_pipeline(
        TfidfVectorizer(analyzer="char",ngram_range=(1,4),min_df=2,sublinear_tf=True),
        LogisticRegression(C=6,class_weight="balanced",max_iter=500),
    ).fit(texts,[r["观测类别"] for r in rows])


def train_ranker(rows):
    features=[]; labels=[]
    for r in rows:
        if r["观测类别"]!=OBSERVED:
            continue
        body=r["微博正文"]; sights=list(SIGHT.finditer(body))
        for c in candidates(body):
            features.append(candidate_features(body,c,sights))
            labels.append(is_gold(r,c))
    enc=DictVectorizer().fit(features)
    ranker=LogisticRegression(C=6,class_weight="balanced",max_iter=500)
    return enc,ranker.fit(enc.transform(features),labels)


def is_gold(row,c):
    return row["日期状态"]==EXPLICIT and c.start==int(row["日期片段起点"]) and c.end==int(row["日期片段终点"])


def rank(body, components):
    options=candidates(body)
    if not options:
        return []
    enc,ranker=components
    sights=list(SIGHT.finditer(body))
    x=enc.transform([candidate_features(body,c,sights) for c in options])
    ranked=sorted(zip(options, map(float,ranker.predict_proba(x)[:,1])),key=lambda pair:pair[1],reverse=True)
    top=ranked[0][0]
    # When the top relative date introduces a separate activity, prefer a
    # unique competing date that directly introduces seeing or photographing.
    if top.kind=="相对" and re.match(r"(?:去看展|开会|上班|上课|吃饭|购物|打算|准备)",body[top.end:]):
        anchored=[
            item for item in ranked[1:]
            if re.match(r"(?:我)?(?:才|刚|刚刚|终于)?(?:看见|看到|拍到|拍下|遇见|遇到)(?:了)?(?:这场|一场)?(?:晚霞|霞光)",body[item[0].end:])
        ]
        if len(anchored)==1:
            selected=anchored[0]
            return [selected]+[item for item in ranked if item!=selected]
    return ranked


def date_features(body, ranked):
    f=document_features(body)
    f["range"]*=3
    f["options"]=min(len(ranked),5)/5
    if ranked:
        c,score=ranked[0]
        f.update(candidate_features(body,c,list(SIGHT.finditer(body))))
        f["rank"]=score
        f["margin"]=score-(ranked[1][1] if len(ranked)>1 else 0.)
    return f


def train_date_status(rows, ranked_rows):
    x=[date_features(r["微博正文"],ranked) for r,ranked in zip(rows,ranked_rows) if r["观测类别"]==OBSERVED]
    y=[r["日期状态"] for r in rows if r["观测类别"]==OBSERVED]
    enc=DictVectorizer().fit(x)
    estimator=LogisticRegression(C=6,class_weight="balanced",max_iter=500)
    return enc,estimator.fit(enc.transform(x),y)


def observation_score(bodies, model):
    classifier = model["observation"]
    if model.get("observation_backend") == "sentence":
        from sentence_vectors import get_encoder

        inputs = get_encoder().encode([clean_for_vectorizer(body) for body in bodies])
    else:
        inputs = [feature_text(body, model["structured"]) for body in bodies]
    return classifier.predict_proba(inputs)[:, list(classifier.classes_).index(EXCLUDED)]


def date_prediction(body, model):
    first_dates = list(FIRST_YEAR_GLOW.finditer(body))
    years = {int(match["year"]) for match in first_dates}
    if len(years) == 1:
        match = first_dates[0]
        return EXPLICIT, Candidate(*match.span(), "年初首场晚霞", match.group()), None, False
    if len(years) > 1 or MID_AUTUMN_WITHOUT_DAY.search(body):
        return UNRESOLVED, None, None, True

    ranked=rank(body,model["ranker"])
    enc,estimator=model["date_status"]
    scores=estimator.predict_proba(enc.transform([date_features(body,ranked)]))[0]
    scores=dict(zip(estimator.classes_,map(float,scores)))
    status=max(scores,key=scores.get)
    if not ranked and status==EXPLICIT:
        status=UNRESOLVED
    if status==NO_DATE and RANGE.search(body) and scores[UNRESOLVED]>=model["range_guard"]:
        status=UNRESOLVED
    selected=ranked[0][0] if status==EXPLICIT and ranked else None
    vague_holiday = any(
        cand.kind=="节日" and not GREET.search(body[max(0,cand.start-7):cand.end+8])
        for cand,_ in ranked
    )
    uncertain_no_date = status==NO_DATE and (
        bool(MULTI_DAY.search(body))
        or vague_holiday
        or scores[status]<0.55
        or (ranked and ranked[0][1]>=0.25)
        or any(DATE_LINK.search(body[max(0,c.start-12):c.start]) for c,_ in ranked)
    )
    needs_review=(
        status==UNRESOLVED
        or uncertain_no_date
        or (selected is not None and (ranked[0][1]<model["candidate_review"] or scores[status]<0.60))
    )
    return status,selected,scores[status],needs_review


PREDICTION_FIELDS = [
    "观测类别", "无具体观测概率", "观测需复核", "可自动删除", "日期状态", "日期原文",
    "日期片段起点", "日期片段终点", "日期状态概率", "日期需复核", "可进入日落筛选",
]


def observation_decision(body, p_excluded, model):
    rule_excluded = exclusion_rule(body)
    rule_observed = bool(FIRST_YEAR_GLOW.search(body))
    classify_at = model["exclude_threshold"]
    delete_at = model.get("automatic_exclude_threshold", max(classify_at, 0.68))
    review_at = model.get("observation_review_low", 0.42)

    if rule_excluded:
        return EXCLUDED, False, True
    if rule_observed:
        return OBSERVED, False, False

    label = EXCLUDED if p_excluded >= classify_at else OBSERVED
    review = bool(review_at <= p_excluded < delete_at)
    if label == EXCLUDED and (p_excluded < delete_at or DIRECT_REPORT.search(body)):
        review = True
    return label, review, bool(label == EXCLUDED and p_excluded >= delete_at and not review)


def predict_many(bodies, model):
    for body, p_excluded in zip(bodies, observation_score(bodies, model)):
        obs, obs_review, can_delete = observation_decision(body, p_excluded, model)
        status, candidate, confidence, date_review = (
            date_prediction(body, model) if obs == OBSERVED else ("不适用", None, 1., False)
        )
        yield {
            "观测类别": obs, "无具体观测概率": round(float(p_excluded), 5),
            "观测需复核": obs_review, "可自动删除": can_delete, "日期状态": status,
            "日期原文": candidate.text if candidate else "",
            "日期片段起点": candidate.start if candidate else None,
            "日期片段终点": candidate.end if candidate else None,
            "日期状态概率": round(confidence, 5) if confidence is not None else None,
            "日期需复核": date_review,
            "可进入日落筛选": obs == OBSERVED and status == NO_DATE and not (obs_review or date_review),
        }


def fit(rows, structured):
    from sklearn.model_selection import StratifiedGroupKFold
    ranker=train_ranker(rows)
    # Train the date-state classifier on out-of-fold candidate scores.
    groups=["".join(unicodedata.normalize("NFKC",r["微博正文"]).split()) for r in rows]
    states=[r["日期状态"] for r in rows]
    ranked_rows=[None]*len(rows)
    splitter=StratifiedGroupKFold(4,shuffle=True,random_state=276)
    for train,hold in splitter.split(rows,states,groups):
        sub_ranker=train_ranker([rows[i] for i in train])
        for i in hold:
            ranked_rows[i]=rank(rows[i]["微博正文"],sub_ranker)
    return {
        "observation":train_text(rows,structured),"structured":structured,"ranker":ranker,
        "date_status":train_date_status(rows,ranked_rows),
        "exclude_threshold":0.5,"range_guard":0.26,"candidate_review":0.52,
    }


def evaluate(rows, model):
    from collections import Counter
    results=Counter()
    errors=[]
    for row,p in zip(rows,predict_many([r["微博正文"] for r in rows],model)):
        body=row["微博正文"]; observation=row["观测类别"]; gold=row["日期状态"]
        results["rows"]+=1
        results["obs_correct"]+=p["观测类别"]==observation
        results["obs_review"]+=p["观测需复核"]
        if observation==EXCLUDED:
            results["gold_excluded"]+=1
            results["correctly_excluded"]+=p["观测类别"]==EXCLUDED
            results["correct_auto_exclusions"]+=p["可自动删除"]
        else:
            results["gold_observed"]+=1
            results["false_exclusions"]+=p["观测类别"]==EXCLUDED
            results["false_auto_exclusions"]+=p["可自动删除"]
            status,c,_,review=date_prediction(body,model)
            results["date_state_correct"]+=status==gold
            results["date_review"]+=review
            if gold==EXPLICIT:
                results["gold_explicit"]+=1
                results["candidate_found"]+=any(is_gold(row,item) for item in candidates(body))
                results["exact_span"]+=c is not None and is_gold(row,c)
                results["exact_span_end_to_end"]+=p["观测类别"]==OBSERVED and c is not None and is_gold(row,c)
                results["correct_automatic_date"]+=p["观测类别"]==OBSERVED and c is not None and is_gold(row,c) and not (review or p["观测需复核"])
                results["explicit_to_sunset"]+=p["可进入日落筛选"]
            elif gold==UNRESOLVED:
                results["gold_unresolved"]+=1
                results["unresolved_to_sunset"]+=p["可进入日落筛选"]
            if c is not None and not is_gold(row,c):
                results["wrong_date_selected"]+=1
                results["wrong_date_unflagged"]+=p["观测类别"]==OBSERVED and not (review or p["观测需复核"])
        if (p["观测类别"]!=observation or p["日期状态"]!=gold or
              (gold==EXPLICIT and p["日期片段起点"]!=int(row["日期片段起点"])) or
              (gold==EXPLICIT and p["日期片段终点"]!=int(row["日期片段终点"]))):
            errors.append({"样本ID":row["样本ID"],"微博正文":body,"标注观测类别":observation,
                           "标注日期状态":gold,"标注日期原文":row["日期原文"],**p})
    return dict(results),errors


def load_labels(path):
    with path.open(encoding="utf-8-sig",newline="") as source:
        return list(csv.DictReader(source))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    train=subs.add_parser("train")
    train.add_argument("labels",type=Path)
    train.add_argument("--extra-training",type=Path)
    train.add_argument("--out",type=Path,default=Path(__file__).parent/"runs/observation_training")
    train.add_argument("--validation-only",action="store_true")
    assess=subs.add_parser("evaluate")
    assess.add_argument("labels",type=Path)
    assess.add_argument("--model",type=Path,default=Path(__file__).resolve().parents[2]/"post_to_record/date_model.joblib")
    assess.add_argument("--output",type=Path)
    pred=subs.add_parser("predict")
    inp=pred.add_mutually_exclusive_group(required=True)
    inp.add_argument("--text")
    inp.add_argument("--csv",type=Path)
    pred.add_argument("--model",type=Path,default=Path(__file__).resolve().parents[2]/"post_to_record/date_model.joblib")
    pred.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.command=="train":
        rows=load_labels(args.labels)
        training=[r for r in rows if r["数据划分"]=="train"]
        if args.extra_training:
            extra=load_labels(args.extra_training)
            if any(r["数据划分"]!="train" for r in extra):
                parser.error("--extra-training 只接受训练样本")
            training+=extra
        valid=[r for r in rows if r["数据划分"]=="validation"]
        known_groups={}
        for row in training+valid+[r for r in rows if r["数据划分"]=="test"]:
            group="".join(unicodedata.normalize("NFKC",row["微博正文"]).split())
            previous=known_groups.setdefault(group,row["数据划分"])
            if previous!=row["数据划分"]:
                parser.error("规范化正文相同的样本横跨数据集合")
        comparison=[]
        best=None
        for structured in (False,True):
            model=fit(training,structured)
            for threshold in (0.5,0.58,0.65,0.72,0.8):
                model["exclude_threshold"]=threshold
                counts,_=evaluate(valid,model)
                comparison.append({"structured":structured,"exclude_threshold":threshold,**counts})
                score=(-counts["false_auto_exclusions"],-counts["false_exclusions"],counts["correctly_excluded"],
                       -counts["obs_review"],-threshold)
                if best is None or score>best[0]:
                    best=(score,model.copy())
        model=best[1]
        valid_metrics,valid_errors=evaluate(valid,model)
        print(json.dumps({"comparison":comparison,"selected_validation":valid_metrics},ensure_ascii=False,indent=2))
        args.out.mkdir(parents=True,exist_ok=True)
        report={"sklearn":sklearn.__version__,"train_rows":len(training),"validation":valid_metrics,
                "selected":{"structured":model["structured"],"exclude_threshold":model["exclude_threshold"]},
                "comparison":comparison,"validation_errors":valid_errors}
        if not args.validation_only:
            test=[r for r in rows if r["数据划分"]=="test"]
            report["test"],report["test_errors"]=evaluate(test,model)
            joblib.dump(model,args.out/"model.joblib",compress=3)
            print(json.dumps({"test":report["test"]},ensure_ascii=False))
        (args.out/("validation.json" if args.validation_only else "evaluation.json")).write_text(
            json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    elif args.command=="evaluate":
        rows=load_labels(args.labels)
        if not rows or any(row["数据划分"]!="test" for row in rows):
            parser.error("evaluate 只接受标记为 test 的 CSV")
        metrics,errors=evaluate(rows,joblib.load(args.model))
        report=json.dumps({"metrics":metrics,"errors":errors},ensure_ascii=False,indent=2)
        if args.output:
            args.output.write_text(report+"\n",encoding="utf-8")
        else:
            print(report)
    else:
        model=joblib.load(args.model)
        if args.text is not None:
            print(json.dumps(next(predict_many([args.text],model)),ensure_ascii=False))
            return
        if not args.output or args.csv.resolve()==args.output.resolve():
            parser.error("--csv 需要指定一个不同于输入文件的 --output")
        from itertools import islice
        with args.csv.open(encoding="utf-8-sig",newline="") as source, args.output.open("w",encoding="utf-8-sig",newline="") as dest:
            reader=csv.DictReader(source)
            fields=reader.fieldnames or []
            if "微博正文" not in fields:
                parser.error("CSV 缺少微博正文列")
            if set(fields).intersection(PREDICTION_FIELDS):
                parser.error("CSV 已包含模型输出列")
            writer=csv.DictWriter(dest,fieldnames=[*fields,*PREDICTION_FIELDS])
            writer.writeheader()
            for batch in iter(lambda:list(islice(reader,256)),[]):
                predictions=predict_many([r["微博正文"] for r in batch],model)
                writer.writerows({**row,**prediction} for row,prediction in zip(batch,predictions))


if __name__=="__main__":
    main()
