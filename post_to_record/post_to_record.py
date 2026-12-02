"""Export dated, geocoded research records from the monthly screened CSVs."""
import argparse
import csv
import json
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if (HERE/".deps").is_dir():
    sys.path.append(str(HERE/".deps"))
for component in ("model","preprocess"):
    path = PROJECT/"sunset_records"/component
    if path.is_dir():
        sys.path.insert(0,str(path))

import joblib
from astral import Observer
from astral.sun import sunset
from date_selection import DateSelector
from dates import parse_date, requires_publication_window
from places import PlaceIndex
from weibo_model import fit, load_labels

BEIJING = ZoneInfo("Asia/Shanghai")
WINDOW = timedelta(minutes=60)
FIELDS = ["晚霞出现日期","经度","纬度"]


@lru_cache(maxsize=180000)
def local_sunset(lat,lon,day):
    return sunset(Observer(latitude=lat,longitude=lon),date=day,tzinfo=BEIJING)


def in_publication_window(published, setting):
    midnight = setting.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    return setting - WINDOW <= published < midnight


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        yield from csv.DictReader(stream,strict=True)


def export(args):
    origin, out = args.source.resolve(), args.output.resolve()
    if out == origin or origin in out.parents or out.exists():
        raise ValueError("请使用输入目录之外且尚不存在的输出目录")
    paths = sorted(origin.rglob("*_date_candidates.csv"))
    if args.months:
        paths = [p for p in paths if any(p.name.startswith("weibo_results_"+m+"_") for m in args.months)]
    if not paths:
        raise ValueError("找不到输入月度 CSV")
    for name in ("CN","HK","MO","TW"):
        if not (args.gazetteers/(name+".zip")).is_file():
            raise FileNotFoundError(f"缺少 GeoNames 数据：{name}.zip")
    locations = Counter(row["发布位置"] for path in paths for row in read(path))
    places=PlaceIndex(args.gazetteers,locations)
    print("已索引",len(locations),"个发布位置",flush=True)
    if args.date_model:
        model=joblib.load(args.date_model)
    else:
        model=fit(load_labels(args.labels), structured=True)
    dates=DateSelector(model)
    out.mkdir(parents=True)
    if not args.date_model:
        joblib.dump(model,out/"date_model.joblib",compress=3)
    keys=("输入","正文日期","日落推断","地点未决","日期未决","日落窗口删除")
    totals=Counter()
    with ExitStack() as stack:
        def csv_out(name,fields):
            handle=stack.enter_context((out/name).open("w",encoding="utf-8-sig",newline=""))
            writer=csv.writer(handle)
            writer.writerow(fields)
            return writer
        total_csv=csv_out("monthly_counts.csv",["输入文件","输出文件",*keys,"最终输出"])
        review=csv_out("review.csv",["输入文件","输入记录序号","微博正文","发布位置","发布时间","状态","依据","候选日期","确认日期","确认经度","确认纬度"])
        rejected=csv_out("sunset_window_removed.csv",["输入文件","输入记录序号","发布时间","日落时间","距日落分钟"])
        evidence=csv_out("date_evidence.csv",["输入文件","输入记录序号","晚霞出现日期","日期依据","正文日期片段","日落时间"])
        place_map=csv_out("place_coordinates.csv",["发布位置","输入行数","GeoNames ID","地名","经度","纬度","坐标精度"])
        for place,n in locations.most_common():
            point,precision=places.resolve(place)
            place_map.writerow([place,n,point.id if point else "",point.name if point else "",
                                point.lon if point else "",point.lat if point else "",precision])
        for path in paths:
            rel=path.relative_to(origin)
            target=rel.with_name(rel.name.split("_dedup_domestic_date_candidates")[0]+"_time_lat_lon.csv")
            destination=out/target
            destination.parent.mkdir(parents=True,exist_ok=True)
            counts=Counter()
            with path.open(encoding="utf-8-sig",newline="") as src,destination.open("w",encoding="utf-8-sig",newline="") as dest:
                rows=csv.DictReader(src,strict=True)
                writer=csv.DictWriter(dest,fieldnames=[*FIELDS,*rows.fieldnames])
                writer.writeheader()
                for n,row in enumerate(rows,1):
                    counts["输入"]+=1
                    body,location,time=(row[k] for k in ("微博正文","发布位置","发布时间"))
                    original=[rel.as_posix(),n,body,location,time]
                    point,precision=places.resolve(location)
                    if point is None:
                        counts["地点未决"]+=1
                        review.writerow([*original,"地点未决","无法确认发布位置坐标","","","",""])
                        continue
                    try:
                        published=datetime.strptime(time,"%Y-%m-%d %H:%M").replace(tzinfo=BEIJING)
                    except ValueError:
                        counts["日期未决"]+=1
                        review.writerow([*original,"日期未决","发布时间无法解析","","","",""])
                        continue
                    day,state,span=dates.choose(body,published.date())
                    sunset_text=""
                    window_date = day is not None and requires_publication_window(span)
                    if state=="无日期线索" or window_date:
                        try:
                            setting=local_sunset(point.lat,point.lon,published.date())
                        except ValueError:
                            counts["日期未决"]+=1
                            review.writerow([*original,"日期未决","无法计算日落","","","",""])
                            continue
                        sunset_text=setting.isoformat(timespec="seconds")
                        delta=setting-published
                        if not in_publication_window(published,setting):
                            if window_date:
                                counts["日期未决"]+=1
                                review.writerow([*original,"日期未决",
                                                 "当天日期词的发帖时间不在有效窗口｜"+span,
                                                 day.isoformat(),"","",""])
                            else:
                                counts["日落窗口删除"]+=1
                                rejected.writerow([rel.as_posix(),n,time,sunset_text,f"{delta.total_seconds()/60:.3f}"])
                            continue
                        if not window_date:
                            day=published.date()
                            state="日落推断"
                    if day is None:
                        counts["日期未决"]+=1
                        alternatives = {candidate.isoformat() for token in span.split(" / ") if token
                                        for candidate in parse_date(token,published.date(),body)[2]}
                        review.writerow([*original,"日期未决",state+("｜"+span if span else ""),
                                         " / ".join(sorted(alternatives)),"","",""])
                        continue
                    counts[state]+=1
                    writer.writerow({**row,"晚霞出现日期":day.isoformat(),"经度":point.lon,"纬度":point.lat})
                    evidence.writerow([rel.as_posix(),n,day.isoformat(),state,span,sunset_text])
            accepted=counts["正文日期"]+counts["日落推断"]
            assert counts["输入"]==sum(counts[k] for k in keys[1:])
            total_csv.writerow([rel.as_posix(),target.as_posix(),*[counts[k] for k in keys],accepted])
            totals.update(counts)
        total_csv.writerow(["合计","",*[totals[k] for k in keys],totals["正文日期"]+totals["日落推断"]])
    meta={"月度文件数":len(paths), **{k:totals[k] for k in keys},
          "最终输出": totals["正文日期"]+totals["日落推断"]}
    (out/"summary.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--labels",type=Path,default=PROJECT/"sunset_records/teacher/teacher_labels.csv")
    p.add_argument("--date-model",type=Path)
    p.add_argument("--gazetteers",type=Path,default=HERE/"data")
    p.add_argument("--months", nargs="+",help="试跑月份，例如 201501 202201 202609")
    export(p.parse_args())


if __name__=="__main__":
    main()
