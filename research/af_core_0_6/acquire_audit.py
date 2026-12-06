#!/usr/bin/env python3
"""AF-Core 0.6 data acquisition and audit. No clipping, filling or interpolation.
Run with the thesis repository checked out at the pinned commit, or specify --repo.
The normalized research data remain local; audit/ contains only diagnostics.
"""
import argparse, csv, datetime as dt, hashlib, io, json, math, pathlib, re, statistics, urllib.request, zipfile
from collections import Counter

THESIS_COMMIT = "8912ccb0db318214854ada88dbe51206d1d4ba75"
MIRROR_COMMIT = "55ca7fdae3cd7c43d14d579d7be95f5fe1de745f"
MIRROR_BLOB = "9246f09bdff9a94ab9a147f3902c9ca531da33e8"
MIRROR = "https://raw.githubusercontent.com/kendrickwinata1/qf623-portfolio-management/" + MIRROR_COMMIT + "/10_Industry_Portfolios_Daily.csv"
OFFICIAL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip"
START, END = "2006-11-20", "2012-11-20"
COLS = ["NoDur","Durbl","Manuf","Enrgy","HiTec","Telcm","Shops","Hlth","Utils","Other"]

def blobhash(b):
    return hashlib.sha1(("blob %d\0" % len(b)).encode()+b).hexdigest()
def sha(b): return hashlib.sha256(b).hexdigest()
def fetch(url):
    req=urllib.request.Request(url,headers={"User-Agent":"AF-Core-Research/0.6"})
    with urllib.request.urlopen(req,timeout=90) as f:
        return f.read()
def iso(s):
    return dt.date.fromisoformat(s).isoformat()
def n(v):
    try: return float(v)
    except (ValueError,TypeError): return math.nan
def csvout(p,rows,fields=None):
    rows=list(rows)
    if not rows and fields is None: return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader(); w.writerows(rows)
def jout(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def french(b, tag, out, audit):
    s=b.decode("utf-8-sig",errors="strict")
    # Disambiguate value/equal weighting by explicit section heading, not row count.
    mode=None; blocks={"value_weighted":[],"equal_weighted":[]}; headers=set()
    for row in csv.reader(io.StringIO(s)):
        if not row: continue
        first=row[0].strip(); heading=first.lower()
        if "average value weighted returns" in heading and "daily" in heading:
            mode="value_weighted"; continue
        if "average equal weighted returns" in heading and "daily" in heading:
            mode="equal_weighted"; continue
        if mode and [x.strip() for x in row[1:]]==COLS:
            headers.add(mode); continue
        if not re.fullmatch(r"\d{8}",first): continue
        if mode is None or len(row)!=11:
            raise ValueError("Ambiguous/invalid French daily row: "+str(row[:2]))
        d=dt.datetime.strptime(first,"%Y%m%d").date().isoformat()
        vs=[n(x.strip()) for x in row[1:]]
        blocks[mode].append((d,vs))
    if headers!=set(blocks) or not all(blocks.values()):
        raise ValueError("Missing explicit daily section or sector header")
    result={}
    for mode,rs in blocks.items():
        dates=[d for d,_ in rs]; missing=0; invalid=0; modern=0; modern_missing=0
        lo,hi=math.inf,-math.inf; weekends=0; modern_weekends=0
        clean=[]
        for d,vs in rs:
            bad=sum(not math.isfinite(v) or v in (-99.99,-999) for v in vs)
            missing+=bad; modern+=d>="1963-01-01"
            modern_missing+=bad if d>="1963-01-01" else 0
            wd=dt.date.fromisoformat(d).weekday()
            weekends+=wd>=5; modern_weekends+=(d>="1963-01-01" and wd>=5)
            valid=[v for v in vs if math.isfinite(v) and v not in (-99.99,-999)]
            invalid+=sum(v< -100 for v in valid)
            if valid: lo=min(lo,*valid); hi=max(hi,*valid)
            clean.append(dict(Date=d,**{k:("" if not math.isfinite(v) or v in (-99.99,-999) else v/100) for k,v in zip(COLS,vs)}))
        stats=dict(n=len(rs),first=dates[0],last=dates[-1],duplicates=len(dates)-len(set(dates)),
                   nonincreasing=sum(y<=x for x,y in zip(dates,dates[1:])),missing=missing,invalid_below_minus_100pct=invalid,
                   min_percent=lo,max_percent=hi,weekend=weekends,modern_n=modern,
                   modern_missing=modern_missing,modern_weekend=modern_weekends)
        result[mode]=stats
        if stats["duplicates"] or stats["nonincreasing"] or invalid: raise ValueError(str(stats))
        csvout(out/(tag+"_"+mode+"_decimal.csv"),clean)
    if [d for d,_ in blocks["value_weighted"]]!=[d for d,_ in blocks["equal_weighted"]]:
        raise ValueError("Value/equal-weighted calendars differ")
    result["sha256"]=sha(b);result["git_blob_sha1"]=blobhash(b)
    jout(audit/(tag+"_audit.json"),result)
    return result,blocks

def legacy(root,out,audit):
    raw=root/"legacy-cpp/executable/data/ftse-original"
    h4=json.loads((root/"python_refactor/experiments/results/h4-eda/asset_universe_87.json").read_text())
    keep=set(h4["kept_assets"])
    paths=sorted(raw.glob("table (*.csv"),key=lambda p:int(re.search(r"\((\d+)\)",p.name)[1]))
    if len(paths)!=98 or len(keep)!=87: raise ValueError("Unexpected universe")
    reports=[]; flags=[]; avail={}; px={}; vols={}
    for p in paths:
        b=p.read_bytes()
        rs=list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
        expected={"Date","Open","High","Low","Close","Volume","Adj Close"}
        if not rs or set(rs[0])!=expected: raise ValueError(p.name+" schema")
        good=[]; malformed=0
        for row in rs:
            try: d=iso(row["Date"])
            except Exception: malformed+=1; continue
            if START<=d<=END: good.append((d,*[n(row[k]) for k in ["Open","High","Low","Close","Volume","Adj Close"]]))
        seen=Counter(x[0] for x in good); order_bad=sum(y[0]>=x[0] for x,y in zip(good,good[1:]))
        good.sort(key=lambda x:x[0]); dates=[x[0] for x in good]
        if not dates: raise ValueError("Empty thesis window")
        summary=dict(file=p.name,git_blob_sha1=blobhash(b),sha256=sha(b),raw_rows=len(rs),window_rows=len(good),first=dates[0],last=dates[-1],
                     malformed_dates=malformed,non_descending_pairs=order_bad,duplicate_dates=len(dates)-len(seen),
                     invalid_close=0,invalid_adj_close=0,invalid_volume=0,zero_volume=0,ohlc_inconsistent=0,weekends=0,
                     close_diff_adj=0,stale_adj=0,extreme_adj_gt50pct=0,extreme_close_gt50pct=0,max_abs_adj_return=0.0,max_abs_adj_date="",
                     max_abs_close_return=0.0,adjustment_factor_jump_gt10pct=0,gap_gt5_days=0,h4_keep=p.name in keep)
        for i,(d,o,h,l,c,v,a) in enumerate(good):
            summary["invalid_close"]+=not math.isfinite(c) or c<=0
            summary["invalid_adj_close"]+=not math.isfinite(a) or a<=0
            summary["invalid_volume"]+=not math.isfinite(v) or v<0
            summary["zero_volume"]+=v==0
            summary["ohlc_inconsistent"]+=not all(math.isfinite(x) for x in (o,h,l,c)) or l>min(o,c,h)+0.005 or h<max(o,c,l)-0.005 or min(o,h,l,c)<0
            summary["weekends"]+=dt.date.fromisoformat(d).weekday()>=5
            summary["close_diff_adj"]+=c!=a
            if not i: continue
            prev=good[i-1]; cp,ap=prev[4],prev[6]
            summary["gap_gt5_days"]+=(dt.date.fromisoformat(d)-dt.date.fromisoformat(prev[0])).days>5
            if all(math.isfinite(x) and x>0 for x in (a,ap)):
                ra=a/ap-1
                summary["stale_adj"]+=a==ap
                if abs(ra)>summary["max_abs_adj_return"]: summary["max_abs_adj_return"]=abs(ra);summary["max_abs_adj_date"]=d
                if abs(ra)>.5:
                    summary["extreme_adj_gt50pct"]+=1
                    flags.append(dict(file=p.name,date=d,kind="adjusted_return_gt_50pct",value=ra,current=a,previous=ap,h4_keep=p.name in keep))
            if all(math.isfinite(x) and x>0 for x in (c,cp)):
                rc=c/cp-1
                summary["max_abs_close_return"]=max(summary["max_abs_close_return"],abs(rc))
                summary["extreme_close_gt50pct"]+=abs(rc)>.5
                if all(math.isfinite(x) and x>0 for x in (a,ap)):
                    f=(a/c)/(ap/cp)-1
                    if abs(f)>.1:
                        summary["adjustment_factor_jump_gt10pct"]+=1
                        flags.append(dict(file=p.name,date=d,kind="adjustment_factor_jump_gt_10pct",value=f,current=a/c,previous=ap/cp,h4_keep=p.name in keep))
        reports.append(summary); avail[p.name]=set(dates)
        # Do not resolve duplicate dates by keeping a row. Quarantine duplicates.
        px[p.name]={x[0]:x[6] for x in good if seen[x[0]]==1 and math.isfinite(x[6]) and x[6]>0}
        vols[p.name]={x[0]:x[5] for x in good if seen[x[0]]==1}
    # Actual market calendar, not per-asset union or weekdays.
    cal_status="unavailable"
    try:
        import exchange_calendars as xc
        cal=[str(d.date()) for d in xc.get_calendar("XLON",start=START,end=END).sessions_in_range(START,END)]
        cal_status="XLON exchange_calendars "+str(xc.__version__)
    except ImportError:
        cal=sorted(d for d in set.union(*(avail[x] for x in keep)) if sum(d in avail[x] for x in keep)>=70)
        cal_status="majority_70_of_87_PROXY_not_exchange_calendar"
    calset=set(cal); union=set.union(*(avail[x] for x in keep)); inter=set.intersection(*(avail[x] for x in keep))
    for r in reports:
        asset=r["file"];r["missing_calendar_dates"]=len(calset-avail[asset]);r["off_calendar_dates"]=len(avail[asset]-calset)
        r["valid_adjusted_calendar_dates"]=len(calset&set(px[asset]))
    csvout(audit/"legacy_asset_audit.csv",reports)
    csvout(audit/"legacy_flags.csv",flags,["file","date","kind","value","current","previous","h4_keep"])
    csvout(audit/"legacy_calendar_audit.csv",[dict(date=d,calendar=d in calset,available_h4=sum(d in avail[x] for x in keep),valid_adj_h4=sum(d in px[x] for x in keep),positive_volume_h4=sum(vols[x].get(d,0)>0 for x in keep)) for d in sorted(union|calset)])
    keys=sorted(keep,key=lambda s:int(re.search(r"\((\d+)\)",s)[1]))
    # Calendar-aligned raw adjusted prices and returns with missing values intact.
    csvout(out/"legacy_h4_adjusted_prices_unapproved.csv",[dict(Date=d,**{k:px[k].get(d,"") for k in keys}) for d in cal])
    for lag in [1,50]:
        csvout(out/("legacy_h4_return_%d_unapproved.csv"%lag),[dict(Date=d,**{k:(px[k][d]/px[k][cal[i-lag]]-1 if i>=lag and d in px[k] and cal[i-lag] in px[k] else "") for k in keys}) for i,d in enumerate(cal)])
    sums={}
    for label,rr in [("all",reports),("h4",[r for r in reports if r["h4_keep"]])]:
        ss=dict(files=len(rr))
        for key in ("window_rows","invalid_close","invalid_adj_close","invalid_volume","zero_volume","ohlc_inconsistent","weekends","close_diff_adj","duplicate_dates","extreme_adj_gt50pct","extreme_close_gt50pct","adjustment_factor_jump_gt10pct","missing_calendar_dates","off_calendar_dates","gap_gt5_days"):
            ss[key]=sum(r[key] for r in rr)
        ss["files_with_invalid_adj"]=sum(r["invalid_adj_close"]>0 for r in rr)
        ss["files_with_extreme_adj"]=sum(r["extreme_adj_gt50pct"]>0 for r in rr)
        ss["max_abs_adj_return"]=max(r["max_abs_adj_return"] for r in rr)
        sums[label]=ss
    result=dict(commit=THESIS_COMMIT,window=[START,END],calendar_source=cal_status,calendar_days=len(cal),union_h4=len(union),intersection_h4=len(inter),all_h4_valid_adjusted_days=sum(all(d in px[k] for k in keep) for d in cal),groups=sums,h4_excluded=sorted(set(p.name for p in paths)-keep),approved_for_backtest=False,reason="Ticker/ISIN, historical membership, corporate action and trading calendar verification still required; H4 survival filter is retrospective.")
    jout(audit/"legacy_summary.json",result)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--repo",type=pathlib.Path,default=pathlib.Path("."));ap.add_argument("--output",type=pathlib.Path,default=pathlib.Path("af06_output"))
    ap.add_argument("--mirror-file",type=pathlib.Path);ap.add_argument("--try-official",action="store_true");ap.add_argument("--skip-legacy",action="store_true")
    args=ap.parse_args(); out=args.output; audit=out/"audit"; local=out/"local_data";audit.mkdir(parents=True,exist_ok=True);local.mkdir(parents=True,exist_ok=True)
    if not args.skip_legacy: print(json.dumps(legacy(args.repo,local,audit),indent=2))
    # Fixed historical snapshot, independent of official updates.
    b=args.mirror_file.read_bytes() if args.mirror_file else fetch(MIRROR)
    if blobhash(b)!=MIRROR_BLOB: raise ValueError("Mirror Git blob hash mismatch")
    (local/"10_Industry_Portfolios_Daily_202402.csv").write_bytes(b)
    stats,blocks=french(b,"french_202402",local,audit)
    manifest={"mirror_url":MIRROR,"mirror_commit":MIRROR_COMMIT,"mirror_blob":MIRROR_BLOB,"mirror_sha256":sha(b),"official_url":OFFICIAL,"selected":"french_202402_value_weighted_decimal.csv","units":"simple returns, decimal; never divide by 100 twice","official_status":"not requested"}
    if args.try_official:
        try:
            z=fetch(OFFICIAL);(local/"official_raw.zip").write_bytes(z)
            with zipfile.ZipFile(io.BytesIO(z)) as f:
                names=[x for x in f.namelist() if x.lower().endswith(".csv")]
                if len(names)!=1: raise ValueError("Unexpected official zip contents")
                raw=f.read(names[0])
            st,bl=french(raw,"french_official_separate",local,audit)
            manifest.update(official_status="retrieved",official_zip_sha256=sha(z),official_csv_sha256=sha(raw))
            # Compare immutable snapshot and official latest over matched dates, no splice.
            a=dict(blocks["value_weighted"]);b2=dict(bl["value_weighted"]); ds=sorted(a.keys()&b2.keys())
            dif=[abs(x-y) for d in ds for x,y in zip(a[d],b2[d]) if math.isfinite(x) and math.isfinite(y) and x not in(-99.99,-999) and y not in(-99.99,-999)]
            manifest["official_overlap"]={"days":len(ds),"cells":len(dif),"changed":sum(x>1e-9 for x in dif),"mean_abs_percent_points":sum(dif)/len(dif) if dif else None,"max_abs_percent_points":max(dif) if dif else None}
        except Exception as e: manifest["official_status"]="failed: "+str(e)
    jout(audit/"source_manifest.json",manifest);print(json.dumps(manifest,indent=2));print(json.dumps(stats,indent=2))

if __name__=="__main__": main()
