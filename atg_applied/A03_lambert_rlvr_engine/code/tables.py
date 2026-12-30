"""Deterministic rendering: no transcribed table cells."""
def number(x):
    return f"{x:z.2f}"

def pct(x):
    return number(100*x)

def ci(pair):
    return "[%s, %s]"%tuple(map(pct,pair))

def pp_delta(x):
    return f"${100*x:+z.2f}$"

def render(d,extras,exact,r2):
    blocks={}
    def add(name,fmt,head,rows,caption,spacing=4):
        line=lambda row:" & ".join(map(str,row))+r" \\"
        blocks[name]="\n".join([r"\begin{center}\small",r"\setlength{\tabcolsep}{%spt}"%spacing,
            r"\begin{tabular}{@{}"+fmt+r"@{}}\toprule",line(head.split("|")),r"\midrule",
            *[(line(r) if r else r"\midrule") for r in rows],
            r"\bottomrule\end{tabular}",r"\par\smallskip\parbox{.98\linewidth}{\small\textbf{"+caption+"}}",r"\end{center}"])
    suite=d["suite1"]
    add("laws","lrrrrrr","Cell|$p/e/q$|$C$|$B_W$|$I^*$|$B$|$J$",
        [[k,"/".join(f"{r:g}" for r in a["rates"].values()),a["cap"],
        *[f"{a['J'][t]:.5f}" for t in ("lambert_B","ceiling","B","lower")]] for k,a in suite.items()],
        "Table 1. Unit prices. Discrete rates rounded from the lower endpoint.",5)
    for mode in ("fixed","matched"):
        rows=[]
        for cell,x in suite.items():
            if rows:rows.append(None)
            base=x[mode]["majority"]
            for j,(m,v) in enumerate(x[mode].items()):
                tag=cell if j==0 else ""
                if not v:
                    rows.append([tag,m,"--","--","--","--","--","--"])
                    continue
                rate=v["pass1"]
                l=[tag,v.get("rule",m),v["wins"],pct(rate),ci(v["ci"]),number(v["calls"]),number(v["cost"])]
                if mode=="fixed":
                    l+=[pp_delta(rate-base["pass1"])]
                else:
                    ok=base and max(abs(rate-.7),abs(base["pass1"]-.7),abs(rate-base["pass1"]))<=.03
                    l+=[number(base["calls"]/v["calls"])+"/"+number(base["cost"]/v["cost"]) if ok else "--"]
                rows.append(l)
        if mode=="fixed":
            add(mode,"llrrrrrr",r"Cell|Rule|Wins|Pass|95\%|Checks|Cost|$\Delta$",rows,
                "Table 2. Fixed cap. Pass in percent; difference from tuned majority in pp.")
        else:
            add(mode,"llrrrrrr",r"Cell|Family|Wins|Pass|95\%|Checks|Cost|Ratios",rows,
                "Table 3. Target mixtures. Ratios: eager majority / method for checks, then cost.",3)
    rows=[]
    for k,v in d["suite2"].items():
        if rows:rows.append(None)
        for j,(m,z) in enumerate(v["rules"].items()):
            r=z["full"]
            rows.append([k if j==0 else "",m,r["wins"],pct(r["pass1"]),ci(r["ci"]),
                 pct(z["early"]["pass1"]),pct(z["late"]["pass1"]),number(r["calls"]),number(r["cost"])])
    add("stress","llrrrrrrr",r"$\kappa$|Fit|Wins|Pass|95\%|First|Last|Checks|Cost",rows,
        "Table 4. Hard cell, repeated-bit stress. First and last quarters in percent.",3)
    panels=d["frontier"]
    rows=[]
    for name,x in panels.items():
        rows.append([name,*["%d/%d"%tuple(x["counts"][k]) for k in ("fit","calibrate","test")],
            x["zero"],f'{x["q"]:.3f}',f'{x["rho"]:.3f}',x["depth_fits"]])
    add("split","lrrrrrrr",r"Panel|Fit|Calibrate|Test|Zero|$q$|$\hat\rho$|Fits",rows,
        "Table 5. Problems/traces; zero-positive test pools; depth-specific fits.",4)
    rows=[]
    for name,x in d["replay"].items():
        if rows:rows.append(None)
        for j,(m,r) in enumerate(x["methods"].items()):
            if name.endswith("channel") and m not in ("BoN-1","binary-v1","channel-ref"): continue
            se=(r["ci"][1]-r["ci"][0])/3.92
            rows.append([name if j==0 else "",m,pct(r["pass1"]),pct(se),ci(r["ci"]),number(r["calls"]),number(r["cost"])])
    add("bootstrap","llrrrrr",r"Replay|Policy|Pass|SE|95\%|Checks|Cost",rows,
        "Table 6. Replacement replay. Problem-cluster SE in pp; checks and cost per request.",4)
    for kind in ("native","local"):
        a,b=[panels[k+"-"+kind] for k in ("math","code")]
        rows=[]
        for m,x in a["test"].items():
            line=[m.replace("%",r"\%")]
            for panel in (a,b):
                r=panel["test"][m]
                flags=("L" if panel["selected"]==m else "")+("P" if m in panel["pareto"] else "")
                line.extend([r["wins"],pct(r["pass1"]),r["checks"],number(r["ratio"]),flags or "-"])
            rows.append(line)
        add(kind,"lrrrrlrrrrl",r"Method|M|Pass|Checks|Fold|Tag|C|Pass|Checks|Fold|Tag",rows,
            "Table %s. %s pools. M and C are math and code wins. L: locked; P: Pareto."%
            (("7","Native") if kind=="native" else ("8","Proxy")),2.7)
    rows=[]
    for domain,x in extras.items():
        p=x["pairs"]
        rows.append([domain,*[x[t] for t in ("raw","pool","zero","locked","one")],"%d/%d"%(p["g"],p["l"]),
                     pp_delta(p["delta"]),pct(p["se"]),ci(p["ci"])])
    add("direct","lrrrrrrrrr",r"Pool|Raw|Pooled|Zero|Lock|One|$+/-$|$\Delta$|SE|95\%",rows,
        "Table 9. Same quarter prefixes. Paired differences: lock minus raw, in pp.",3)
    rows=[]
    for domain,x in extras.items():
        rows.append([domain,x["sizes"],x["checks"],*[number(a) for a in x["slopes"]],x["flat"],*x["changes"]])
    add("mechanism","lrrrrrrrrr",r"Pool|Traces|Calls|Min|Max|Flat|Raw|Zero|One|Pooled",rows,
        "Table 10. Fitted slope range and number flat; last four columns count winner changes from lock.",3)
    rows=[]
    for panel,x in panels.items():
        r=x["test"][x["selected"]]
        u=x["calibration"][x["selected"]]
        rows.append([panel,x["selected"].replace("%",r"\%"),u["wins"],number(u["ratio"]),
           r["fallbacks"],"%d/%d"%(r["gained"],r["lost"]),ci(r["delta_ci"])])
    add("lock","llrrrrr",r"Panel|Lock|Cal wins|Fold|Back|$+/-$|95\%",rows,
        "Table 11. Calibration wins and fold; test fallbacks and paired contrasts to full raw (pp).",3)
    for key in ("ordered","paired"):
        ctl=[]; pos=[]
        for world,group in d[key]["worlds"].items():
            for j,(m,r) in enumerate(group.items()):
                nm=world.replace("%",r"\%") if j==0 else ""
                if not r["events"]:
                    ctl.append([nm,m,r["paths"],r["calls"],r["watch"] if j else "--",r["false"],pct(r["upper95"])])
                else:
                    pos.append([nm,m,r["calls"],r["alarms"],r["early"],pct(r["early"]/r["events"]),
                        ci(exact(r["early"],r["events"])),"$%+g$"%r["median"]])
        if key=="ordered":
            add("controls","llrrrrr","World|Monitor|Paths|Calls|Watch|False|Upper",ctl,
                "Table 12. Ordered follow-up. Calls per look; one-sided upper limit in percent.",4)
        add(key,"llrrrrrr",r"World|Monitor|Calls|Alarm|Early|Rate|95\%|Lead",pos,
            "Table %s. %s Median lead in updates; early rate in percent."%
            (("13","Ordered.") if key=="ordered" else ("14","Two holdouts.")),3)
    rows=[]
    for m,r in d["suite3"]["stats"].items():
        rows.append([m,r["events"],r["alarms"],r["before"],r["pre_peak"],
           "--" if r["median_lead"] is None else "$%+g$"%r["median_lead"],r["false"]])
    add("history","lrrrrrr","Detector|Events|Alarm|Early|Pre-peak|Lead|False",rows,
        "Table 15. Earlier variable-clock simulation; separate controls and drift paths.",4)

    search=r2["search"]
    shortcut=r2["shortcut"]
    def width(pair,scale=1):
        return rf"${pair[0]*scale:+z.2f}\pm{pair[1]*scale:.2f}$"
    rows=[]
    for k,x in shortcut.items():
        rows.append([k,x["wins"],number(x["calls"]),number(x["cost"]),x["peak"],
                     number(x["cost"]-shortcut["online"]["cost"])])
    add("shortcut","lrrrrr","Policy|Wins|Checks|Cost|Max|Cost gap",rows,
        "Table 16. Original medium plans; last column relative to online, before audits.",6)
    rows=[]
    for cell,x in search["cells"].items():
        if rows: rows.append(None)
        for j,(m,tag) in enumerate([("liveD","D"),("pruned","Prune"),("walk","Walk"),
                ("sign","Sign"),("liveLR","LR"),("wideSign","Sign-2"),("liveWide","LR-2")]):
            z=x["rows"][m]
            rows.append([cell if not j else "",tag,"%s/%s"%(z["feasible"],z["hits"]),
                         pct(z["p"][0]),number(z["bits"][0]),number(z["cost"][0]),
                         width(z["dp"],100),width(z["dcost"])])
    add("replicate","llrrrrrr",r"Cell|Rule|F/T|Pass|Bits|Cost|$\Delta$ pp|$\Delta$ cost",rows,
        r"Table 17. Sixteen complete runs per cell. F/T: feasible tunes / test runs reaching 70\%. Paired differences from D with 95\% half-widths; same peak allowance, before audit price.",3)
    rows=[]
    from fractions import Fraction
    for cell,x in search["cells"].items():
        v=search["regret"][cell]
        gaps=[float(Fraction(z["regret"])) for z in v.values()]
        rows.append([cell,pct(float(Fraction(v["10"]["accuracy"]))),pct(gaps[-1]),
                     pct(max(gaps)),pct(float(Fraction(v["10"]["abstainRegret"])))])
    add("regret","lrrrr","Cell|Opt. 10|D gap 10|Max gap|No return gap 10",rows,
        "Table 18. Serial Bellman accuracy (percent) and regret (pp); maximum over caps 2--10.",6)
    rows=[]
    for key in ("liveW","liveB","frozenD","frozenW","frozenB","walk","abstain"):
        x=search["cells"]["medium"]["rows"]
        a=x[key]; b=x[key+"@liveD"]
        rows.append([key,width(a["dp"],100),width(a["dcost"]),width(b["dp"],100),width(b["dcost"])])
    add("boundary","lrrrr",r"Change|Tune pp|Tune cost|Same pp|Same cost",rows,
        r"Table 19. Medium relative to D. Retuned versus identical D cap draws; 95\% half-widths.",5)
    panels=r2["menus"]
    rows=[]
    for cell in search["cells"]:
        if rows: rows.append(None)
        for j,(key,name) in enumerate((("pruned","Old"),("plus2","Add 2"),("short","Short"),
                                      ("liveD","D"),("frozenD","Fixed D"),("sign","Sign"))):
            row=[cell if not j else "",name]
            for group in ("reuse","fresh"):
                z=panels[group]["cells"][cell]["rows"][key]
                row.extend([f'{z["feasible"]}/{z["hits"]}',pct(z["p"][0]),number(z["cost"][0])])
            rows.append(row)
    add("menus","llrrrrrr","Cell|Rule|Old F/T|Pass|Cost|New F/T|Pass|Cost",rows,
        r"Table 19a. Reused versus fresh streams (16 each). F/T as in Table 17. Pass in percent; cost before audits. Fixed D freezes the fit at the split.",4)
    rows=[]
    for cell in search["cells"]:
        for group,label in (("reuse","Reused"),("fresh","Fresh")):
            a=panels[group]["cells"][cell]["shortMinus"]
            rows.append([cell if group=="reuse" else "",label,width(a["liveD"]["dp"],100),
                         width(a["liveD"]["dcost"]),width(a["frozenD"]["dcost"]),
                         width(a["sign"]["dcost"]),a["liveD"]["cheaper"]])
    add("short","llrrrrr",r"Cell|Panel|Pass vs D|Cost vs D|vs Fixed D|vs Sign|Less",rows,
        r"Table 19b. Short minus comparator, with paired 95\% half-widths. Pass in pp. Costs exclude audits; Less counts streams cheaper than D.",3)
    rows=[]
    for k,z in r2["monitor"]["fresh"].items():
        a=z["rows"]["product"]
        b=z["rows"]["bounded"]
        c=z["rows"]["bet2"]
        def fmt(v):
            return "--" if v is None else "%g"%v
        rows.append([k,z["events"],z["watches"],a["alarms"],a["miss"],a["early"],
                     b["early"],c["early"],b["sameTime"],fmt(a["medianLead"]),
                     "--" if a["drawdown"] is None else number(a["drawdown"])])
    add("paths","lrrrrrrrrrr","World|E|W|A|M|P|H|S|Equal|Lead|Loss",rows,
        "Table 20. Each world has 256 paths. Events, watches, alarms, missed events; early counts (product, Hoeffding, single); P/H time agreement including joint censoring; product median lead and drawdown (pp).",4)
    rows=[]
    for k,z in r2["prefix"].items():
        if rows: rows.append(None)
        t=z["test"]
        for j,g in enumerate(("zero","fixed","raw","llr","hybrid")):
            key=z["chosen"][g]; x=t["rows"][key]
            def avg(f):
                return "%.1f"%(sum(x[f])/z["orderCount"])
            pair=z["contrast"][g]["observed"]
            eq=z["coupled"].get(g)
            rows.append([k if not j else "",key,avg("wins"),avg("mixedWins"),avg("checks"),
                        avg("exits"),ci(pair["ci"]),"--" if not eq else pp_delta(eq["delta"]["mean"])])
    add("decisions","llrrrrrr",r"Panel|Lock|Wins|Mixed|Checks|Exit|vs fixed|Coupled",rows,
        r"Table 21. Five-order means of counts. Problem-paired 95\% interval vs fixed; last column: gain over breadth-first at identical calls (pp). Exit counts include final contacts.",3)
    rows=[]
    for k,z in r2["prefix"].items():
        f=z["contrast"]["fullVsFirst"]
        t=z["test"]
        rows.append([k,t["n"],t["mixed"],z["constantMixed"],pp_delta(f["predicted"]),
                     pp_delta(f["observed"]["mean"]),"%.4f"%f["mse"],"%.4f"%f["zeroMse"]])
    add("forecast","lrrrrrrr","Panel|All|Mixed|Tied|Forecast|Actual|MSE|Zero",rows,
        "Table 22. Full raw versus first (pp). Tied: constant first scores in mixed pools. Squared loss in probability units versus predicting zero.",4)
    return blocks
