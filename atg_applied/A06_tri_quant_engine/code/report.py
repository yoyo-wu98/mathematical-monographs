"""Deterministic summaries of stored observations (not an inference rerun)."""
import hashlib
import math
from itertools import product
from pathlib import Path
import json
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("rtn", "smooth", "had", "lr", "rl", "joint", "aligned")
FMTS = ("mxfp4", "int4", "dyadic4")
LABELS = dict(zip(METHODS, ("RTN", "Smooth", "Had", "LR", "RL", "Joint", "Aligned")))


def read(name):
    return json.loads((ROOT/"evidence"/(name+".json")).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


PINS = {'model': {'config.json': '479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b', 'model.safetensors': '88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342', 'tokenizer.json': 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539', 'tokenizer_config.json': 'c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9'}, 'train': {'parquet': 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7', 'tokens': 'aad038bf4841e8e29dc9d986eb01fe058988b0bd72f1c1cd0b317c05cba76d44', 'count': 256}, 'test': {'parquet': '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91', 'tokens': '0e32f81f492e624a4012ec536e109ec91e856b74334976fdb8c7a5920fc1f423', 'count': 1024}}


def valid_shift(x,attention,active):
    require(isinstance(x,list) and len(x)==3 and all(type(t) in (float,int) and
            t*8 in range(-4,4) for t in x) and (attention or x[2]==0)
            and (active or not any(x)), "shift lattice / inactive policy")


def real_summary(r, clean):
    require(set(r)==set(("model train test overlap32 trace_s windows length prefix base_nll "
                       "base_ppl comm rows").split()),"real schema")
    require(all(r[k]==v for k,v in PINS.items()),"pinned model, parquet and token hashes")
    require(0<r["trace_s"]<math.inf and all(len(a)==2 and all(0<=t<=2 for t in a)
            for a in r["comm"]) and all(len(a)==3 and all(0<=t<1e-4 for t in a)
            for a in clean),"probe schema")

    require((r["train"]["count"], r["test"]["count"], r["overlap32"],
            r["windows"], r["length"], r["prefix"]) == (256, 1024, 0, 8, 128, 32), "split")
    for k in ("parquet", "tokens"):
        require(r["train"][k] != r["test"][k] and len(r["test"][k]) == 64, "hash")
    require(len(r["comm"]) == len(clean) == 24 and max(map(max, clean)) < 1e-4, "calibration")
    require(len(r["base_nll"]) == 8 and math.isclose(math.exp(st.mean(r["base_nll"])),
                                                      r["base_ppl"], rel_tol=1e-10), "base")
    raw = {(x["format"], x["method"]): x for x in r["rows"]}
    require(len(raw) == len(r["rows"]) == 21 and set(raw) == set(product(FMTS, METHODS)), "rows")
    result = {}
    for (f, m), row in raw.items():
        require(set(row)==set("method format errors layer_s shifts nll ppl fit_s".split()),
                "policy schema")
        for i,shift in enumerate(row["shifts"]):
            valid_shift(shift,i%2==0,m=="aligned")
        require(all(len(a)==3 and all(len(b)==2 for b in a) for a in row["errors"])
                and all(0<=x<math.inf for x in row["nll"]+r["base_nll"]),"raw rows")
        require(len(row["errors"]) == len(row["layer_s"]) == 24 and
                len(row["shifts"]) == 48 and len(row["nll"]) == 8, "denominators")
        require(all(0 <= x < math.inf for layer in row["errors"] for pair in layer for x in pair)
                and all(t > 0 for t in row["layer_s"]), "observations")
        require(math.isclose(sum(row["layer_s"]), row["fit_s"], rel_tol=1e-10) and
                math.isclose(math.exp(st.mean(row["nll"])), row["ppl"], rel_tol=1e-10), "aggregate")
        errors = [st.mean(x[k][j] for x in row["errors"]) for k in range(3) for j in range(2)]
        result[f+"."+m] = [*errors, row["fit_s"], row["ppl"]]
    contrasts = {}
    for f in FMTS:
        a = raw[f, "aligned"]
        for m in METHODS[:-1]:
            b = raw[f, m]
            diff = [x-y for x, y in zip(a["nll"], b["nll"])]
            tail = sum(abs(sum(x*s for x, s in zip(diff, v))) >= abs(sum(diff))-1e-12
                       for v in product((-1, 1), repeat=8))
            contrasts[f+"."+m] = [st.mean(diff), sum(x < 0 for x in diff), tail/256]
    diagnostics = {}
    for j, name in enumerate(("att", "mlp")):
        c = [x[j] for x in r["comm"]]
        ds = []
        for f in FMTS:
            d = [x[j][1]-y[j][1] for x, y in zip(raw[f, "aligned"]["errors"], raw[f, "lr"]["errors"])]
            ds += [st.correlation(c, d), sum(x < 0 for x in d)]
        diagnostics[name] = [min(c), st.median(c), max(c), *ds]
    ordered=[r["base_nll"]]+[raw[f,m]["nll"] for f,m in product(FMTS,METHODS)]
    return dict(historical_order=hashlib.sha256(json.dumps(ordered).encode()).hexdigest(),
                real=result, contrasts=contrasts, comm=diagnostics,
                clean=list(map(max, zip(*clean))), base=r["base_ppl"], trace=r["trace_s"])


def summary():
    data = real_summary(read("real"), read("clean"))
    controls = read("controlled")
    s = controls["sweep"]
    require(abs(s["joint"]["theory"]-15025/27) < 1e-7, "floor")
    for k in ("lr", "rl"):
        require(1.2507 < s[k]["theory"]/s["joint"]["theory"] < 1.2508, "one pass")
    h = controls["headers"]
    require([v["bits"] for v in h] == [22, 29, 36] and [v["total"] for v in h] == [1, 2, 3],
            "finite code")
    for v in [*s.values(), *h]:
        require(abs(v["empirical"]-v["theory"]) < 6*v["se"], "simulation discrepancy")
    trials = controls["trials"]
    require([a["seed"] for a in trials] == list(range(4100, 4116)), "seed census")
    comparisons = {}
    for key in ("risk", "dither", *FMTS):
        for kind in (("chain", "gated") if key in FMTS else ("",)):
            rows = [t[key][kind] if kind else t[key] for t in trials]
            target = "aligned" if kind == "gated" else "joint"
            wins = sum(all(y[target] < y[k] for k in ("lr", "rl", "had")) for y in rows)
            comparisons[key+kind] = dict(means={k: st.mean(y[k] for y in rows) for k in rows[0]},
                                         wins=wins)
    data.update(control=comparisons, sweep=s, headers=h)
    return data


def fragment(data, key):
    rows = []
    def add(fields):
        rows.append(" & ".join(fields)+r" \\")
    if key in FMTS:
        for m in METHODS:
            *e, seconds, ppl = data["real"][key+"."+m]
            add([LABELS[m], *[f"{x:.4g}" for x in e], f"{seconds:.1f}", f"{ppl:.2f}"])
    if key == "paired":
        for m in METHODS[:-1]:
            fields = [LABELS[m]]
            for f in FMTS:
                d, n, p = data["contrasts"][f+"."+m]
                fields += [f"{d:+.3f}", str(n), f"{p:.3f}"]
            add(fields)
    if key == "comm":
        for name, v in data["comm"].items():
            add([name, *[f"{x:.3f}" if type(x) == float else str(x) for x in v]])
    if key == "sweep":
        for m, v in data["sweep"].items():
            add(["Original" if m=="rtn" else LABELS[m], *[f"{v[k]:.3f}" for k in ("theory", "empirical", "se")]])
    if key == "header":
        for r in data["headers"]:
            add([str(r["total"]), str(r["bits"]), *[f"{r[k]:.6f}" for k in ("theory", "empirical", "se")]])
    if key in ("chain", "gated"):
        for name, r in data["control"].items():
            if name.endswith(key) or (key == "chain" and name in ("risk", "dither")):
                fields = [name.replace(key, "").upper()]
                fields += [f"{r['means'][m]:.5g}" for m in METHODS if m in r["means"]]
                add(fields+[str(r["wins"])])
    require(rows, key)
    return "\n".join(rows)


if __name__ == "__main__":
    x = summary()
    for k in (*FMTS, "paired", "comm", "sweep", "header", "chain", "gated"):
        print(k, fragment(x, k), sep="\n")
