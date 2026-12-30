#!/usr/bin/env python3
"""Audit the standalone PDF and replay finite witnesses with exact arithmetic."""
import re
import subprocess
import sys
import argparse
import json
import os
import platform
import tempfile
import unicodedata
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
from math import prod
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent
STEM = "paper5_five_crown_foundations"
TEX,PDF,LOG = (STEM+x for x in (".tex",".pdf",".log"))
CODE,REPORT,MANIFEST = "verify_paper5.py","verify_paper5.txt","certificate_manifest.json"
THREADS = "OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS".split()
ENVIRONMENT = {**dict.fromkeys(THREADS,"1"), "CUDA_VISIBLE_DEVICES":"","PYTHONDONTWRITEBYTECODE":"1",
               "SOURCE_DATE_EPOCH":"1704067200","TZ":"UTC"}
TEXCMD = ["tectonic","--only-cached","--keep-logs","-Z","deterministic-mode",TEX]
HALF = Q(1, 2)
results = []


def compact(s):
    s = unicodedata.normalize("NFKC", s).replace("−", "-")
    return re.sub(r"\s+", "", s)


def check_keys(source):
    marks = ["BEGIN_CUSTOM_MACROS", "END_CUSTOM_MACROS",
             "BEGIN_BODY", "END_BODY", "BEGIN_BIB", "END_BIB"]
    assert re.findall(r"^% === (\w+) ===$", source, re.M) == marks
    for seam in (r"\maketitle" + "\n% === BEGIN_BODY ===\n" + r"\section",
                 "% === END_BODY ===\n" + r"\begin{thebibliography}{99}" + "\n% === BEGIN_BIB ===",
                 "% === END_BIB ===\n" + r"\end{thebibliography}"):
        assert source.count(seam) == 1, seam
    custom = source.split("% === BEGIN_CUSTOM_MACROS ===")[1].split("% === END_CUSTOM_MACROS ===")[0]
    assert re.findall(r"\\newcommand\{\\(\w+)\}", custom) == ["pVim", "pVCF"]
    body = source.split("% === BEGIN_BODY ===")[1].split("% === END_BODY ===")[0]
    assert len(re.findall(r"^\\section\{", body, re.M)) == 6
    assert not re.search(r"\\(?:input|include|thanks|appendix|chapter|nocite)\b", source)
    assert not re.search(r"\\(?:newcommand|renewcommand|def)\b", body)

    # Ignore comments, including would-be references in commented-out paragraphs.
    live = re.sub(r"(?<!\\)%[^\n]*", "", source)
    keys = {}
    for op in ("label", "bibitem", "cite", "ref", "eqref", "pageref", "autoref"):
        command = rf"\\{op}\b"
        args = re.findall(command + r"\*?\s*(?:\[[^\]]*\]\s*)*\{([^{}]+)\}", live)
        assert len(args) == len(re.findall(command, live)), ("unparsed command", op)
        keys[op] = [k.strip() for arg in args for k in arg.split(",")]
        for key in keys[op]:
            assert re.fullmatch(r"p5:[A-Za-z0-9:.-]+", key), (op, key)
    labels, bib = set(keys["label"]), set(keys["bibitem"])
    assert not labels & bib
    refs = set().union(*(keys[op] for op in ("ref", "eqref", "pageref", "autoref")))
    for op, defined, used in (("label", labels, refs), ("bibitem", bib, set(keys["cite"]))):
        assert len(defined) == len(keys[op]) > 0, ("duplicate or empty", op)
        assert defined == used, (op, "unused", sorted(defined-used), "undefined", sorted(used-defined))
    assert {"p5:finepaper", "p5:chsh"} <= bib
    assert {"p5:" + k for k in ("residual", "joint", "range", "cost", "design",
                                "flag", "box", "price")} <= labels
    results.append(f"6/6 omnibus markers PASS; pV macros; p5: keys; {len(labels)} labels, {len(bib)} bibitems; "
                   "unused labels=0; unused bibitems=0; duplicate/undefined keys=0")

    # Check the numbered statements separately from citations in the surrounding prose.
    statements = re.findall(r"\\begin\{(theorem|lemma|proposition|corollary)\}(.*?)\\end\{\1\}",
                            live, re.S)
    imports = {"p5:residual", "p5:blackinput", "p5:rockinput", "p5:cyclic"}
    found = set()
    for kind, block in statements:
        label = re.search(r"\\label\{([^}]+)\}", block)[1]
        if block.lstrip().startswith("[Imported:"):
            assert kind == "theorem" and r"\cite" in block, label
            found.add(label)
    assert found == imports, ("formal imports", found)
    assert len(statements) == 18 and live.count(r"\begin{proof}") == 14
    price, = (block for kind, block in statements
              if kind == "corollary" and r"\label{p5:price}" in block)
    assert r"h\ge3" in compact(price) and re.search(r"\bodd\b", price), "odd h>=3 in p5:price"
    results.append("4 formal imports (residual, blackinput, rockinput, cyclic); "
                   "14 proofs; p5:price restricted to odd h>=3 PASS")


# Number and delimiters are independent of the theorem heading in the source.
# Short semantic anchors give legible errors; the release pins below additionally
# cover every byte of every statement, including quantifiers and all constants.
NUM = dict(zip("residual blackinput joint range cost rockinput design fibre face contract width four cross cyclic flag price bits box".split(),
               "2.1 2.2 2.3 2.4 2.5 2.6 2.7 3.1 3.2 3.3 3.4 3.5 3.6 4.1 4.2 4.3 4.4 5.1".split(), strict=True))
ENDS = {"residual": "Toseethereductiondirectly", "blackinput": "Theorem2.2orders",
        "rockinput": "ForfiniteCthedesignproblem", "cyclic": "HereS=max"}
ENV = re.compile(r"\\begin\{(theorem|lemma|proposition|corollary)\}\[([^\]]+)\]"
                 r"\\label\{p5:([a-z]+)\}(.*?)\\end\{\1\}", re.S)
ANCHORS = {
    "residual": [(r"\E_\nu q=p", "Eνq=p")],
    "blackinput": [("stochastic garbling", "stochasticgarbling")],
    "joint": [("every finite posterior law of mean", "everyfiniteposteriorlawofmean"),
              (r"R_Z+B_Z=ZK(p)Z^\top", "RZ+BZ=ZK(p)Z⊤"), ("(ZW_A,ZH_A)", "(ZWA,ZHA)")],
    "range": [(r"\pVim R_Z\subseteq U", "imRZ⊆U")],
    "cost": ["n+c(W)-1", "2n-2", ("q^i=(e_0+e_i)/2", "qi=(e0+ei)/2"), "three atoms"],
    "rockinput": [("admit separation", "admitseparation")],
    "design": ["n+d(d+1)/2-1", (r"\tr H=1", "trH=1"),
               (r"a^\top q\ge\tr(HM(q))", "a⊤q≥tr(HM(q))"),
               ("2p_0/(n-1)", "2p0/(n-1)"), ("w=p_0/(2(n-1))", "w=p0/(2(n-1))"),
               "1/(4(n-1))", ("a=e_0/(2(n-1))", "a=e0/(2(n-1))")],
    "fibre": [(r"f(q)=a^\top q+\langle G,M(q)\rangle", "f(q)=a⊤q+⟨G,M(q)⟩"),
              (r"q\in A_{p,R}", "q∈Ap,R"), ("a_s=f(e_s)", "as=f(es)"), "n+d(d+1)/2+1"],
    "face": [(r"\Pi X=X-PXP", "ΠX=X-PXP"),
             (r"f(q)=a^\top q+\langle G,\Pi M(q)\rangle", "f(q)=a⊤q+⟨G,ΠM(q)⟩"),
             (r"f(q)=a^\top q+\langle G,M(q)\rangle", "f(q)=a⊤q+⟨G,M(q)⟩"),
             ("every} relative interior", "everyrelativeinterior")],
    "contract": [(r"\gamma>\rho_\sigma", "γ>ρσ"),
                 (r"\lambda_*>\min\{\rho_{-1},\rho_1\}", "λ∗>min{ρ-1,ρ1}"),
                 (r"a^\top p-\gamma\tr G","a⊤p-γtrG")],
    "width": [(r"W(\delta)=\min_{G=G^\top}", "W(δ)=minG=G⊤"), (r"F-\langle G,R\rangle", "F-⟨G,R⟩")],
    "four": [("f(q)=(3q_2-2)_+","f(q)=(3q2-2)+"),
             (r"u/4+3\delta/4","u/4+3δ/4"), "u/2-3(1-u)/8",
             (r"\lambda_*=\min\{4u/9,(1-u)/2\}", "λ∗=min{4u/9,(1-u)/2}"),
             (r"I(\gamma)=[0,\min\{u/2-3\gamma/4,u-9\gamma/4\}]","I(γ)=[0,min{u/2-3γ/4,u-9γ/4}]"),
             (r"9/17<u\le3/5","9/17<u≤3/5"), "p=(3,3,2,2)/10",
             (r"\lambda_*=1/5","λ∗=1/5"), "I(0)=[0,3/10]", "I(1/5)=[0,3/20]",
             "(3,0,9,0,8,0,0)/20", "(0,9,0,3,8,0,0)/20", (r"R_*=\diag(J,J)/10","R∗=diag(J,J)/10"),
             "a=(0,0,1/2,1/2)", "1/10", "2/15"],
    "cross": [("p=(1,1,1,1)/4", "p=(1,1,1,1)/4"), ("M_{12}(q)", "M12(q)"),
              (r"\lambda_*=1/4", "λ∗=1/4"),
              (r"F^2\le (1-\gamma)(1/4-\gamma)", "F2≤(1-γ)(1/4-γ)"),
              (r"\Pi M=M-PMP", "ΠM=M-PMP"), "(I-P)M(I-P)", "rank four", "rank three",
              "No finite affine dual", (r"\tr R+2R_{12}", "trR+2R12"), "[1,5/2]"],
    "cyclic": [(r"0\le v\le1","0≤v≤1"), ("(S-m+2)_+/4","(S-m+2)+/4"), ("(S-m+2)_+/2","(S-m+2)+/2")],
    "flag": [(r"1\le h\le m","1≤h≤m"), ("(hx-h+1)_+","(hx-h+1)+"),
             ("tK_1(y)-(h-1)(1-t)K_0(y)", "tK1(y)-(h-1)(1-t)K0(y)"),
             (r"\Phi_K(t)/m","ΦK(t)/m"), ("(h-1)(1-T_Y)","(h-1)(1-TY)")],
    "price": [(r"h\ge3","h≥3"), "odd", (r"r_{\max}=t(1-t)-(t-a)(b-t)","rmax=t(1-t)-(t-a)(b-t)"),
              "y=(h-1)(1-x)", (r"r\E_\eta\frac1{1-X}\le t","rEη11-X≤t"),
              (r"r\E_\eta\frac1X\le1-t","rEη1X≤1-t"), "three flag values"],
    "bits": ["h=3","t=1/2","r=1/6","0,1/3,2/3,1","[0,1/4]","(1/4,0,3/4,0)","(0,3/4,0,1/4)",
             "0,3/5,4/5,1","(2/9,25/36,0,1/12)","t-5r/2","2/9","1/5","1/12"],
    "box": ["[0,1]", (r"\ell\le\Pr(E\mid U,V)\le u","ℓ≤Pr(E|U,V)≤u"),
            (r"t_-&=\max\{\ell L,m-u(1-L)\}", "t-=max{ℓL,m-u(1-L)}"),
            (r"t_+&=\min\{uH,m-\ell(1-H)\}", "t+=min{uH,m-ℓ(1-H)}"), "1/2>1/4"]
}


def digest(b):
    return sha256(b).hexdigest()


def extract(source, raw=None):
    live = re.sub(r"(?<!\\)%[^\n]*", "", source)
    blocks = list(ENV.finditer(live))
    assert [m[3] for m in blocks] == list(NUM) == list(ANCHORS), "statement sequence"
    if raw is not None:
        # Running headers are not part of a statement.
        text = compact(re.sub(r"\f(?:\d+\s+SHUANG \(YOYO\) WU|IDENTIFICATION UNDER SPECTRAL FLOORS\s+\d+)", "", raw))
    out = {}
    last = 0
    for m in blocks:
        kind, title, key, body = m.groups()
        if raw is None:
            block = m[0]
            token = compact(body)
        else:
            mark = kind.title()+NUM[key]+"("
            assert text.count(mark) == 1, (mark, text.count(mark))
            start = text.index(mark)
            assert start >= last
            last = text.index(ENDS.get(key, "Proof."), start)
            token = block = text[start:last]
            assert not re.search(r"(?:Theorem|Corollary|Proposition)\d+\.\d+\(", block[len(mark):]), key
        for item in ANCHORS[key]:
            x = item if isinstance(item, str) else item[int(raw is not None)]
            if compact(x) not in token:
                raise ValueError("p5:"+key+" missing "+x)
        out[key] = digest(block.encode())
    return out



RELEASE_SOURCE = "9551374e021e0643c457d71638175658fb989b60e51f50d0ff6e4c2d74f09aa8"
PINS = {'residual': ('2cd11e81daa5ccaf32e8e479bd82871d070415cfa11922f24387282d244ac048', '87cd7c8778a5117c10d3b8c8503c3ac5063ee31b18b90159dd2958cde8b35877'),
 'blackinput': ('2f8369708b0b3cfd20c4bf11fea8d355a6c9346572cd9f4fef66bf235238496d', 'de4190b0defcaca608d046dff36be7b04c6df8435a615fd7fe22c500285758dc'),
 'joint': ('8f32d95402d8919b131e812ecea20525ed4bc1189ff0c386b7a87994ea816530', '1aa475c34fe9b94ba916f66ac540bb16a4877906663880254d4040b2458fd2e6'),
 'range': ('620a7f8772d0dd3593351171af184babccdacf4810e93b9f39c27be1a1ff8a2e', 'f5cab18f04782db0582bde317742c405c209722a2a5d12f2d71a589881bf5667'),
 'cost': ('d287c3cdaefb84f48ef80e18012f92477beba8b2fba4e9cf75aa866079ee6f26', '40bdfdd7fd18b59954c118ed907417e271626c9649f02b9da9d7c56e4499921b'),
 'rockinput': ('f2f1065a2b53e926d01eae272ef1af795598cdc77abea24410815a9d195ff9bf', '898b12350a8ae9ee2652eae5f3e8051f3412c6b471a734f74c91874cff366d56'),
 'design': ('b4e12da509064ab1dfb6fe4b476221e76a613a42b987b4ec0cc08740cd9b56bf', '3a88c33b2c28b03df1f709ad036e788a0780623c8f1a3deda965b25ab356f7ec'),
 'fibre': ('910c43e7675560c33b1cbe8b6307e90396da7b8e4a0ea089f31367cd7dd01349', 'cd02a20fffaca76740fd4851a5a960b20943062b8e7992989a84b27c56719db1'),
 'face': ('ec7c0c6a95971eba2e076a25bcdbeffd5885208f574fbcf03a5ba1aa4872c386', '7087f0d45cbad8fc137fe5467908066358a3acc4646d1f78ad97fc40a8df8a27'),
 'contract': ('0c4fd8dfe5df42a23b83f1df12835fe946d8110e3d4aecae8cd819d1dd782dbc', '2475e78afe82d83215812af311f0c7079869708d10e037a79feb3a4130964b92'),
 'width': ('27968f54f29da5e6f20d0a6e8a359b036c25340ffc2b717903a9a810721a1f34', '646cb560f87cb337c20ab511bc2ba28f6df740adf575b5f397d0b7b7ed2b5e95'),
 'four': ('5274bcd40b4c912f97dcdb01fc5423bc5aea531f540d9f75d6b51812920dd95e', '6a67a4f03592a85125ea10a40de8c75ee0cd16ad005a81913a28f7dc2044598e'),
 'cross': ('269039c32ea00b174d3c83782661b12f7af3974f30298c2a40fccb7fec489fec', 'c6ce8b86f0dce962f450ebf121e739e452efc35035534a8b842bd1a2c39fbc53'),
 'cyclic': ('45886f8e47d5c86c23f7c4e2b4a0928ccca2ba006a109d17f3bc9f302ddbb072', 'd77161f34b455e7a39eb65c227a988278a7508167950e884f862061da201ff98'),
 'flag': ('7d7a1a8707846e060cc326e37df7e7badd9a434471c16ea699f67152a0210303', '0a9fbbf18995060b17c9af10635b5f8f2d4728d6166ae696ebcc96d3a1be751b'),
 'price': ('8f83edc826ddb320c135f7c2c9cca85557f8ec456c774baddd569c1bbd946436', '8bfe2c2a1bb02e1f82acf914bc20ee572118ca63efbb80aebbb0344eda09dd1b'),
 'bits': ('a2f01e983382e890018fcb0e5bb1451766bca17aeedd94542c21f942bfc587bb', 'b2332bac69d8f911298c23a8f45dcf3cb77447c15b365b1dff485158a8dd99f6'),
 'box': ('8ce89edcf0a75d154fefc7f1afc71ffe0852bdb7992ed1cc4684cb70803e3247', 'db4d7b815ae52a2ac7b89afdae0fa98dde01ab31e7114165dab744f99fd3ed46')}


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def mv(A, x):
    return [dot(row, x) for row in A]


def mm(A, B):
    return [[dot(row, col) for col in zip(*B)] for row in A]


def rank(rows):
    """Exact row reduction, including an empty list of generators."""
    basis = {}
    for row in rows:
        v = list(map(Q, row))
        for j, b in sorted(basis.items()):
            if v[j]:
                v = [x-v[j]*y for x, y in zip(v, b)]
        pivot = next((j for j, x in enumerate(v) if x), None)
        if pivot is not None:
            basis[pivot] = [x/v[pivot] for x in v]
    return len(basis)


def basis(n):
    return [[Q(i == j) for j in range(n)] for i in range(n)]


def kernel(q):
    return [[x*((i == j)-y) for j, y in enumerate(q)] for i, x in enumerate(q)]


def moments(law):
    points, weights = zip(*law)
    assert sum(weights) == 1 and min(weights) > 0
    assert all(sum(q) == 1 and min(q) >= 0 for q in points)
    p = mv(zip(*points), weights)
    n = len(p)
    R = [[sum(w*q[i]*((i == j)-q[j]) for q, w in law)
          for j in range(n)] for i in range(n)]
    B = [[sum(w*(q[i]-p[i])*(q[j]-p[j]) for q, w in law)
          for j in range(n)] for i in range(n)]
    assert [[a+b for a, b in zip(r, s)] for r, s in zip(R, B)] == kernel(p)
    return p, R, B


def joint():
    # Two disjoint pairs. Their between-pair contrast is revealed, not residual.
    a, b = [HALF, HALF, 0, 0], [0, 0, HALF, HALF]
    laws = [[(a, HALF), (b, HALF)],
            [(a, Q(1, 4)), (b, Q(1, 4))] + [(e, Q(1, 8)) for e in basis(4)]]
    readings = [basis(4), [[1, 1, 0, 0]], [[1, -1, 0, 0]],
                [[1, 0, 0, 1], [0, 1, 1, 0], [2, 0, 0, 2]]]
    pairs = []
    for law in laws:
        p, R, B = moments(law)
        assert p == [Q(1, 4)]*4
        pairs.append((rank(R), rank(B)))
        for Z in readings:
            W = [[row[i]-row[j] for row in Z] for q, _ in law
                 for i, j in combinations(range(4), 2) if q[i]*q[j]]
            H = [mv(Z, [x-y for x, y in zip(q, p)]) for q, _ in law]
            for M, generators in ((R, W), (B, H)):
                gram = mm(mm(Z, M), list(zip(*Z)))
                # Equal ranks alone do not show equality of images.
                assert rank(gram) == rank(generators) == rank(gram+generators)
    assert pairs == [(2, 1), (2, 3)]
    # The only two laws on {0,1/2,1} with mean 1/2 and support size <=2.
    for mid, expected in [(Q(0), (1, 0)), (Q(1), (0, 1)), (HALF, (1, 1))]:
        weights = [(1-mid)/2, mid, (1-mid)/2]
        law = [([1-x, x], w) for x, w in zip([0, HALF, 1], weights) if w]
        _, R, B = moments(law)
        assert (rank(B), rank(R)) == expected
    results.append("p5:joint / p5:range: 2 supports x 4 readings; equal spans, R+B; "
                   "identity ranks (2,1) -> (2,3); bit needs 3 atoms for both images PASS")


def star():
    for n in range(2, 10):
        vertices = basis(n)
        spokes = [[Q(j in (0, i), 2) for j in range(n)] for i in range(1, n)]
        # Strictly smaller centre than every leaf, with unequal leaves for n>=3.
        p = [Q(2*j, n*(n+1)) for j in range(1, n+1)]
        mean = [sum(col)/(n-1) for col in zip(*spokes)]
        beta = min(x/y for x, y in zip(p, mean))
        leftovers = [x-beta*y for x, y in zip(p, mean)]
        assert beta == 2*p[0] and leftovers[0] == 0 and min(leftovers[1:]) > 0
        law = [(q, beta/(n-1)) for q in spokes] + list(zip(vertices[1:], leftovers[1:]))
        prior, R, _ = moments(law)
        assert prior == p and len({tuple(q) for q, _ in law}) == 2*n-2 and rank(R) == n-1
        for i, q in enumerate(spokes, 1):
            other = [row for s in spokes if s != q for row in kernel(s)]
            assert rank(other) == n-2                    # cannot omit this spoke
            assert p[i] > q[i]*p[0]/q[0]                 # cannot omit this leaf
        c = len(spokes)
        assert len(law) == n+c-1
        if n == 2:
            assert p == [Q(1,3),Q(2,3)] and p not in vertices+spokes
            assert len(law)>n+c-2
            continue
        w = p[0]/(2*(n-1))
        # Explicit eigenbasis on the contrast space certifies the primal floor.
        contrasts = [[v-u for v, u in zip(e, vertices[-1])] for e in vertices[1:-1]]
        centre = [n-1] + [-1]*(n-1)
        assert rank(contrasts+[centre]) == n-1
        assert all(mv(R, x) == [w*t for t in x] for x in contrasts)
        assert mv(R, centre) == [n*w*t for t in centre]
        P = [[Q(i == j)-Q(1, n-1) if i*j else Q(0) for j in range(n)] for i in range(n)]
        assert P == list(map(list, zip(*P))) and mm(P, P) == P  # orthogonal projection => PSD
        H = [[x/(n-2) for x in row] for row in P]
        price = [Q(1, 2*(n-1))] + [0]*(n-1)
        assert sum(H[i][i] for i in range(n)) == 1 and mv(H, [1]*n) == [0]*n
        assert mm(R, H) == [[w*x for x in row] for row in H]
        for q in vertices + spokes:
            HM = mm(H, kernel(q))
            pairing = sum(HM[i][i] for i in range(n))
            assert pairing == (Q(1, 4*(n-1)) if q in spokes else 0)
            slack = dot(price, q)-pairing
            assert slack >= 0 and (slack == 0) == (q != vertices[0])
        d = n-1
        assert dot(price, p) == w and len(law) <= n+d*(d+1)//2-1
    results.append("p5:cost: star n=2..9; barycentres, indispensable spokes and leaves; 2n-2 atoms PASS")
    results.append("p5:design: n=3..9; eigenbasis, PSD trace-one dual, all contact slacks, "
                   "tight support, primal=dual=p0/(2(n-1)), atom bound PASS")


def channel(t, h, rows):
    """rows[y] is (K0(y),K1(y)); compare the channel expression with Bayes."""
    assert all(len(row)==2 and min(row)>=0 for row in rows) and rows
    assert all(sum(col) == 1 for col in zip(*rows))
    hinge = post = Q(0)
    for f, g in rows:
        z = (1-t)*f+t*g
        hinge += max(0, t*g-(h-1)*(1-t)*f)
        if z:
            post += z*max(0, h*t*g/z-h+1)
    assert hinge == post == t-sum(min(t*g,(h-1)*(1-t)*f) for f,g in rows)
    return hinge


def flags():
    for n in range(3, 7):
        odd = [s for s in product((-1, 1), repeat=n) if prod(s) == -1]
        for h in range(1, n+1, 2):
            target = [-1]*h+[1]*(n-h)
            for j in range(13):
                x = Q(j, 12)
                corr = [1-2*x]*h+[1]*(n-h)
                c = max(0, h*x-h+1)
                assert max(0, max(dot(s, corr) for s in odd)-n+2)*HALF == c
                if c == 0:
                    continue
                # Realize the repair by actual words; take TV on the four edge outcomes.
                words = []
                for i in range(n):
                    weight = (1-x if i < h else 0) + c/n
                    for start in (-1, 1):
                        v = [start]
                        for k, sign in enumerate(target):
                            v.append(v[-1]*sign*(-1 if k == i else 1))
                        assert v[-1] == start
                        words.append((v, weight/2))
                assert sum(weight for _, weight in words) == 1
                for i in range(n):
                    tv = Q(0)
                    for u, v in product((-1, 1), repeat=2):
                        original = (1+u*v*corr[i])*Q(1, 4)
                        repaired = sum(w for word, w in words if word[i:i+2] == [u, v])
                        tv += abs(repaired-original)/2
                    assert tv == c/n
    for h, i, j in product((1, 3, 5), range(5), range(5)):
        f, g = Q(i, 4), Q(j, 4)
        values = [channel(Q(k, 12), h, [(f, g), (1-f, 1-g)]) for k in range(13)]
        if h == 1:
            assert values == [Q(k, 12) for k in range(13)], (f, g, values)
        assert values == sorted(values)
        assert all(a+c >= 2*b for a, b, c in zip(values, values[1:], values[2:]))
    results.append("p5:flag: n=3..6, odd signs including h=1; one-failure repair TV; "
                   "75 binary channel/odd-count combinations x 13 priors; h=1 gives t PASS")


def gate():
    # Enumerate the four (U,V) cell sizes in quarters, accepted submasses in
    # sixteenths. Do not assume a common rate on the three outside cells.
    observed = defaultdict(set)
    for cells in product(range(5), repeat=4):
        if sum(cells) != 4:
            continue
        both, u_only, v_only, _ = cells
        for lo, hi in combinations_with_replacement(range(5), 2):
            for accepted in product(*(range(lo*k, hi*k+1) for k in cells)):
                total = sum(accepted)
                if total % 4 == 0:
                    key = (both+u_only, both+v_only, total//4, lo, hi)
                    observed[key].add(Q(accepted[0], 16))
    count = 0
    for key in product(range(5), repeat=5):
        a, d, m, lo, hi = (Q(v, 4) for v in key)
        if not lo <= m <= hi:
            continue
        L, H = max(0, a+d-1), min(a, d)
        lower = max(lo*L, m-hi*(1-L))
        upper = min(hi*H, m-lo*(1-H))
        assert (min(observed[key]), max(observed[key])) == (lower, upper), key
        count += 1
    assert count == len(observed) == 875
    independent = {(b, b, e): Q(1, 4) for b, e in product((0, 1), repeat=2)}
    coupled = {(0, 0, 0): HALF, (1, 1, 1): HALF}
    for law in (independent, coupled):
        assert all(sum(bits[j]*w for bits, w in law.items()) == HALF for j in range(3))
    public = [(1, 0), (0, 1)]
    comparison = [channel(law[1, 1, 1], 3, public) for law in (coupled, independent)]
    assert comparison == [HALF, max(observed[2, 2, 2, 2, 2])] == [HALF, Q(1, 4)]
    results.append("p5:box: 875 marginal/conditional-rate cases; public coupled 1/2 > "
                   "independent upper endpoint 1/4 PASS")


def drop(x, h):
    return (x-max(0, h*x-h+1))/(x*(1-x))


def endpoints(C, t, r):
    """Integrate Lagrange basis polynomials using moments 1,t,t-r.
    Zero weights on a triple include all smaller supports on these four points.
    """
    answers = {}
    for triple in combinations(C, 3):
        weights = dict.fromkeys(C, Q(0))
        for x in triple:
            y, z = (u for u in triple if u != x)
            weights[x] = (t-r-(y+z)*t+y*z)/((x-y)*(x-z))
        if min(weights.values()) < 0:
            continue
        assert sum(weights.values()) == 1 and dot(C, weights.values()) == t
        assert sum(w*x*(1-x) for x, w in weights.items()) == r
        rows = [(w*(1-x)/(1-t), w*x/t) for x, w in weights.items()]
        value = channel(t, 3, rows)
        assert value == sum(w*max(0, 3*x-2) for x, w in weights.items())
        if r:
            tilt = {x: weights[x]*x*(1-x)/r for x in C[1:-1]}
            assert sum(tilt.values()) == 1
            assert t-r*sum(v/(1-x) for x, v in tilt.items()) == weights[1]
            assert 1-t-r*sum(v/x for x, v in tilt.items()) == weights[0]
            assert t-r*sum(v*drop(x, 3) for x, v in tilt.items()) == value
        else:
            assert value == t
        answers[tuple(weights.values())] = value
    return answers


def prices():
    first = (Q(0), Q(1, 3), Q(2, 3), Q(1))
    second = (Q(0), Q(3, 5), Q(4, 5), Q(1))
    t, r = HALF, Q(1, 6)
    for C in (first, second):
        assert set(endpoints(C, t, Q(0)).values()) == {t}
    for C,cap in [(first,Q(2,9)),(second,Q(1,5))]:
        a=max(x for x in C if x<=t)
        b=min(x for x in C if x>=t)
        assert t*(1-t)-(t-a)*(b-t)==cap
        assert len(endpoints(C,t,cap))==1 and not endpoints(C,t,cap+Q(1,600))
    assert (Q(2,9),Q(25,36),0,Q(1,12)) in endpoints(second,t,r)
    values = endpoints(first, t, r)
    assert values == {(Q(1, 4), 0, Q(3, 4), 0): 0, (0, Q(3, 4), 0, Q(1, 4)): Q(1, 4)}
    results.append("p5:price: C={0,1/3,2/3,1}, (t,r)=(1/2,1/6); endpoints [0,1/4]; "
                   "weights (1/4,0,3/4,0), (0,3/4,0,1/4) PASS")
    # A pointwise affine identity in the moment coordinates covers every law on C.
    assert all(max(0, 3*x-2) == x-Q(5, 2)*x*(1-x) for x in second)
    assert set(endpoints(second, t, r).values()) == {Q(1, 12)}
    for h in (3, 5, 7):
        for x, y in combinations((Q(i, 60) for i in range(1, 60)), 2):
            assert (drop(x, h) == drop(y, h)) == (x < 1-Q(1, h) < y and y == (h-1)*(1-x))
    results.append("p5:price: C={0,3/5,4/5,1}; pointwise identity gives t-5r/2, "
                   "at (1/2,1/6) {1/12}; both budgets and r=0 checked PASS")


def packing():
    """Enumerate the primal columns and certify a matching LP dual cover.
    Each column is an actual (flag, complete word); there is no parity oracle.
    """
    outcomes = list(product((-1,1), repeat=2))
    cases = cells = zeros = 0
    for m in range(3,7):
        words = list(product((-1,1), repeat=m))
        pairs = {v:[(v[i],v[(i+1)%m]) for i in range(m)] for v in words}
        for target in product((-1,1),repeat=m):
            if prod(target)!=-1:
                continue
            h = target.count(-1)
            fails = {v:tuple(i for i,(a,b) in enumerate(pairs[v]) if a*b!=target[i]) for v in words}
            assert all(len(z)%2 for z in fails.values())
            for t,K in [(HALF,[(HALF,0),(HALF,HALF),(0,HALF)]),
                        (Q(2,3),[(Q(1,3),Q(1,6)),(Q(2,3),Q(1,3)),(0,HALF)]),
                        (Q(1,4),[(HALF,HALF),(HALF,HALF),(0,0)])]:
                value=channel(t,h,K)
                total=dual=Q(0)
                error=[Q(0)]*m
                for f,g in K:
                    pi=(1-t)*f+t*g
                    if not pi:
                        continue
                    cells+=1
                    x=t*g/pi
                    cap={(i,a,b):((1-t)*f*(a*b==1)+t*g*(a*b==target[i]))/2
                         for i in range(m) for a,b in outcomes}
                    q=[1-x if sign==-1 else Q(0) for sign in target]
                    s=sum(q)
                    # A unit price on one whole edge or on every failed pair.
                    cover={key:int(key[0]==0 if s>=1 else key[1]*key[2]!=target[key[0]]) for key in cap}
                    cost=sum(cover[key]*cap[key] for key in cap)
                    used=dict.fromkeys(cap,Q(0))
                    fixed=used.copy()
                    if s>=1:
                        zeros+=1
                    for v,z in fails.items():
                        rows=[(i,a,b) for i,(a,b) in enumerate(pairs[v])]
                        assert sum(cover[key] for key in rows)>=1
                        if s<=1:
                            amount=q[z[0]] if len(z)==1 else Q(0)
                        else:
                            assert h>1
                            amount=Q(0)
                            if len(z)==1 and target[z[0]]<0:
                                amount+=x/(h-1)
                            if all(a*b==1 for a,b in pairs[v]):
                                amount+=1-h*x/(h-1)
                        repair=amount+(max(0,1-s)*Q(1,m) if len(z)==1 else 0)
                        assert 0<=amount<=repair
                        for key in rows:
                            used[key]+=amount*pi/2
                            fixed[key]+=repair*pi/2
                    assert all(0<=used[k]<=cap[k] for k in cap)
                    mass=sum(used.values())/m
                    assert mass==cost
                    if s>=1:
                        assert used==cap and fixed==cap
                    total+=mass
                    dual+=cost
                    for i in range(m):
                        assert sum(fixed[i,a,b] for a,b in outcomes)==pi
                        error[i]+=sum(abs(fixed[i,a,b]-cap[i,a,b]) for a,b in outcomes)/2
                assert total==dual==1-value and error==[value/m]*m
                cases+=1
    assert cases==180 and zeros>0
    results.append(f"p5:cyclic/flag: all complete words, primal capacities and dual covers; "
                   f"{cases} ternary flags (including null cells), {cells} positive cells, "
                   f"{zeros} zero-CF extensions; simultaneous triple TV PASS")



def solve(A, b):
    """Unique solution for a square rational basis, or None."""
    m = len(A)
    a = [list(map(Q, row))+[Q(y)] for row,y in zip(A,b,strict=True)]
    for j in range(m):
        i = next((i for i in range(j,m) if a[i][j]), None)
        if i is None:
            return
        a[i],a[j] = a[j],a[i]
        a[j] = [x/a[j][j] for x in a[j]]
        for i in range(m):
            if i != j and a[i][j]:
                a[i] = [x-a[i][j]*z for x,z in zip(a[i],a[j])]
    return [row[-1] for row in a]


def vertices(A, b):
    """Enumerate bases of A x=b, x>=0. Rows must be independent."""
    assert rank(A) == len(A)
    points = set()
    for cols in combinations(range(len(A[0])), len(b)):
        z = solve([[row[i] for i in cols] for row in A], b)
        if z is None or min(z) < 0:
            continue
        x = [Q(0)]*len(A[0])
        for i,v in zip(cols,z):
            x[i] = v
        assert mv(A,x) == b
        points.add(tuple(x))
    return points


def bounds(seq):
    seq = list(seq)
    return min(seq), max(seq)


def subtract(A,B):
    return [[x-y for x,y in zip(a,b,strict=True)] for a,b in zip(A,B,strict=True)]


def project(M,P):
    """Theorem 3.2: remove only the slack-slack block."""
    return subtract(M,mm(mm(P,M),P))


def compress(M,P):
    """Deliberately wrong comparator for the projection test."""
    J=subtract(basis(len(P)),P)
    return mm(mm(J,M),J)


def cross_case(projection):
    """Prop. 3.6: the referee's two perfect matchings, in reading coordinates."""
    e=basis(4)
    p=[Q(1,4)]*4
    Z=[[0,2,-2,0],[1,0,0,-1]]
    def read(A):
        return mm(mm(Z,A),list(zip(*Z)))
    mid=[[HALF*(a+b) for a,b in zip(e[i],e[j])] for i,j in ((0,1),(2,3),(0,2),(1,3))]
    mats=[read(kernel(q)) for q in mid]
    Dm,Dp=mats[0],mats[2]
    cap=Q(1,4)
    assert mats==[[[1,t],[t,cap]] for t in (-HALF,-HALF,HALF,HALF)]
    assert subtract(mm(Dm,Dp),mm(Dp,Dm))==[[0,Q(3,4)],[-Q(3,4),0]]
    assert all(read(kernel(q))==[[0,0],[0,0]] for q in e)
    def report(law):
        prior,R,_=moments([(q,w) for q,w in law if w])
        assert prior==p
        return read(R)
    # Binding second diagonal forces midpoint mass 1. All four occur.
    R=report(list(zip(mid,p)))
    assert R==[[1,0],[0,cap]]
    L=subtract(R,[[cap,0],[0,cap]])
    P=[[1,0],[0,0]]
    assert rank(L)==rank(P)==1 and mm(P,L)==L and mm(P,P)==P
    states=list(zip(*mid))
    f=[M[0][1] for M in mats]
    def ranks(op):
        rows=states+list(zip(*(sum(op(M,P),[]) for M in mats)))
        return rank(rows),rank(rows+[f])
    assert rank(states)==3 and ranks(compress)==(3,4)
    actual=ranks(projection)
    if actual!=(4,4):
        raise AssertionError(f"p5:cross: projected ranks {actual}, expected (4, 4)")
    assert dot(f,p)==0 and dot(f,[1,1,-1,-1])==-2
    # Rational parametrization: b/(cap-g)=k, so arbitrarily large secants.
    for k in (2,3,4,10,100,10000):
        g=(k*k*cap-1)/(k*k-1)
        b=k*(cap-g)
        assert 0<=g<cap and b*b==(1-g)*(cap-g) and 0<b<=HALF
        for F in (-b,b):
            w=[(HALF-F)/2]*2+[(HALF+F)/2]*2
            A=report(list(zip(mid,w)))
            assert A==[[1,F],[F,cap]] and dot(f,w)==F
            assert (A[0][0]-g)*(A[1][1]-g)==A[0][1]**2
            assert sum(map(sum,A))==Q(5,4)+2*F
    # Unconstrained comparison and the other endpoint at the higher cap.
    pool=read(kernel(p))
    free=report([(e[1],cap),(e[2],cap),([HALF,0,0,HALF],HALF)])
    assert pool==[[2,0],[0,HALF]] and free==[[0,0],[0,HALF]]
    assert report([(p,cap),(e[1],Q(3,16)),(e[2],Q(3,16)),
                   ([HALF,0,0,HALF],Q(3,8))])==[[HALF,0],[0,HALF]]


def four_state():
    cross_case(project)
    try:
        cross_case(compress)
    except AssertionError as exc:
        assert str(exc)=="p5:cross: projected ranks (3, 4), expected (4, 4)",str(exc)
    else:
        raise AssertionError("p5:cross: diagonal compression accepted")
    results.append("p5:cross: noncommuting D-/D+, cap 1/4, F=0; ranks 4->4 vs 3->4; "
                   "(I-P)M(I-P) rejected; 12 boundary laws, forecast risk, pooling PASS")

    e = basis(4)
    C = [[1-x,x,Q(0),Q(0)] for x in (Q(0),Q(1,3),Q(2,3),Q(1))]
    C += [[Q(0), Q(0), HALF, HALF], e[2], e[3]]
    pay = [max(0,3*q[1]-2) for q in C]
    assert pay == [0,0,0,1,0,0,0]
    mats = [kernel(q) for q in C]
    base = [list(r) for r in zip(*C)]
    contrasts = [[1,-1,0,0],[0,0,1,-1]]
    lam = [[dot(x,mv(M,x))*HALF for M in mats] for x in contrasts]
    for M in mats:
        for x in contrasts:
            val = dot(x,mv(M,x))*HALF
            assert mv(M,x) == [val*y for y in x]
        assert rank(M) == sum(dot(x,mv(M,x))>0 for x in contrasts)
    def LP(p, g=None, fixed=None, restrict=None):
        # The two contrast eigenvalues are linear on this contact set.
        if fixed is not None:
            return vertices(base+lam, p+list(fixed))
        A = [r+[0,0] for r in base]+[lam[0]+[-1,0], lam[1]+[0,-1]]
        if g is None:
            A = [r+[-int(i>=4)] for i,r in enumerate(A)]
            if restrict is not None:
                A.append(pay+[0,0,0])
            return vertices(A,p+[0,0]+([] if restrict is None else [restrict]))
        return {x[:7] for x in vertices(A,p+[g,g])}

    def test_span(V,rows,f):
        atoms = [j for j in range(7) if any(w[j]>0 for w in V)]
        def proj(r):
            return [r[j] for j in atoms]
        A = [proj(r) for r in rows]
        return rank(A)==rank(A+[proj(f)])

    def dual(i,a):
        x=contrasts[i]
        H=[[HALF*s*t for t in x] for s in x]
        assert mm(H,H)==H and sum(H[j][j] for j in range(4))==1
        pair=[sum(dot(r,s) for r,s in zip(H,M)) for M in mats]
        assert pair==lam[i]
        assert all(dot(a,q)>=z for q,z in zip(C,pair))
        return H

    prices=[[Q(4,9),Q(4,9),0,0],[0,0,HALF,HALF]]
    projectors=[dual(i,a) for i,a in enumerate(prices)]
    # Full vectorization, not just the two spectral values, for the rank tests.
    matrix_rows = [list(row) for row in zip(*[sum(M,[]) for M in mats])]
    assert not test_span([tuple([1]*7)],base+matrix_rows,pay)
    # Equal-matrix dependence and its nonzero payoff.
    signed=[1,-3,3,-1,0,0,0]
    assert not any(mv(base+matrix_rows,signed)) and dot(pay,signed)==-1
    counts=[0,0,0]
    for u in (Q(1,3),Q(9,17),Q(11,20),Q(3,5),Q(2,3),Q(4,5)):
        p=[u/2,u/2,(1-u)/2,(1-u)/2]
        optimum=max(x[-1] for x in LP(p))
        assert optimum==min(dot(p,a) for a in prices)==min(4*u/9,(1-u)/2)
        for i,endpoint in enumerate([Q(0),u/2]):
            rho=max(x[-1] for x in LP(p,restrict=endpoint))
            assert rho==(optimum if i==0 else 0)
        for k in range(9):
            g=optimum*k/8
            V=LP(p,g)
            lo,hi=bounds(dot(pay,w) for w in V)
            assert lo==0 and hi==min(u/2-3*g/4,u-9*g/4)
            assert (hi<u/2)==(g>0)
            # Independent feasible frontier dual prices, including at the cap.
            costs=[]
            for coef,a in [(Q(3,4),e[1]),(Q(9,4),[1,1,0,0])]:
                assert all(dot(a,q)>=f+coef*v for q,f,v in zip(C,pay,lam[0]))
                costs.append(dot(a,p)-g*coef)
            assert min(costs)==hi
            counts[0]+=1
        # Last V is the optimal face. Compute L from the *actual* slacks.
        slack=[i for i in (0,1) if any(dot(lam[i],w)>optimum for w in V)]
        P=[[sum((projectors[i][j][k] for i in slack),Q(0)) for k in range(4)] for j in range(4)]
        assert mm(P,P)==P
        reduced=[sum(project(M,P),[]) for M in mats]
        rows=base+list(zip(*reduced))
        identified=(u<=Q(9,17))
        assert test_span(V,rows,pay)==(lo==hi)==identified
        r22=[M[1][1] for M in mats]
        assert test_span(V,base+matrix_rows,r22)
        assert test_span(V,rows,r22)==(len({dot(w,r22) for w in V})==1)
        assert test_span(V,base+matrix_rows,pay)==identified
        # Inspect both boundary matrices and interior points; test attainable
        # atoms via positive mass at vertices of each exact moment polytope.
        D={tuple(mv(lam,w)) for w in V}
        low,high=min(D),max(D)
        assert all(low[i]<=d[i]<=high[i] for d in D for i in (0,1))
        for j in range(5):
            fixed=[(a*(4-j)+b*j)/4 for a,b in zip(low,high)]
            B=LP(p,fixed=fixed)
            l,r=bounds(dot(pay,w) for w in B)
            assert test_span(B,base+matrix_rows,pay)==(l==r)
            if 0<j<4:
                assert (l==r)==identified
            if j==0 and not identified:
                assert l<r and r==hi and (l==lo)==(u<=Q(3,5))
            if u==Q(4,5):
                # Max testing loss for a specified A-contrast report.
                worst=u/2-l
                assert worst==min(u/2,3*fixed[0]/2)
                if j==0:
                    assert fixed[0]==Q(1,10) and worst==Q(3,20)<Q(1,5)
                if j==4:
                    assert worst==Q(2,5)>Q(1,5)
            if j==4:
                assert l==r==0
            counts[1]+=1
        if u==Q(9,17):
            tight=[int(dot(prices[1],q)==z) for q,z in zip(C,lam[1])]
            assert not test_span([tight],base+matrix_rows,pay)
            assert not any(w[0] or w[3] for w in V)
        if u>Q(3,5):
            # Project the actual optimal LP vertices to (eigenvalue A, payoff).
            # Cutting a product of two such polytopes by |x-y|<=delta
            # introduces vertices only on old edges (one factor fixed).
            # All pairs of vertices include every such edge.
            points=set((dot(lam[0],w),dot(pay,w)) for w in V)
            full=hi-lo
            for delta in [Q(0),Q(1,100),Q(1,20),(5*u-3)/6,Q(1,2)]:
                candidates=[abs(a-b) for x,a in points for y,b in points if abs(x-y)<=delta]
                for (x,a),(y,b) in combinations(points,2):
                    if x==y:
                        continue
                    for z,c in points:
                        for sign in (-1,1):
                            t=(z+sign*delta-x)/(y-x)
                            if 0<=t<=1:
                                candidates.append(abs(a+(b-a)*t-c))
                direct=max(candidates)
                left,right=bounds(f+Q(3,4)*x for x,f in points)
                assert direct==min(full,right-left+3*delta/4)==min(u/4+3*delta/4,u/2-3*(1-u)/8)
            results.append(f"p5:width: u={u}; exact product-edge sections vs two price certificates, 5 tolerances PASS")

        if u==Q(3,5):
            assert optimum==Q(1,5) and (lo,hi)==(0,Q(3,20))
            assert bounds(dot(w,r22) for w in V)==(Q(1,10),Q(2,15))
            eq=LP(p,fixed=[optimum]*2)
            laws=[tuple(Q(x,20) for x in row) for row in [(3,0,9,0,8,0,0),(0,9,0,3,8,0,0)]]
            assert eq==set(laws)
            revealed=[]
            for w,value in zip(laws,[lo,hi]):
                pp,R,B=moments([(q,m) for q,m in zip(C,w) if m])
                assert pp==p and dot(pay,w)==value
                assert R==[[(a+b)/5 for a,b in zip(r,s)] for r,s in zip(*projectors)]
                assert mv(R,contrasts[0])==[Q(z,5) for z in contrasts[0]]
                assert sum(m*min(q[1],2*(1-q[1])) for m,q in zip(w,C))==p[1]-value
                revealed.append(B)
            assert revealed[0]==revealed[1]
    for k in range(25):
        r=Q(k,108)
        v=endpoints(tuple(q[1] for q in C[:4]),HALF,r)
        assert bounds(v.values())==(max(0,HALF-3*r),min(HALF-3*r/2,1-9*r/2))
        counts[2]+=1
    results.append(f"p5:fibre/face/contract/four: exact LP bases; {counts[0]} floor slices, "
                   f"{counts[1]} optimal fibres, {counts[2]} block slices; full/projected ranks, "
                   "tight vs attainable, thresholds, dual prices PASS")
    results.append("Four states: lambda=1/5; [0,3/10] -> [0,3/20]; both endpoints at diag(J,J)/10; equal B PASS")




def pin(source,raw=None):
    hashes=extract(source,raw)
    for key,val in hashes.items():
        if val!=PINS[key][int(raw is not None)]:
            raise ValueError("p5:"+key+" statement digest differs")
    if raw is None and digest(source.encode("ascii"))!=RELEASE_SOURCE:
        raise ValueError("unreviewed source revision")
    return hashes


def controls(source,raw,env,work):
    # Feed deliberately corrupt bytes through stdin, never edit a file. Exercise
    # the very same pin() used for a real release. Do not accept unrelated exits.
    child = ("import runpy,sys\n"
             "p=runpy.run_path(sys.argv[1])\n"
             "s=sys.stdin.buffer.read().decode('ascii')\n"
             "try: p['pin'](s)\n"
             "except ValueError as e: print(str(e)); sys.exit(17)\n")
    for key,old,new in [("cost","n+c(W)-1","n+c(W)-2"),("price","h-1","h+1"),
                        ("flag","h-1","h+1"),("face","X-PXP","X+PXP"),
                        ("four","[0,3/20]","[0,3/10]"),
                        ("cross","M-PMP","(I-P)M(I-P)")]:
        block, = [m for m in ENV.finditer(source) if m[3]==key]
        j=source.index(old,block.start(),block.end())
        mutant=source[:j]+new+source[j+len(old):]
        r=subprocess.run([sys.executable,"-I","-B","-c",child,str(ROOT/CODE)],
                         cwd=work,env=env,input=mutant.encode("ascii"),capture_output=True)
        assert r.returncode==17 and not r.stderr and r.stdout.startswith(("p5:"+key+" ").encode()), (
            key,r.returncode,r.stdout,r.stderr)
        results.append(f"negative source p5:{key} {old} -> {new}: exit {r.returncode} (required rejection)")
    for key,old,new in [("cost","n+c(W)-1","n+c(W)-2"),("price","y=(h-1)","y=(h+1)"),
                        ("cross","M-PMP","(I-P)M(I-P)")]:
        rendered=compact(raw)
        assert old in rendered
        try:
            pin(source,rendered.replace(old,new))
        except ValueError as exc:
            assert str(exc).startswith("p5:"+key+" "), str(exc)
        else:
            raise AssertionError("rendered mutant accepted: "+key)
    results.append("negative rendered statements p5:cost, p5:price and p5:cross rejected")


def stats(mapping):
    return {k:{"bytes":len(v),"sha256":digest(v)} for k,v in mapping.items()}


def build(inputs):
    source=inputs[TEX].decode("ascii")
    assert source.splitlines()[0]==r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi"
    assert r"\author{Shuang (Yoyo) Wu}" in source and r"\address{Bank of China}" in source
    src_pins=pin(source)
    results.append("Paper 05 R6 | RELEASE INTEGRITY")
    check_keys(source)
    with tempfile.TemporaryDirectory(prefix="paper05-build-",dir="/tmp") as tmp:
        work=Path(tmp)
        env={**os.environ,**ENVIRONMENT,"TMPDIR":tmp}
        def tool(cmd,version=False):
            p=subprocess.run(cmd,cwd=work,env=env,capture_output=True,encoding="utf-8")
            chatter=p.stdout+"\n"+p.stderr
            if p.returncode or (not version and re.search(
                    r"(?im)^\s*(?:warning|error|fatal):|(?:over|under)full \\[hv]box",chatter)):
                raise RuntimeError(f"{cmd} exit {p.returncode}: {chatter}")
            if not version and cmd!=TEXCMD and p.stderr.strip():
                raise RuntimeError(f"{cmd} stderr: {p.stderr}")
            return chatter.strip().splitlines()[0] if version else p.stdout
        versions={"python":platform.python_version(),
                  **{t:tool([t,"--version" if t=="tectonic" else "-v"],True)
                     for t in ("tectonic","pdftotext","pdfinfo")}}
        assert not list(work.iterdir())
        (work/TEX).write_bytes(inputs[TEX])
        tool(TEXCMD)
        assert (work/TEX).read_bytes()==inputs[TEX]
        outputs={k:(work/k).read_bytes() for k in (PDF,LOG)}
        log=outputs[LOG].decode()
        bad=re.findall(r"(?im)^!.*|^.*(?:\b(?:warning|error)s?\s*:|(?:over|under)full \\[hv]box"
                       r"|missing character:|undefined control sequence|fatal error|emergency stop).*$",log)
        assert not bad,bad
        raw=tool(["pdftotext","-raw",PDF,"-"])
        layout=tool(["pdftotext","-layout",PDF,"-"])
        info=tool(["pdfinfo",PDF])
        pages=int(re.search(r"(?m)^Pages:\s+(\d+)",info)[1])
        assert f"Output written on {STEM}.xdv ({pages} pages," in log
        assert pages==len([p for p in layout.split("\f") if p.strip()])>0
        assert not re.search(r"\?\?|�",layout+raw)
        assert "SHUANG(YOYO)WU" in compact(raw).upper() and "BANKOFCHINA" in compact(raw).upper()
        local=re.compile(r"file:/{1,3}|/(?:Users|home|tmp|private|Volumes|var/folders)/"
                         r"|[A-Z]:[\\/]Users[\\/]|~/|\.\./|research/|\\(?:input|include)\{",re.I)
        for data in (source,raw,layout,info,tool(["pdfinfo","-meta",PDF]),tool(["pdfinfo","-url",PDF])):
            hit=local.search(unquote(data))
            assert hit is None, ("local reference",hit[0])
        assert not re.search(rb"file://|/(Users|home|tmp|private|Volumes)/",outputs[PDF],re.I)
        pdf_pins=pin(source,raw)
        results.append(f"Fresh deterministic CPU build: {pages} pages; warnings=0 errors=0 bad boxes=0; ZERO_LOCAL_REFS PASS")
        results.append("TeX and rendered statement digests PASS: "+", ".join(NUM))
        results.append("Tools: "+json.dumps(versions,sort_keys=True))
        for name,data in {**inputs,**outputs}.items():
            results.append(f"SHA-256 {name} {len(data)} {digest(data)}")
        controls(source,raw,env,work)
    results.append("FINITE REGRESSIONS | exact rational arithmetic")
    joint()
    star()
    flags()
    packing()
    gate()
    prices()
    four_state()
    results.extend(["REFEREE JUDGMENT | not assessed; finite regressions do not prove general theorems or priority.","PASS"])
    outputs[REPORT]=("\n".join(results)+"\n").encode()
    manifest={"schema":1,"inputs":stats(inputs),"outputs":stats(outputs),
              "tools":versions,"command":TEXCMD,"environment":ENVIRONMENT,
              "statements":{"p5:"+k:{"number":NUM[k],"source_sha256":src_pins[k],
                                      "poppler_nfkc_compact_sha256":pdf_pins[k]} for k in NUM}}
    outputs[MANIFEST]=(json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode()
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--check",action="store_true",help="read-only rebuild and exact release comparison (default)")
    modes.add_argument("--output",type=Path,help="create a new standalone bundle outside the source tree")
    opt=parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions disabled")
    # Exercise the actual arithmetic before a changed file can hit the manifest guard.
    cross_case(project)
    inputs={k:(ROOT/k).read_bytes() for k in (TEX,CODE)}
    if opt.output:
        dest=opt.output.resolve()
        if dest==ROOT or ROOT in dest.parents or dest.exists():
            raise ValueError("output must be a new directory outside source")
    else:
        # Check the source even if an old or incomplete bundle is supplied.
        pin(inputs[TEX].decode("ascii"))
        old={k:(ROOT/k).read_bytes() for k in (PDF,LOG,REPORT,MANIFEST)}
        existing=json.loads(old[MANIFEST])
        for group,files in [("inputs",inputs),("outputs",{k:old[k] for k in (PDF,LOG,REPORT)})]:
            if existing.get(group)!=stats(files):
                raise ValueError(group+" do not match manifest")
    outputs=build(inputs)
    if any((ROOT/k).read_bytes()!=v for k,v in inputs.items()):
        raise ValueError("source changed during build")
    if opt.output:
        dest.mkdir()
        for k,v in {**inputs,**outputs}.items():
            with (dest/k).open("xb") as fp:
                fp.write(v)
            assert (dest/k).read_bytes()==v,k
    else:
        # Never trust a supplied hash alone. This includes the canonical JSON
        # and the report; neither mtimes nor pre-existing aux files are used.
        for k,v in outputs.items():
            if old[k]!=v or (ROOT/k).read_bytes()!=v:
                raise ValueError("clean rebuild mismatch: "+k)
    sys.stdout.buffer.write(outputs[REPORT])


if __name__=="__main__":
    try:
        main()
    except Exception as e:
        print(f"FAIL: {type(e).__name__}: {e}",file=sys.stderr)
        sys.exit(1)

