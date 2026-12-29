#!/usr/bin/env python3
"""Audit the standalone PDF and replay finite witnesses with exact arithmetic."""
import re
import subprocess
import sys
import traceback
import unicodedata
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
from math import prod
from pathlib import Path
from urllib.parse import unquote

# Public arXiv layout: reconstruct the PDF and log away from the source.
import tempfile
STEM = "posterior_covariance_persuasion"
_release = Path(__file__).resolve().parent
if _release.name == "anc":
    _release = _release.parent
_source = _release / (STEM + ".tex")
if not _source.is_file() or _source.is_symlink():
    raise FileNotFoundError(_source)
_build = tempfile.TemporaryDirectory(prefix="verify-")
ROOT = Path(_build.name)
(ROOT / _source.name).write_bytes(_source.read_bytes())
subprocess.run(["tectonic", "--keep-logs", _source.name], cwd=ROOT, check=True)
REPORT = ROOT / "verify_paper5.txt"
HALF = Q(1, 2)
results = []


def run(*args):
    p = subprocess.run(args, cwd=ROOT, capture_output=True, encoding="utf-8")
    if p.returncode or p.stderr.strip():
        raise RuntimeError(f"{args} exit {p.returncode}: {p.stderr}")
    return p.stdout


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
    assert len(re.findall(r"^\\section\{", body, re.M)) == 3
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
    assert len(statements) == 11 and live.count(r"\begin{proof}") == 7
    price, = (block for kind, block in statements
              if kind == "theorem" and r"\label{p5:price}" in block)
    assert r"h\ge3" in compact(price) and re.search(r"\bodd\b", price), "odd h>=3 in p5:price"
    results.append("4 formal imports (residual, blackinput, rockinput, cyclic); "
                   "7 proofs; p5:price restricted to odd h>=3 PASS")


def document():
    tex, pdf, log = (ROOT / (STEM + ext) for ext in (".tex", ".pdf", ".log"))
    source, build = tex.read_text(encoding="utf-8"), log.read_text(encoding="utf-8")
    assert all(f.stat().st_mtime_ns >= tex.stat().st_mtime_ns for f in (pdf, log)), "stale build"
    bad = re.findall(r"(?im)^!.*|^.*(?:\b(?:warning|error)s?\s*:|(?:over|under)full \\[hv]box"
                     r"|missing character:|undefined control sequence|fatal error|emergency stop).*$", build)
    assert not bad, bad
    raw = run("pdftotext", "-raw", pdf.name, "-")
    layout = run("pdftotext", "-layout", pdf.name, "-")
    info = run("pdfinfo", pdf.name)
    pages = int(re.search(r"(?m)^Pages:\s+(\d+)", info)[1])
    assert f"Output written on {STEM}.xdv ({pages} pages," in build
    assert pages == len([p for p in layout.split("\f") if p.strip()]) > 0
    assert not re.search(r"\?\?|�", layout + raw)
    local = re.compile(r"file:/{1,3}|/(?:Users|home|tmp|private|Volumes|var/folders)/"
                       r"|[A-Z]:[\\/]Users[\\/]|~/|\.\./|research/|\\(?:input|include)\{", re.I)
    scans = {"tex": source, "raw": raw, "layout": layout, "info": info,
             "metadata": run("pdfinfo", "-meta", pdf.name),
             "URLs": run("pdfinfo", "-url", pdf.name)}
    assert not re.search(rb"file://|/(Users|home|tmp|private|Volumes)/", pdf.read_bytes(), re.I)
    for name, data in scans.items():
        hit = local.search(unquote(data))
        assert hit is None, ("local reference", name, hit[0])
    results.append(f"PDF: {pages} pages; warnings=0 errors=0 bad boxes=0; ZERO_LOCAL_REFS PASS")
    for f in (tex, pdf, log, Path(__file__)):
        results.append(f"SHA-256 {f.name} {sha256(f.read_bytes()).hexdigest()}")
    check_keys(source)
    # Bind the numerical tests to statements in both the source and rendered paper.
    tex_text = compact(source.replace(r"\{", "{").replace(r"\}", "}"))
    pdf_text = compact(raw)
    for literal in ("Joint range test", "Sharp support cost", "2n-2", "Uniform residual design",
                    "n+d(d+1)/2-1", "1/(4(n-1))", "Noisy flag and simultaneous repair",
                    "Conditional coupling interval", "1/2>1/4", "y=(h-1)(1-x)",
                    "C={0,1/3,2/3,1}", "t=1/2", "r=1/6", "1/4,3/4", "3/4,1/4",
                    "C={0,3/5,4/5,1}", "t-5r/2", "1/12"):
        assert compact(literal) in tex_text, literal
        assert compact(literal) in pdf_text, ("rendered", literal)
    for literal in (r"(ZW_A,ZH_A)", r"q^i=(e_0+e_i)/2", r"w=p_0/(2(n-1))",
                    r"t_-&=\max\{\ell L,m-u(1-L)\}", r"t_+&=\min\{uH,m-\ell(1-H)\}",
                    r"\tr H=1", r"a^\top q\ge\tr(HM(q))",
                    r"\ell\le\Pr(E\mid U,V)\le u", r"r\E_\eta\frac1{1-X}\le t",
                    r"r\E_\eta\frac1X\le1-t", "conditionally independent",
                    "Proposition 2, manuscript p.~15"):
        assert compact(literal) in compact(source), literal
    for literal in ("(ZWA,ZHA)", "qi=(e0+ei)/2", "w=p0/(2(n-1))", "ΦK(t)/n",
                    "t-=max{ℓL,m-u(1-L)}", "t+=min{uH,m-ℓ(1-H)}"):
        assert compact(literal) in pdf_text, ("rendered", literal)
    results.append("Source and rendered witness anchors PASS")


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
        if n == 2:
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
    assert all(sum(col) == 1 for col in zip(*rows))
    hinge = post = Q(0)
    for f, g in rows:
        z = (1-t)*f+t*g
        hinge += max(0, t*g-(h-1)*(1-t)*f)
        if z:
            post += z*max(0, h*t*g/z-h+1)
    assert hinge == post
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


def main():
    results.append("Paper V | standalone build and exact rational witnesses")
    try:
        if not __debug__:
            raise RuntimeError("Assertions disabled; run Python without optimization")
        document()
        joint()
        star()
        flags()
        gate()
        prices()
    except Exception:
        results.extend((traceback.format_exc().rstrip(), "FAIL"))
        code = 1
    else:
        results.extend(("Finite examples are regression checks, not proofs of the general results.", "PASS"))
        code = 0
    output = "\n".join(results) + "\n"
    REPORT.write_text(output, encoding="utf-8")
    if REPORT.read_text(encoding="utf-8") != output:
        raise OSError("report read-back mismatch")
    sys.stdout.write(output)
    return code


if __name__ == "__main__":
    sys.exit(main())
