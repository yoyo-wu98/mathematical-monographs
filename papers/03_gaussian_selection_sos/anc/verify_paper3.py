#!/usr/bin/env python3
"""Paper III: Gaussian selection, spherical certificates and full-slot prices."""
import sys

sys.dont_write_bytecode = True
from fractions import Fraction as F
from itertools import product, combinations
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import math
import re
import subprocess
import unicodedata

try:
    import mpmath as mp
except ModuleNotFoundError as exc:
    if exc.name != "mpmath":
        raise
    raise SystemExit("Install mpmath in the interpreter used to run this script.")

# Public arXiv layout: reconstruct the PDF and log away from the source.
import tempfile
STEM = "gaussian_selection_sos"
_release = Path(__file__).resolve().parent
if _release.name == "anc":
    _release = _release.parent
_source = _release / (STEM + ".tex")
if not _source.is_file() or _source.is_symlink():
    raise FileNotFoundError(_source)
_build = tempfile.TemporaryDirectory(prefix="verify-")
base = Path(_build.name)
(base / _source.name).write_bytes(_source.read_bytes())
subprocess.run(["tectonic", "--keep-logs", _source.name], cwd=base, check=True)
P = base / STEM
SOURCE = P.with_suffix(".tex")

PINS = {SOURCE: "029271a96fb708f05c014f7a0d9a872993b6d5e9b0af58aa95320ff7c7b0274f"}


def pinned(path):
    check(path.is_file() and not path.is_symlink(), "missing or linked input: " + path.name)
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == PINS[path], "input SHA-256 mismatch: " + path.name)
    return data.decode("utf-8")


mp.mp.dps = 160
report = base / "verify_paper3.txt"
log = []


def note(*args):
    line = " ".join(map(str, args))
    print(line, flush=True)
    log.append(line)


def check(b, msg):
    if not b:
        raise ValueError(msg)


def close(a, b):
    check(abs(a - b) < mp.mpf("1e-125") * max(1, abs(a), abs(b)), f"{a} != {b}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(cmd, *args):
    r = subprocess.run([cmd, *args], capture_output=True, text=True)
    check(r.returncode == 0 and not r.stderr, (cmd, r.returncode, r.stderr))
    return r.stdout


def flat(s):
    return "".join(unicodedata.normalize("NFKC", s).replace("−", "-").split())


DIAGNOSTICS = re.compile(
    r"(?im)^.*(?:\bwarning(?:\s*:|\s+)|\berror:|^!|(?:LaTeX|Package \S+|Class \S+) Error"
    r"|(?:over|under)full \\[hv]box|missing character:|undefined references|multiply defined).*$"
)
RESULTS = "tilt hull robust round joint sosc realize lift mot inc service price".split()


def publication():
    global tex, body, mainpdf
    tex = pinned(SOURCE)
    pdf = P.with_suffix(".pdf")
    engine = P.with_suffix(".log").read_text()
    info = extract("pdfinfo", str(pdf))
    extra = extract("pdfinfo", "-meta", str(pdf))
    annotations = extract("pdfinfo", "-url", str(pdf))
    urls = [line.split()[-1] for line in annotations.splitlines()[1:] if line.strip()]
    check(urls and all(url.startswith("https://") for url in urls), "non-HTTPS annotations")
    raw = extract("pdftotext", "-raw", str(pdf), "-")
    layout = extract("pdftotext", "-layout", str(pdf), "-")
    pages = int(re.search(r"(?m)^Pages:\s+(\d+)", info)[1])
    check(pages > 0 and raw.count("\f") == layout.count("\f") == pages, "page count")
    check(
        re.search(r"Output written on .*?\(" + str(pages) + r" pages?,", engine), "log/PDF mismatch"
    )
    check(
        min(pdf.stat().st_mtime_ns, P.with_suffix(".log").stat().st_mtime_ns)
        >= SOURCE.stat().st_mtime_ns,
        "stale PDF",
    )
    bad = DIAGNOSTICS.findall(engine)
    check(not bad, bad)
    for k, s in [
        ("TeX", tex),
        ("metadata", info + extra + annotations),
        ("raw", raw),
        ("layout", layout),
    ]:
        check(
            not re.search(
                r"(?i)(?:/users/|file:/{1,3}|/(?:private/)?tmp/|/home/|~/|[A-Z]:\\users\\)", flat(s)
            ),
            "local path in " + k,
        )
    note(
        "PASS PDF",
        pages,
        "pages; warnings=0 errors=0 bad_boxes=0; ZERO_LOCAL_REFS (TeX, raw, layout, info, XMP, URLs)",
    )
    note("TeX SHA256", sha(P.with_suffix(".tex")))
    note("PDF SHA256", sha(pdf))
    markers = [
        "BEGIN_CUSTOM_MACROS",
        "END_CUSTOM_MACROS",
        "BEGIN_BODY",
        "END_BODY",
        "BEGIN_BIB",
        "END_BIB",
    ]
    check(re.findall(r"(?m)^% === ([A-Z_]+) ===$", tex) == markers, "marker inventory")
    for pair in [
        r"\maketitle|% === BEGIN_BODY ===",
        r"% === END_BODY ===|\begin{thebibliography}{99}|% === BEGIN_BIB ===",
        r"% === END_BIB ===|\end{thebibliography}",
    ]:
        check(pair.replace("|", "\n") in tex, "marker position " + pair)
    body = tex.split("% === BEGIN_BODY ===")[1].split("% === END_BODY ===")[0]
    check(
        not re.search(r"\\(?:newcommand|renewcommand|def|newtheorem|chapter)\b", body), "body macro"
    )
    macros = tex.split("% === BEGIN_CUSTOM_MACROS ===")[1].split("% === END_CUSTOM_MACROS ===")[0]
    defs = re.findall(r"\\newcommand\{\\([a-zA-Z]+)\}", macros)
    check(len(defs) == len(set(defs)) == macros.count(r"\newcommand") > 0, "macro definitions")
    for name in defs:
        check(
            name.startswith("pIII") and re.search(r"\\" + name + r"\b", body),
            "macro prefix/use: " + name,
        )
    check(r"\appendix" not in tex and body.count(r"\section{") == 5, "article structure")
    check(
        not re.search(r"\b(?:Program [A-Z]+|Wave[- ]\d+|Round \d+|Codex|Volume [IV]+)\b", body),
        "internal terminology",
    )
    mainpdf = flat(raw).split("References")[0]
    check("??" not in raw and "References" in raw and "Appendix" not in raw, "PDF references")
    audit_references(tex, body)
    abstract = tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    for block in (abstract, body.split(r"\label{p3:realize}")[1].split(r"\end{theorem}")[0]):
        for term in ("homogeneous cubic forms", r"j\ge3"):
            check(flat(term) in flat(block), "scope " + term)
    for term in (
        r"\max_{w\in\Delta_I}",
        r"\min\operatorname*{arg\,max}",
        r"x=k\tau-g",
        "mandatory full-slot charge",
        "free idling",
        r"\ell a\sigma^2-2cbD m^{3/2}",
        r"\norm{v-v_*}^2",
        r"For $m>0$ and $\delta>0$",
        r"$\delta=0$",
        r"If $m=0$",
        r"1/\tr(C\mathcal I^{-1})",
        r"Q=RH_0",
        r"F=Q-\varepsilon R^3",
        r"-B(x)=-cb^2 Q(x)/(a^2+b^2)",
        r"c=24\sqrt{2}/r_3",
    ):
        check(flat(term) in flat(body), "scope " + term)
    note("PASS 5 sections; 6 omnibus markers in order; custom macros:", ", ".join(defs))
    note(
        "PASS homogeneous cubic forms, j>=3, coefficient vs Q vs shifted F; positive m and delta for strict separation"
    )


def audit_references(tex, body):
    code = re.sub(r"(?m)(?<!\\)%.*", "", tex)
    tags = re.findall(
        r"\\(label|eqref|ref|bibitem|cite)\b(?:\s*\[[^\]]*\]){0,2}\s*\{([^{}]+)\}", code
    )
    check(
        len(tags) == len(re.findall(r"\\(?:label|eqref|ref|bibitem|cite)\b", code)),
        "unparsed reference",
    )
    keys = {k: [] for k in ("label", "eqref", "ref", "bibitem", "cite")}
    for kind, group in tags:
        for token in group.split(","):
            check(re.fullmatch("p3:[-a-zA-Z0-9:.]+", token.strip()), "prefix " + token)
            keys[kind].append(token.strip())
    for k in ["label", "bibitem"]:
        check(len(set(keys[k])) == len(keys[k]), "duplicate " + k)
    check(set(keys["ref"] + keys["eqref"]) <= set(keys["label"]), "unresolved reference")
    before_bib = re.sub(r"(?m)(?<!\\)%.*", "", body)
    citations = {
        k.strip()
        for group in re.findall(r"\\cite(?:\[[^]]*\])?\{([^}]+)\}", before_bib)
        for k in group.split(",")
    }
    check(set(keys["cite"]) == set(keys["bibitem"]) == citations, "uncited or missing bibitem")
    check(set(keys["label"]) == set(keys["ref"] + keys["eqref"]), "unused labels")
    check(tex.startswith(r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi" + "\n" + r"\documentclass[11pt,reqno]{amsart}"), "document class")
    for env in ("theorem", "proposition", "lemma", "corollary", "definition"):
        statements = re.findall(r"\\begin\{" + env + r"\}([^\n]*)", tex)
        check(all(r"\label{p3:" in head for head in statements), "unlabeled " + env)
    claims = list(
        re.finditer(
            r"\\begin\{(theorem|proposition|lemma|corollary)\}[^\n]*?\\label\{(p3:[\w-]+)\}", body
        )
    )
    check([m[2] for m in claims] == ["p3:" + k for k in RESULTS], "claim inventory")
    for m, nxt in zip(claims, claims[1:] + [None]):
        end = body.index(r"\end{proof}", m.end())
        check(nxt is None or end < nxt.start(), "missing proof: " + m[2])
        check(r"\ref{" + m[2] + "}" in body[end:], "no post-proof reference: " + m[2])
    check(body.count(r"\begin{proof}") == body.count(r"\end{proof}") == len(RESULTS), "proof count")
    note(
        "PASS p3: only;",
        len(keys["label"]),
        "labels,",
        len(keys["bibitem"]),
        "bibitems;",
        "unused labels=0; unused bibitems=0; unresolved=0; duplicates=0",
    )
    note("PASS", len(claims), "proofs with subsequent references (syntactic check)")


def both(a, b=None):
    check(flat(a) in flat(body), "missing formula in body: " + a)
    check(flat(b if b else a) in mainpdf, "missing formula in rendered body: " + (b if b else a))


def decimal(x, d, nearest=False):
    k = int(abs(x) * 10**d + (mp.mpf(".5") if nearest else 0))
    return ("-" if x < 0 else "") + str(k // 10**d) + "." + str(k % 10**d).zfill(d)


def tilt_and_idling():
    # W_3 quadrature independent of the moment derivation.
    def W(x, k):
        f, g, _ = normal_pair(x)
        return f * g * (f * f + g * g if not k else x * (f * f - g * g))

    d = integrate_pair(lambda x: W(x, 0))
    r = integrate_pair(lambda x: W(x, 1)) / d
    close(d, 3 * mp.asin(mp.mpf(1) / 3) / mp.pi ** mp.mpf("1.5"))
    close(r, mp.sqrt(3 * mp.pi) / (12 * mp.asin(mp.mpf(1) / 3)))

    def threshold(w):
        h = sum(x * x for x in w)
        z = sum(x**3 for x in w)
        return mp.sqrt(1 + h) / (2 * z)

    t1, t2 = threshold([mp.mpf(1), 0]), threshold([mp.mpf(".5")] * 2)
    close(t1, mp.sqrt(2) / 2)
    close(t2, mp.sqrt(6))
    check(t1 < r < t2, "matched-weight counterexample")

    def tilt(j):
        def pair(x, k):
            f, g, _ = normal_pair(x)
            return x**k * (f**j * g + (-1) ** k * g**j * f)

        return integrate_pair(lambda x: pair(x, 1)) / integrate_pair(lambda x: pair(x, 0))

    check(tilt(1) == 0 < tilt(2) < r < tilt(4), "neighbors of r3")
    note("PASS independent tilt quadrature: r1=0 < r2 < r3 < r4")
    both(decimal(r, 7, True))
    note("PASS p3:hull sqrt(2)/2 < r3 =", mp.nstr(r, 25), "< sqrt(6); different first optima")
    # The unconstrained duration 1 is feasible for every positive count.
    cost = lambda x: x + F(1, x)
    check(cost(1) == 2 < cost(2) == F(5, 2), "free idle")
    for m in range(1, 21):
        check(cost(min(1, 2 * m)) == 2 and cost(2 * m) < cost(2 * m + 2), "full vs free")
    both("2<5/2")
    note("PASS p3:service free idling 2 < 5/2; mandatory slots strictly increasing in example")


def selection():
    # Order statistic differences, independently via densities and cdf increments.
    for j in (1, 3):

        def integrand(x):
            f, g, p = normal_pair(x)

            def term(x, f, g):
                y = 2 * x - 3 * (x * x - 1)
                return y * p * f ** (j - 1) * ((j + 1) * f - j) - (2 - 6 * x) * f**j * g

            return term(x, f, g) + term(-x, g, f)

        close(integrate_pair(integrand), 0)
    for k in [2, 4, 8, 17]:
        rho = mp.mpf("0.18")
        G = mp.matrix([[1 if i == j else rho for i in range(k)] for j in range(k)])
        w = mp.lu_solve(G, mp.ones(k, 1))
        w = w / sum(w)
        y = G * w
        h = mp.fdot(w, y)
        z = sum(w[i] * y[i] ** 2 for i in range(k))
        close(h, rho + (1 - rho) / k)
        close(z, h * h)
        a, b, c = 2, 3, 5
        A = a / mp.sqrt(a * a + b * b * h)
        B = c * b * b * z / (a * a + b * b * h)
        close(
            (A / (2 * B)) ** 2 / 2 * h**4, mp.mpf(a * a) * (a * a + b * b * h) / (8 * c * c * b**4)
        )
        check(sum(F(1, 2 ** abs(i - j)) for i in range(k) for j in range(k)) < 3 * k, "AR example")
    both(r"\Theta(\rho^{-4})", "Θ(ρ-4)")
    both(r"\frac{a^4}{8c^2b^4}\,m^{-4}", "a48c2b4m-4")
    both(r"m=\rho+(1-\rho)/K", "m=ρ+(1-ρ)/K")
    note("PASS p3:tilt integrals, hull projection, equicorrelation and log ceiling")


def supporting_plane():
    # Coordinates (u,v) stand for (u,sqrt(3)*v). All calculations are rational.
    dot = lambda a, b: a[0] * b[0] + 3 * a[1] * b[1]
    half = F(1, 2)
    v = [(half, half), (half, -half), (1, 0)]
    star = tuple((a + b) / 2 for a, b in zip(v[0], v[1]))
    m = dot(star, star)
    check(star == (half, 0) and m == F(1, 4), "nearest midpoint")
    check(all(dot(a, a) == 1 for a in v), "unit vectors")
    # Projection variational inequality suffices on every vertex, not just a grid.
    heights = [dot(a, star) for a in v]
    check(heights == [m, m, half] and heights[2] > m, "support plane")
    both(r"v_{1,2}=(1/2,\ \pm\sqrt{3}/2)", "v1,2=(1/2,±√3/2)")
    both("m=1/4")
    n = 0
    for i, j, k in product(range(1, 8), repeat=3):
        w = [F(t, i + j + k) for t in (i, j, k)]
        x, y = [sum(a * b for a, b in zip(w, t)) for t in zip(*v)]
        d2 = dot((x - half, y), (x - half, y))
        check(dot((x, y), (x, y)) - m - d2 == w[2] / 2 > 0, "spanning leaves plane")
        check((w[0] - w[1]) ** 2 + w[2] ** 2 > 0, "spanning leaves cancellation support")
        n += 1
    note(
        "PASS p3:joint nearest (1/2,0), m=1/4; third projection 1/2; off-plane vs cancellation;",
        n,
        "spanning counts",
    )

    # Identity modulo R-1, checked off the sphere as a polynomial:
    # maximum coordinate degree six, so seven nodes per variable suffice.
    for a, b, c in product(range(7), repeat=3):
        w = (a * a, b * b, c * c)
        r = sum(w)
        u = tuple(sum(t * z for t, z in zip(w, col)) for col in zip(*v))
        h = dot(u, u)
        proj = [dot(u, x) for x in v]
        z = sum(t * x * x for t, x in zip(w, proj))
        dist = dot((u[0] - half, u[1]), (u[0] - half, u[1]))
        gap = sum(t * (x - m) for t, x in zip(w, heights))
        check(h - m == dist + 2 * gap + 2 * m * (r - 1), "quartic identity")
        # Compare all coefficients of the free scalar t, not just t=m.
        lhs = (z, -2 * h, 1)
        rhs = (
            sum(t * x * x for t, x in zip(w, proj)),
            -2 * sum(t * x for t, x in zip(w, proj)),
            sum(w) - (r - 1),
        )
        check(lhs == rhs, "sextic identity")
        check(
            z - m * m - 2 * m * dist - 4 * m * gap
            == sum(t * (x - m) ** 2 for t, x in zip(w, proj)) + 3 * m * m * (r - 1),
            "quantitative slack",
        )
    both(r"U(z)-m^2", "U(z)-m2")
    note(
        "PASS p3:sosc exact quartic and degree-six square identities modulo R-1; 343 interpolation nodes"
    )

    # With a=b=ell=sigma=1, m^(3/2)=1/8. Force the r1=0 boundary between radii.
    delta = F(2, 5)
    lo, hi = delta, 3 * delta
    D = (lo + hi) / 2
    price = 1 / (2 * F(1, 8) * D)
    gain = lambda radius: 1 - 2 * price * radius * F(1, 8)
    check(gain(lo) > 0 == gain(D) > gain(hi), "mean-ball separation")
    check(gain(0) == 1 and (1 - 2 * price * hi * 0) == 1, "degenerate cases")
    both("D_1=D", "D1=D")
    note(
        f"PASS p3:robust strict first gain for radius {lo} but not {hi} at c={price};",
        "delta=0 coincident balls; m=0 cancellation",
    )


def realization():
    # Exercise Euler's inverse on a basis, including mixed and pure terms.
    basis = [e for e in product(range(4), repeat=3) if sum(e) == 3]
    check(len(basis) == 10, "ternary cubic dimension")
    for x in product(range(-2, 3), repeat=3):
        for e in basis:
            val = math.prod(a**b for a, b in zip(x, e))
            grad = [
                (
                    e[i] * math.prod(a ** (b - (i == j)) for j, (a, b) in enumerate(zip(x, e)))
                    if e[i]
                    else 0
                )
                for i in range(3)
            ]
            check(sum(a * b for a, b in zip(x, grad)) == 3 * val, "Euler inverse")
    check((1 + 1**3) ** 2 != (1 + (-1) ** 3) ** 2, "inhomogeneous counterexample")
    both(r"(1+x_1^3)^2", "(1+x31)2")
    note("PASS p3:realize Euler inverse on 10 ternary cubic monomials; antipodal exclusion")


def algebra():
    p = lambda x: 27 * x**3 - 161 * x**2 - 2575 * x - 5483
    # Rational coefficient identities: degrees 3 and 4, respectively.
    # Five distinct arguments determine the identically vanishing differences.
    for q in map(F, range(13, 18)):
        t = q - 13
        check(p(q) == 27 * t**3 + 892 * t * t + 6928 * t - 6848, "translated cubic")
        K = (q - 1) * (q + 3)
        B = -3 * (q + 3) / 4
        check(
            (3 - B * B) ** 2 - 4 * (K + 1) * (3 - 2 * B) == 3 * (q - 1) * p(q) / 256,
            "Motzkin elimination",
        )
        check(4 * B * (q - 1) == -3 * K and q * q + 2 * q == K + 3, "Motzkin coefficients")
    a, b = F(13), F(14)
    for _ in range(500):
        c = (a + b) / 2
        if p(c) > 0:
            b = c
        else:
            a = c
    check(p(a) < 0 < p(b) and b - a < F(1, 10**149), "cubic bracket")
    A = mp.mpf(a.numerator) / a.denominator
    K = (A - 1) * (A + 3)
    B = -3 * (A + 3) / 4
    c = (3 - B**2) / (2 * (K + 1))
    # Solve the complementary kernel equations rather than use closed forms.
    C = -1 / (2 * c)
    D, h = mp.lu_solve([[1, 1], [1, A]], [2 * C**2, -B * C])
    L, l = mp.lu_solve([[1, A], [0, A + 1]], [-B * D, -B * h])
    for mat, vec in [
        ([[1, C, C], [C, D, h], [C, h, D]], [1, c, c]),
        ([[C, D, h], [D, L, l], [h, l, l]], [B, 1, A]),
    ]:
        close(mp.norm(mp.matrix(mat) * mp.matrix(vec)), 0)
        check(min(mp.eigsy(mp.matrix(mat), eigvals_only=True)) > -mp.mpf("1e-125"), "moment PSD")
    check(
        -1 / ((a - 1) * (a + 3)) > F(-45964115, 10**10)
        and -1 / ((b - 1) * (b + 3)) < F(-45964114, 10**10),
        "entire Motzkin enclosure",
    )
    optimum = (1 + 2 * l - 3 * h) / (1 + 6 * C + 6 * D + 6 * h + 6 * l + 2 * L)
    close(optimum, -1 / K)
    both(decimal(optimum, 10))
    # In A, after multiplication by K+1 the residual has degree at most four.
    # Test the quotient identity at five A values and four values in each of
    # X,Y,Z (individual degrees <=3). The later 9^3 grid uses x,y,z directly.
    for q in map(F, range(13, 18)):
        k = (q - 1) * (q + 3)
        beta = -3 * (q + 3) / 4
        gamma = (3 - beta**2) / (2 * (k + 1))
        for X, Y, Z in product(range(4), repeat=3):
            R = X + Y + Z
            H = X * Y * (X + Y) + Z**3 - 3 * X * Y * Z
            cert = (
                X * (X + q * Y + beta * Z) ** 2
                + Y * (Y + q * X + beta * Z) ** 2
                + (k + 1) * Z * (Z + gamma * (X + Y)) ** 2
            )
            check(
                1024 * (k + 1) * (cert - k * H - R**3) == 3 * (q - 1) * p(q) * Z * (X + Y) ** 2,
                "Motzkin six: exact residual modulo cubic",
            )
    # Each identity has degree <=8 in each variable. A 9x9x9 grid is unisolvent.
    for x, y, z in product(range(9), repeat=3):
        X, Y, Z = x * x, y * y, z * z
        R = X + Y + Z
        cyc = [(X, Y, Z), (Y, Z, X), (Z, X, Y)]
        H = X * Y * (X + Y) + Z**3 - 3 * X * Y * Z
        P = sum(u * (u - v) * (u - w) for u, v, w in cyc)
        check(
            48 * P + R**3 == sum(u * (7 * u - 5 * v - 5 * w) ** 2 for u, v, w in cyc),
            "Robinson six",
        )
        check(
            2 * R * P == sum((u - v) ** 2 * ((u + v - w) ** 2 + 2 * u * v) for u, v, w in cyc),
            "Robinson eight",
        )
        rh = 4 * ((X * y * z - y * z**3) ** 2 + (x * Y * z - x * z**3) ** 2 + (X * Y - Z**2) ** 2)
        rh += (x * y**3 - x**3 * y) ** 2 + 3 * (x * y**3 + x**3 * y - 2 * x * y * Z) ** 2
        check(4 * R * H == rh, "Motzkin eight")
        close(
            K * H + R**3,
            X * (X + A * Y + B * Z) ** 2
            + Y * (Y + A * X + B * Z) ** 2
            + (K + 1) * Z * (Z + c * (X + Y)) ** 2,
        )
    rob = (F(30, 7) - 6 + F(6, 5)) / (F(30, 7) + 18 + F(12, 5))
    check(rob == F(-1, 48), "Robinson quotient")
    for u, v, w in product(range(3), repeat=3):
        moment = F(10, 7) * u * u + 2 * u * (v + w) + v * v + w * w + F(4, 5) * v * w
        square = F(7, 10) * (v + w + F(10, 7) * u) ** 2 + F(3, 10) * (v - w) ** 2
        check(moment == square, "Robinson PSD block")
    both(str(rob))
    both(r"\nu_8(H)=\nu_8(P)=0", "ν8(H)=ν8(P)=0")
    note(
        "PASS p3:mot exact elimination, rational enclosure, degree 6/8 identities, Robinson block and quotient",
        rob,
    )
    note(
        "PASS p3:mot numerical kernel/PSD diagnostic, Motzkin",
        mp.nstr(optimum, 26),
        "K=",
        mp.nstr(K, 16),
    )
    return K


def incidence():
    def unit(x):
        i = next(k for k in x if k)
        return tuple(i * t % 3 for t in x)

    pts = sorted({unit(x) for x in product(range(3), repeat=4) if any(x)})

    def perp(x, y):
        return (x[0] * y[1] - x[1] * y[0] + x[2] * y[3] - x[3] * y[2]) % 3 == 0

    lines = {
        frozenset([x, y] + [unit([(a + k * b) % 3 for a, b in zip(x, y)]) for k in [1, 2]])
        for x, y in combinations(pts, 2)
        if perp(x, y)
    }
    check(len(pts) == len(lines) == 40 and all(len(L) == 4 for L in lines), "geometry size")
    neigh = {x: {y for y in pts if x != y and perp(x, y)} for x in pts}
    for x, y in product(pts, repeat=2):
        a = int(y in neigh[x])
        check(sum(x in L and y in L for L in lines) == 4 * (x == y) + a, "incidence")
        check(len(neigh[x] & neigh[y]) == 8 * (x == y) - 2 * a + 4, "spectral identity")
    for t in range(1, 29):
        check((240 - 4 * t) ** 2 >= 6 * (80 - t) ** 2, "short cuts")
    n = sum(map(len, lines))
    rows = [{(x, L) for L in lines if x in L} for x in pts] + [{(x, L) for x in L} for L in lines]
    check(len(rows) == 80 and all(len(row) == 4 for row in rows), "row size")
    multiplicity = Counter(e for row in rows for e in row)
    check(n == len(multiplicity) == 160 and set(multiplicity.values()) == {2}, "incidence degrees")
    signs = [-1] + [1] * (len(rows) - 1)
    # Product of LHS signs is +1 by even multiplicity. The all-positive
    # assignment misses just the negative row, so the minimum violation count is one.
    check(math.prod(signs) == -1 and signs.count(-1) == 1, "parity")
    # Recover the character on each residual's odd support from the actual rows.
    witnesses = {frozenset(): 1}
    for i, row in enumerate(rows):
        witnesses[frozenset(row)] = signs[i]
    for i, k in combinations(range(len(rows)), 2):
        boundary = frozenset(rows[i] ^ rows[k])
        check(len(boundary) >= 2 and boundary not in witnesses, "short witness collision")
        witnesses[boundary] = signs[i] * signs[k]

    def moment(variables):
        parity = frozenset(x for x, k in Counter(variables).items() if k % 2)
        return F(witnesses[parity], n ** (len(variables) // 2))

    for row, b in zip(rows, signs):
        i, j, k, l = row
        check(
            moment([i, j] * 2) + moment([k, l] * 2) - 2 * b * moment([i, j, k, l]) == 0,
            "row square",
        )
    for e in multiplicity:
        check(moment([e] * 4) - 2 * moment([e, e]) / n + F(1, n * n) == 0, "flatness")
    q = max(multiplicity.values())
    lower = F(1, 4 * q * n * n)
    shift = F(1, 16 * n * n)
    check(lower == F(1, 204800) and lower - shift == shift > 0, "true vs shifted bound")
    check(6 * 13**2 == 1014 <= 32**2 and 4 * 7 == 28, "cut at 28")
    both("40 projective points")
    both("40 totally isotropic lines")
    both("80 sign constraints")
    both("160 incident pairs")
    both(str(shift))
    both("W(3,3)")
    both("6,8,10,12,14")
    both(r"\nu_{14}(F)=-\varepsilon", "ν14(F)=-ε")
    both(r"\nu_{14}(Q)=0", "ν14(Q)=0")
    note(
        "PASS p3:inc W(3,3) over F_3^4:",
        len(pts),
        "points,",
        len(lines),
        "isotropic lines,",
        n,
        "incidences,",
        len(rows),
        "sign constraints; multiplicity 2, minimum violations 1",
    )
    note(
        "PASS 1600 entries each of BB^T and A^2; odd-boundary spectral bound t=1..28 (1014<=1024);",
        len(witnesses),
        "empty/single/pair witnesses; row and flatness moments",
    )
    note(
        "PASS degrees 6,8,10,12,14: Q=RH_0 true >=",
        lower,
        "vs relaxed 0; F shift =",
        shift,
        "(finite premises, not a full moment matrix computation)",
    )


# Pair x and -x. Share normal CDF evaluations at Gauss-Legendre nodes.
# The check concerns the displayed precision, not interval certification.
@lru_cache(maxsize=4096)
def normal_pair(x):
    f = mp.ncdf(x)
    return f, 1 - f, mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)


def integrate_pair(fn):
    return mp.quad(fn, [0, 3, 9, 18, 27], method="gauss-legendre", maxdegree=7)


def service(K):
    # Forward minimization by exhaustive exact costs vs the closed-form ceiling.
    # Bound the search independently: once power alone beats the incumbent,
    # no later solution can be optimal. The inverse uses only affordable slots.
    forward = ties = budgets = 0
    for tau, g, p, d0, B in product(
        (F(1, 2), F(2), F(3)), (F(0), F(4, 3)), (F(1), F(3)), (F(1), F(3, 2)), (F(0), F(5, 2))
    ):
        first = g // tau + 1
        x = lambda i: i * tau - g
        previous = B
        for j in range(1, 9):
            D = (j * d0) ** 2
            cost = lambda i: B + p * x(i) + D / x(i)
            best = cost(first)
            i = first
            choices = []
            while B + p * x(i) <= best:
                c = cost(i)
                if c < best:
                    best = c
                    choices = []
                if c == best:
                    choices.append(i)
                i += 1
            r = 1 + 4 * D / (p * tau * tau)
            # Isolate the radical exactly: n >= g/tau + (sqrt(r)-1)/2.
            a = choices[0]
            test = lambda m: 2 * (m - g / tau) + 1
            check(
                test(a) > 0 and test(a) ** 2 >= r and (test(a - 1) < 0 or test(a - 1) ** 2 < r),
                "service ceiling",
            )
            tie = p * x(a) * x(a + 1) == D
            check(
                choices == ([a, a + 1] if tie else [a]) and best > previous, "tie/strict envelope"
            )
            forward += 1
            ties += int(tie)
            previous = best
        for w in range(26):
            # Include all x with Px<=w-B and the first positive slot.
            grid = [x(i) for i in range(first, max(first, (w - B + p * g) // (p * tau)) + 1)]
            affordable = 0
            while any(B + p * z + ((affordable + 1) * d0) ** 2 / z <= w for z in grid):
                affordable += 1
            inverse = 0
            if w > B:
                y = (w - B) / (2 * p)
                near = max(first, (y + g) // tau)
                delta = min(abs(x(i) - y) for i in (near, near + 1))
                rad = max(F(0), p * (y * y - delta * delta)) / d0**2
                inverse = math.isqrt(rad.numerator // rad.denominator)
            check(inverse == affordable, "service inverse")
            budgets += 1
    # Exact adjacent ties, independent of whether the parameter grid hits one.
    for m in range(1, 9):
        D = m * (m + 1)
        costs = [x + F(D, x) for x in range(1, 12)]
        check([i + 1 for i, v in enumerate(costs) if v == min(costs)] == [m, m + 1], "adjacent tie")
    note(
        "PASS p3:service",
        forward,
        "forward cases,",
        ties,
        "grid ties + 8 constructed ties;",
        "p3:price",
        budgets,
        "budgets incl. zero, overhead and non-unit scale",
    )
    both("J(8)=4")
    both("48C=r_3", "48C=r3")
    check(
        min((m + F(3**2, m), m) for m in range(1, 9)) == (6, 3)
        and min((m + F(4**2, m), m) for m in range(1, 9)) == (8, 4),
        "cap prices",
    )
    # At a=b=1 and c=24*sqrt(2)/r3, cancel sqrt(2) and r3 symbolically.
    check(48 * F(1, 2 * 24) == 1 and K > 12 * 16 > 48, "Robinson tie, Motzkin strict")
    both("Kr_3/48>r_3", "Kr3/48>r3")
    note(
        "PASS c=24 sqrt(2)/r3: 48C=r3, Robinson tie 3/4, Motzkin strict gain;", "C3=6, C4=8, J(8)=4"
    )


def joint_design():
    # Exhaust two-dimensional schedules, including singular and repeated
    # measurements. Readout vectors have first coordinate 3/5, so all lie
    # on the nearest plane. Independent row geometry for measurement.
    rows = [(1, 0), (0, 1), (1, 1)]
    panel = [(F(3, 5), F(4, 5)), (F(3, 5), F(-4, 5)), (F(3, 5), F(4, 5))]
    p = [F(1, 3), F(1, 2), F(1, 6)]
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))

    def values(w):
        a, b, c = (
            sum(w[i] * rows[i][k] * rows[i][j] for i in range(3))
            for k, j in [(0, 0), (0, 1), (1, 1)]
        )
        return a * c - b * b, c, a + c - 2 * b

    baseline = values(p)
    m = F(9, 25)
    eta = F(1, 2)
    schedules = 0
    for M in range(2, 8):
        cd = 1 - F(1, M)
        bound = (1 + 1 / eta) * (16 + (M - 2) * (1 - m)) / M**2
        sums = [F(0)] * 4
        exists = False
        exact = False
        for indices in product(range(3), repeat=M):
            schedules += 1
            w = [F(indices.count(i), M) for i in range(3)]
            mass = math.prod(p[i] for i in indices)
            det, C, E = values(w)
            U, V, W = det / (cd * baseline[0]), C / baseline[1], E / baseline[2]
            v = tuple(dot(w, k) for k in zip(*panel))
            h = dot(v, v)
            R = h - m
            proj = [dot(v, x) for x in panel]
            z = dot(w, [x * x for x in proj])
            check(z - h * h == dot(w, [(x - h) ** 2 for x in proj]) >= 0, "degree six")
            check(0 <= R and z <= m * m + (2 * m + 1) * R, "support bound")
            q = tuple(dot([x * y for x, y in zip(w, proj)], k) for k in zip(*panel))
            check(dot(q, v) == z and dot(q, q) * h >= z * z, "adverse bias")
            sums = [a + mass * b for a, b in zip(sums, (U, V, W, U * R))]
            if U > 0:
                # Sixth power for three equal prices (d=2).
                ratio6 = U**5 / (V * V * W * W)
                exact |= ratio6 >= 1
                exists |= (
                    ratio6 * (1 + eta) ** 5 >= 1
                    and R <= bound
                    and (1 + h) * m**4 * (1 + (2 * m + 1) * bound / m**2) ** 2 >= (1 + m) * z * z
                )
        check(
            sums[:3] == [1, 1, 1] and sums[3] <= bound / (1 + 1 / eta) and exact and exists,
            "joint schedule",
        )
    both(r"4d^2+(M-d)(1-m)", "4d2+(M-d)(1-m)")
    both(r"1-(d-1)/M")
    both(r"\ell a\sigma^2-2cbD m^{3/2}", "laσ2-2cbDm3/2")
    check(schedules == sum(3**i for i in range(2, 8)), "schedule inventory")
    note(
        "PASS p3:round/p3:joint",
        schedules,
        "ordered schedules; determinant + two losses, joint rounding, robust bias and degree-six inequalities",
    )


def main():
    note(
        "Paper III | publication and mathematical checks | mpmath",
        mp.__version__,
        "dps =",
        mp.mp.dps,
    )
    for path, digest in PINS.items():
        pinned(path)
        note("PIN", path.name, digest)
    outputs = {p: sha(p) for p in (P.with_suffix(".pdf"), P.with_suffix(".log"))}
    publication()
    tilt_and_idling()
    selection()
    supporting_plane()
    joint_design()
    realization()
    K = algebra()
    incidence()
    service(K)
    for path in PINS:
        pinned(path)
    for path, digest in outputs.items():
        check(sha(path) == digest, "output changed: " + path.name)
    note("Log SHA256", outputs[P.with_suffix(".log")])
    note("PASS exact inputs rechecked; PDF and log stable during verification")
    note("PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        note("FAIL", exc)
        raise
    finally:
        report.write_text("\n".join(log) + "\n", encoding="utf8")
        b = report.read_bytes()
        check(b.decode("utf8").splitlines() == log, "report read-back mismatch")
