#!/usr/bin/env python3
"""Paper III: Gaussian selection, spherical certificates and full-slot prices."""
import argparse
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
    # Optional pure-Python fallback for the bundled macOS Anaconda installation.
    sys.path.append("/opt/anaconda3/lib/python3.13/site-packages")
    import mpmath as mp

base = Path(__file__).resolve().parent
P = base / "paper3_markov_causal_thermo"
SOURCE = P.with_suffix(".tex")
mainpdf = None  # loaded only by publication()

PINS = {SOURCE: "ade3f325b70530c6605fec8fc3ee34b4645ceb96e2f01b2887777041e32a8e1e"}


def pinned(path):
    check(path.is_file() and not path.is_symlink(), "missing or linked input: " + path.name)
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == PINS[path], "input SHA-256 mismatch: " + path.name)
    return data.decode("utf-8")


mp.mp.dps = 160


def note(*args):
    line = " ".join(map(str, args))
    print(line, flush=True)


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
RESULTS = "tilt hull robust round joint frontier sosc realize lift mot phase complete inc service price".split()


# SHA-256 manifest of the reviewed Poppler -raw statement spans and
# both entire extractions. Never regenerated during a verification.
SIGNED = {
    "tilt": "66becb86975a2ef503570edc571771c6b16fc4a3dd2e48d8c07f24956c2fbb50",
    "hull": "54ec5a029892e719e760b6a2e8924cf020a1f68ad525e6ca6d446dbd06621c99",
    "robust": "cd07c04f889dcea5ee98d0dae8cd2d8be1254f2bcc30cac16c00c0b0b6b8f34b",
    "round": "d08e59c030346a0aa0863c710c8f7e67a607818b0ef7be83cfa4b66dd31d9641",
    "joint": "664a01c573c10bd92b8d9652e7d699c94e843889519966199f3a9843dab268f9",
    "frontier": "3fb101fd040b356a51ceeda46c21a67ccffc22503d0f63b4b06007d95c29f609",
    "sosc": "b14f01a0bbd0c5d49c03c19fa5c379c1d8005c9447933d89d8609fa3d677df3e",
    "realize": "2cb0d5d6d4950e26a7f314b1f5c3ae41b53326cd6d8ea780ae750b10d91e1197",
    "lift": "50dacc7462043b1febdf0080257284e9fa8db6762084874025e76db7a68d94c9",
    "mot": "9772b18c90b4767a93bed8d9c113a00485b174976a96ea3f4ac54dcaded7dc52",
    "phase": "ea15e6a4be92b9c4dd0ade65a6313f9c6141b15457dce566575a31dfe168f7ab",
    "complete": "968d125b31a444e88728f0c0172cfb2f7d26ec923b4ed77cd6017ed548930e9d",
    "inc": "669c5f237dc340217c70e3ef844ab4b9711cf22f25a9d614d778be19de18c98a",
    "service": "a17788f893654b1ad2f87c6f5dd6a8d699599064f20a71748575c7388a0756a4",
    "price": "535a5ecf5feea734474f4166fdf181c23a4a6555211ce7cc4c9fb9f3bea32d74",
    "raw": "6c6f7dd2f9cc722c792887d764a6fbac3938e3d49b90c262ef276954b282fd1d",
    "layout": "1455221a1d67120dbffb9c2f8b0909173008c6095a3cb0681c0094f676343edd"
}


def digest(s):
    return hashlib.sha256(flat(s).encode("utf-8")).hexdigest()


def statements(raw):
    # Signed, unabridged spans: heading, every inline and displayed formula,
    # intervening prose and punctuation up to (but not including) Proof.
    blocks = re.findall(r"(?ms)^(?:Theorem|Lemma|Proposition) \d\.\d+ \(.*?(?=^Proof\.)", raw)
    check(len(blocks) == len(RESULTS), "statement boundaries")
    return dict(zip(RESULTS, blocks))


def signed_render(raw, layout):
    for name, span in statements(raw).items():
        check(digest(span) == SIGNED[name], "signed statement mismatch: " + name)
    check(digest(raw) == SIGNED["raw"], "whole raw extraction mismatch")
    check(digest(layout) == SIGNED["layout"], "whole layout extraction mismatch")


def sign_controls(raw, layout):
    blocks = statements(raw)
    # The original false pass changed only the raw text after U(z)-m^2.
    for tag, token, reverse in (("sosc", "≥", "≤"), ("phase", "≤", "≥"),
                                ("robust", "<", ">"), ("tilt", ">", "<")):
        block = blocks[tag]
        if tag == "sosc":
            check(re.search(r"U\(z\)\s*−\s*m2\s*≥\s*2m", block), "control anchor")
            pos = block.index(token, block.index("U(z)"))
        else:
            pos = block.index(token)
        pos += raw.index(block)
        mutant = raw[:pos] + reverse + raw[pos+1:]
        try:
            signed_render(mutant, layout)
        except ValueError as err:
            check(str(err) == "signed statement mismatch: " + tag, "wrong rejection")
        else:
            raise ValueError("reversed inequality accepted: " + tag)
    note("PASS NEGATIVE CONTROL: extracted ≥/≤/</> reversals rejected; includes U(z)-m^2")


def publication():
    global mainpdf
    pdf = P.with_suffix(".pdf")
    engine = P.with_suffix(".log").read_text()
    info = extract("pdfinfo", str(pdf))
    extra = extract("pdfinfo", "-meta", str(pdf))
    annotations = extract("pdfinfo", "-url", str(pdf))
    urls = [line.split()[-1] for line in annotations.splitlines()[1:] if line.strip()]
    check(urls and all(url.startswith("https://") for url in urls), "non-HTTPS annotations")
    raw = extract("pdftotext", "-raw", str(pdf), "-")
    layout = extract("pdftotext", "-layout", str(pdf), "-")
    signed_render(raw, layout)
    sign_controls(raw, layout)
    note("PASS RENDER: SHA-256 of", len(RESULTS), "complete signed statements + full raw/layout")
    check("SHUANG (YOYO) WU" in raw and "Bank of China" in raw, "rendered author/affiliation")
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
    mainpdf = flat(raw).split("References")[0]
    check("??" not in raw and "References" in raw and "Appendix" not in raw, "PDF references")


def source_checks():
    global tex, body
    tex = pinned(SOURCE)
    check(not re.search(r"(?i)(?:/users/|file:/{1,3}|/(?:private/)?tmp/|/home/|~/|[A-Z]:\\users\\)",
                        flat(tex)), "local path in TeX")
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
    audit_references(tex, body)
    body = re.sub(r"(?m)(?<!\\)%.*", "", body)
    abstract = tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    check("optimistic policy" in abstract, "policy not named")
    for block in (body.split(r"\label{p3:realize}")[1].split(r"\end{theorem}")[0],):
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
    note("PASS SYNTAX 5 sections; 6 omnibus markers in order; custom macros:", ", ".join(defs))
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
    check(tex.isascii() and tex.splitlines()[:2] == [
        r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi", r"\documentclass[11pt,reqno]{amsart}"
    ], "7-bit TeX, first-line guard and class")
    check(r"\author{Shuang (Yoyo) Wu}" in tex and r"\address{Bank of China}" in tex, "credit")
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
    if mainpdf is not None:
        check(flat(b or a) in mainpdf, "missing formula in rendered body: " + (b or a))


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

    close(tilt(2), mp.sqrt(3)/(2*mp.sqrt(mp.pi)))
    check(tilt(1) == 0 < tilt(2) < 4*r/5 < r < tilt(4), "neighbors of r3")
    note("PASS NUMERICAL independent tilt quadrature: r1=0 < r2 < r3 < r4")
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
    note("PASS NUMERICAL p3:tilt integrals, hull projection, equicorrelation and log ceiling")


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
    both(r"U(z)-m^2\ge 2m\,U(\norm{v-v_*}^2)", "U(z)-m2≥2mU(∥v-v∗∥2)")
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
    def D(k, s):
        if not k:
            return 0 if not s else 10**6
        a, b = divmod(s, k)
        return k*a*a+(2*a+1)*b

    def ok(i,j,e):
        return 4*(D(i,e)+D(40-i,4*j-e)) <= 24*j+j*j

    best = max(i+j for i in range(41) for j in range(41-i)
               for e in range(4*min(i,j)+1)
               if 4*(i+j)-2*e <= 30 and ok(i,j,e) and ok(j,i,e))
    check(best == 24 and 80-2*best > best, "cut-composition bound")
    note("PASS incidence refined integer cut test: 30 ->", best, "; degree 14 not sharp")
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
    both(r"c=30\sqrt{2}/r_3", "c=30√2/r3")
    check(F(48,60)==F(4,5) and F(1,2)<F(4,5)**2 and 1-F(60,48)==F(-1,4)
          and K>60, "strict count and fourth increment")
    note("PASS strict c=30 sqrt(2)/r3: Robinson T/r3=4/5, fourth gain=-d3/(4 sqrt(2)); 6 vs 8")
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
        bound = (1 + 1 / eta) * (4 + M - 2) * (1 - m) / M**2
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
            check(0 <= R and z <= m * m + (1 + m) * R, "support bound")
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
                    and (1 + h) * m**4 * (1 + (1 + m) * bound / m**2) ** 2 >= (1 + m) * z * z
                )
        check(
            sums[:3] == [1, 1, 1] and sums[3] <= bound / (1 + 1 / eta) and exact and exists,
            "joint schedule",
        )
    both(r"d^2(1-m)+(M-d)(1-m)", "d2(1-m)+(M-d)(1-m)")
    both(r"1-(d-1)/M")
    both(r"\ell a\sigma^2-2cbD m^{3/2}", "laσ2-2cbDm3/2")
    check(schedules == sum(3**i for i in range(2, 8)), "schedule inventory")
    note(
        "PASS p3:round/p3:joint",
        schedules,
        "ordered schedules; determinant + two losses, joint rounding, robust bias and degree-six inequalities",
    )


def exact_dual():
    # Reduce rational functions in the isolated real root modulo its cubic;
    # sign by rational interval Horner evaluation, never by an eigen-tolerance.
    import sympy as sp
    a = sp.Symbol("a")
    p = sp.Poly(27*a**3-161*a**2-2575*a-5483, a, domain=sp.QQ)
    lo, hi = sp.Rational(13), sp.Rational(14)
    for _ in range(96):
        m = (lo+hi)/2
        if p.eval(m) > 0:
            hi = m
        else:
            lo = m
    check(p.eval(lo) < 0 < p.eval(hi), "isolating interval")

    def red(x):
        n,d = sp.cancel(x).as_numer_denom()
        P = lambda f: sp.Poly(f,a,domain=sp.QQ)
        return (P(n)*P(d).invert(p)).rem(p).as_expr()

    def sign(x):
        x = red(x)
        if not x:
            return 0
        b = c = 0
        for z in sp.Poly(x,a).all_coeffs():
            terms = [r*s+z for r in (b,c) for s in (lo,hi)]
            b,c = min(terms),max(terms)
        check(b>0 or c<0, "undecided algebraic sign")
        return 1 if b>0 else -1

    K,B = (a-1)*(a+3), -3*(a+3)/4
    c = red((3-B**2)/(2*(K+1)))
    C = red(-1/(2*c))
    h = red(C*(-B-2*C)/(a-1))
    D,l = red(2*C*C-h),red(-B*h/(a+1))
    L = red(-B*D-a*l)
    # Assemble all entries by adding exponent triples, including cross-blocks.
    mono = [(i,j,3-i-j) for i in range(4) for j in range(4-i)]
    for name in ("Motzkin","Robinson"):
        def entry(e):
            if any(i%2 for i in e):
                return 0
            i,j,k = sorted(e[:2],reverse=True)+[e[2]]
            if name == "Robinson":
                return {6:sp.Rational(10,7),4:1,2:sp.Rational(2,5)}[max(e)]
            return {(0,0):1,(2,0):C,(4,0):D,(2,2):h,(6,0):L,(4,2):l}[i,j]

        mat = sp.Matrix(10,10,lambda i,j: entry(tuple(x+y for x,y in zip(mono[i],mono[j]))))
        ranks = []
        minors = 0
        parity = [tuple(x%2 for x in e) for e in mono]
        check(all(mat[i,j]==0 for i,j in product(range(10), repeat=2)
                  if parity[i]!=parity[j]), "cross parity")
        for pat in sorted(set(parity)):
            ids = [i for i,b in enumerate(parity) if b==pat]
            rank = 0
            for k in range(1,len(ids)+1):
                for sub in combinations(ids,k):
                    minors += 1
                    z = sign(mat.extract(sub,sub).det())
                    check(z>=0, "negative principal minor")
                    if z:
                        rank = k
            ranks.append(rank)
        check(ranks == [2,2,2,1] and minors==22, "dual ranks")
        X,Y,Z = sp.symbols("X Y Z")
        def functional(poly):
            return sum(v*entry(tuple(2*i for i in e))
                       for e,v in sp.Poly(poly,X,Y,Z).terms())
        normal = functional((X+Y+Z)**3)
        H = X*Y*(X+Y)+Z**3-3*X*Y*Z
        P = sum(x*(x-y)*(x-z) for x,y,z in ((X,Y,Z),(Y,Z,X),(Z,X,Y)))
        obj = K*functional(H) if name=="Motzkin" else 48*functional(P)
        check(sign(normal)==1 and red(obj+normal)==0, "exact complementarity")
        note("PASS EXACT",name,"10x10 cubic block; 22 principal minors, ranks",ranks,
             "positive normalizer, exact shifted value 0")


def phase():
    both(r"\alpha+[\lambda(f\lambda+\alpha)+2\gamma]u+3\lambda\gamma u^2=0",
         "α+[λ(fλ+α)+2γ]u+3λγu2=0")
    both(r"{f\sqrt{1+2\lambda u}}", "f√1+2λu")
    both(r"\operatorname{conv}\{(s,s^2):s\in[1/3,1/2]\cup\{1\}\}",
         "conv{(s,s2):s∈[1/3,1/2]∪{1}}")
    both(r"H+1/K=(H+R^3/K)+(1-R)(1+R+R^2)/K", "H+1/K=(H+R3/K)+(1-R)(1+R+R2)/K")
    import sympy as sp
    x,y,u,m,t,lam,theta,k = sp.symbols("x y u m t lam theta k")
    z = 1-x-y
    w = (x,y,z)
    D = sum((v-sp.Rational(1,3))**2 for v in w)
    E = sum(v*(v-sp.Rational(1,3))**2 for v in w)
    cyc = ((x,y,z),(y,z,x),(z,x,y))
    P = sum(a*(a-b)*(a-c) for a,b,c in cyc)
    check(sp.expand(P-3*E+D/2)==0 and
          sp.expand(sum(a*(b-c)**2 for a,b,c in cyc)-2*D+3*E)==0, "group identities")
    check(sp.expand(sum(a*(7*a-5*b-5*c)**2 for a,b,c in cyc)-1-48*P)==0,
          "shifted contrast")
    R = sp.Symbol("R")
    check(sp.expand(R**3+(1-R)*(1+R+R**2))==1, "ball multiplier")
    f = (1-theta)*m**2+theta*k
    l = 2*m*t-m**2*lam
    alpha,gamma = (1-theta)*l-24*theta*k,(1-theta)*t*t+144*theta*k
    q = (1-theta)*sum(v*(m+t*(v-sp.Rational(1,3)))**2 for v in w)+theta*k*(1+lam*D+48*P)
    check(sp.expand(q-f*(1+lam*D)-alpha*D-gamma*E)==0, "continuum denominator")
    a = f*(1+lam*u)+alpha*u+gamma*u*u
    check(sp.expand((1+2*lam*u)*sp.diff(a,u)-lam*a-alpha
                    -(lam*(f*lam+alpha)+2*gamma)*u-3*lam*gamma*u*u)==0, "phase derivative")
    check(sp.cancel(alpha.subs(theta,l/(l+24*k)))==0, "phase crossing")
    s = u+sp.Rational(1,3)
    A,B,C = s*s/3,(s-s*s)/6,(1-s)*(1-2*s)/6
    mat = sp.Matrix([[A,B,B],[B,B,C],[B,C,B]])
    change = sp.Matrix([[1,1,1],[1,0,0],[0,1,-1]])
    target = sp.Matrix([[1,s,0],[s,s*s,0],[0,0,(1-s)*(3*s-1)]])/3
    check((change*mat*change.T-target).applyfunc(sp.expand)==sp.zeros(3), "attaining blocks")
    check(sp.expand(3*A+18*B+6*C-1)==0 and sp.expand(3*A+6*B-s)==0, "radius")
    check(sp.expand(3*A-2*s/3+sp.Rational(1,9)-u**2)==0, "boundary e=u^2")
    check(sp.expand(3*s**2-5*s/2+sp.Rational(1,2)-3*(s-sp.Rational(5,12))**2
                    +sp.Rational(1,48))==0, "Robinson support")
    check([v.subs(u,sp.Rational(1,12)) for v in (A,B,C)] ==
          [sp.Rational(25,432),sp.Rational(35,864),sp.Rational(7,432)], "Robinson orbits")
    m0,th = F(99,100),F(999,1000)
    t0 = 3*(1-m0)/2
    f0 = (1-th)*m0**2+th/48
    b0 = (1-th)*(m0+t0/12)**2+th*t0/(2*(1+m0)*48*12)
    check(F(3,4)**2 < (1+m0)/2/(60*f0)**2 < F(4,5)**2 and
          b0 < F(1,500) and (60*b0)**2 < (1+m0)/2, "strict interior purchase")
    for M in range(1,61):
        val = min(sum((3*v-M)**2 for v in (i,j,M-i-j))
                  for i in range(M+1) for j in range(M-i+1))
        check(val==(6 if M%3 else 0), "balanced counts")
    both(r"\theta_*=\frac{l}{l+24\kappa}", "θ∗=ll+24κ")
    both(r"M\ge192d", "M≥192d")
    note("PASS EXACT A: shifted contrast, derivative, attaining moments, strict interior;",
         "Robinson support and orbits; ball multiplier identity")
    note("PASS EXACT lattice minima for M=1..60; multiples of three separated")


def score_clock():
    # Reference: form G w directly, then compute T^2 from A and B of Lemma 2.1.
    # Units r2: give (c*r2)^2, so even the calibration price stays rational.
    gram = ((1, 0), (0, 1))
    p = (F(1, 2),)*2

    def reference(w, a, b, price2):
        gw = [sum(v*t for v,t in zip(row,w)) for row in gram]
        h = sum(v*t for v,t in zip(gw,w))
        z = sum(v*v*t for v,t in zip(gw,w))
        variance = a*a+b*b*h
        A2, B2 = a*a/variance, price2*(b*b*z/variance)**2
        return h, z, A2/(4*B2)

    def reduced(m, a, b, x, D):
        chi = b*b*m/(a*a+b*b*m)
        return (1+D)**2/(1+chi*x)

    def recovered(n, ratio2, margin2=None):
        # margin2=(1+delta)^2, never formed at r1=0.
        return n == 2 or ratio2 < margin2

    # From r2/r3 < 1/sqrt(2), all these positive squared clocks are below r3^2.
    def first(t2):
        check(0 < t2 < 2, "clock bracket")
        return 2 if t2 <= 1 else 3

    price2 = F(25,16)**2 * F(3,2)
    w = (F(2,3), F(1,3))
    m, zp, star = reference(p,1,1,price2)
    h, z, actual = reference(w,1,1,price2)
    x, D = (w[0]-w[1])**2, 3*(w[0]-w[1])**2
    true, old = reduced(m,1,1,x,D), (1+D)**2/(1+x)
    check((m,zp,h,z,x,D)==(F(1,2),F(1,4),F(5,9),F(1,3),F(1,9),F(1,3)),
          "score Gram fixture")
    check(min(v/t for v,t in zip(w,p))==F(2,3)>F(1,2), "coordinate price")
    check(old==F(8,5)<star==(1+F(7,25))**2<true==star/actual==F(12,7),
          "score variance reversal")
    check((first(star),first(star/old),first(actual))==(3,3,2)
          and not recovered(3,true,star), "three versus two")
    # Move the price just across the left tie and hit the right tie at T*=r2.
    tiny = F(1,10**30)
    for target, keep in ((true-tiny,False),(true,False),(true+tiny,True),
                         (1-tiny,True),(F(1),True),(1+tiny,False)):
        _,_,tw = reference(w,1,1,price2*star/target)
        n = first(target)
        check((first(tw)==n)==keep and recovered(n,true,target if n>2 else None)==keep,
              "strict left margin / n=2")
    # Algebraic cross-check with free m, x, D and signal/noise coefficients.
    import sympy as sp
    ma,xa,da,a,b,c = sp.symbols("m x D a b c", positive=True)
    def T2(h,z):
        return a**2*(a**2+b**2*h)/(2*c*b**2*z)**2
    raw = T2(ma,ma**2)/T2(ma*(1+xa),ma**2*(1+da))
    check(sp.cancel(raw-reduced(ma,a,b,xa,da))==0, "symbolic clock normalization")
    count = different = 0
    for a,b,M in product((1,2,7),(1,2,7),range(2,21)):
        # Calibrate T_* / r2 = 32/25 independently at each signal scale.
        cost = reference(p,a,b,F(1))[2]/star
        for i in range(1,M):
            w = (F(i,M),F(M-i,M))
            h,z,tw = reference(w,a,b,cost)
            # Centered directions are +1 and -1, so W=y^2 and rho=1.
            x = (w[0]-w[1])**2
            D = 2*x+x
            ratio2 = reduced(m,a,b,x,D)
            lower = (1+D)**2/(1+x)
            check(h==m*(1+x) and z==m*m*(1+D) and ratio2==star/tw,
                  "clock vs Gram")
            check((lower<ratio2<(1+D)**2 if x else lower==ratio2==1)
                  and (1+x)**3<=ratio2, "clock sandwich")
            check(recovered(3,ratio2,star)==(first(tw)==3), "left clock decision")
            different += lower != star/tw
            count += 1
    check((count,different)==(1710,1620), "clock grid coverage")
    note("PASS EXACT B clock: 8/5 < 1024/625 < 12/7; old 3, actual 2; price >=2/3;",
         "left tie loses, right tie retained, n=2; Gram mismatches 0/1710 (noise-only 1620)")


def budget_edges(d,rho,delta):
    # Independent oracle: each entry is (power, term**power).
    q = (rho+rho*rho)/delta
    H = ((1,F(d)), (1,rho/delta), (2,d*d*rho/delta), (3,d**3*rho**2/delta))
    H0 = ((1,F(d)), (1,q), (2,d*d*q))

    def ceiling(power, value, scale):
        target = value*scale**power
        lo,hi = 0,1
        while hi**power < target:
            hi *= 2
        while hi-lo>1:
            mid = (lo+hi)//2
            if mid**power < target:
                lo = mid
            else:
                hi = mid
        check(lo**power < target <= hi**power, "integer ceiling")
        return hi

    return tuple(tuple(ceiling(k,v,s) for k,v in terms)
                 for terms,s in ((H,F(32)),(H0,F(32)),(H,F(1,4))))


def frontier():
    both(r"M\ge H/4","M≥H/4")
    both(r"M\ge32H_0","M≥32H0")
    both(r"4M<d","4M<d")
    both(r"x=\rho\norm y^2","x=ρ∥y∥2")
    both(r"Only for $n\ge3$ define the relative left margin", "Onlyforn≥3definetherelativeleftmargin")
    both(r"T=\frac{as}{2cb^2z}", "T=as2cb2z")
    both(r"T(w)=a\sqrt{a^2+b^2h}/(2cb^2z)", "T(w)=a√a2+b2h/(2cb2z)")
    both(r"\chi=b^2m/(a^2+b^2m)", "χ=b2m/(a2+b2m)")
    both(r"h=m(1+x),\qquad D:=\frac{z}{m^2}-1=2x+\rho^2 W",
         "h=m(1+x),D:=zm2-1=2x+ρ2W")
    both(r"\frac{T_*}{T(w)}&=\frac{z}{m^2}\sqrt{\frac{a^2+b^2m}{a^2+b^2h}}"
         r"=\frac{1+D}{\sqrt{1+\chi x}}", "T∗T(w)=zm2ra2+b2ma2+b2h=1+D√1+χx")
    both(r"\frac{1+D}{\sqrt{1+x}}&\le\frac{T_*}{T(w)}\le1+D",
         "1+D√1+x≤T∗T(w)≤1+D")
    both(r"\delta=\frac{\Delta_T}{r_{n-1}},\qquad"
         r"L(T(w))=n\ \Longleftrightarrow\ \frac{T_*}{T(w)}<1+\delta",
         "δ=∆Trn-1,L(T(w))=n⇐⇒T∗T(w)<1+δ")
    both(r"\delta>\frac{1+2x+\rho^2 f^3/4}{\sqrt{1+x}}-1\ge \rho^2 f^3/8",
         "δ>1+2x+ρ2f3/4√1+x-1≥ρ2f3/8")
    score_clock()
    upper = 4*(F(1,32)+F(1,32**2))+F(1,32**2)+F(1,32**3)
    crude = 2*(F(1,32)+F(1,32**2))
    check(upper==F(4257,32768)<F(1,4) and crude==F(33,512)<F(1,4)
          and F(2,3)+upper<1 and F(31,32)*F(2,3)>F(1,2), "Markov slack")
    cases = positive = generic = below = named_hits = 0
    isolated = [0]*4
    active = [set(),set()]
    params = list(product((2,5,11), (F(1,4),F(1),F(7),F(81)),
                          (F(1),F(1,8),F(1,100))))
    params += [(1024,F(2**18),F(2,5))]
    for d,rho,delta in params:
        H,H0,floor = budget_edges(d,rho,delta)
        budgets = {1,d-1,d,12,32,128,4096,1000000}
        if d==1024:
            budgets.add(2**20)
        for j,edges in enumerate((H,H0,floor)):
            if j<2 and edges.count(max(edges))==1:
                active[j].add(edges.index(max(edges)))
            for edge in edges:
                budgets.update((edge-1,edge,edge+1))
        for M in sorted(budgets-{0}):
            cases += 1
            cov = (M>=32*d, M*delta>=32*rho, M*M*delta>=32**2*d*d*rho,
                   M**3*delta>=32**3*d**3*rho**2)
            general = (M>=32*d, M*delta>=32*(rho+rho**2),
                       M*M*delta>=32**2*d*d*(rho+rho**2))
            low = (4*M<d, 4*M*delta<rho, (4*M)**2*delta<d*d*rho,
                   (4*M)**3*delta<d**3*rho**2)
            check(cov==tuple(M>=e for e in H) and general==tuple(M>=e for e in H0),
                  "sufficient ceiling flags")
            check(low==tuple(M<e for e in floor), "necessary ceiling flags")
            if sum(low)==1:
                isolated[low.index(True)] += 1
            below += any(low)
            if M<d:
                check(not (all(cov) or all(general)), "rank below d")
                continue  # no full-rank schedule; do not form a frequency > 1
            S = F(d*d+M,M*M)
            refined = 4*rho*S+rho**2*(F(1,M*M)+F(d**3,M**3))
            unrestricted = (2*rho+rho**2)*S
            # Substitute omega=1/rho into the W bound, separately from the code above.
            check(refined==2*rho*S+rho**2*(2*S/rho+F(M+d**3,M**3)),
                  "refined mean identity")
            check(unrestricted==rho*(2+rho)*(F(1,M)+F(d,M)**2), "general mean identity")
            if all(cov):
                positive += 1
                check(refined<=upper*delta, "covariance sufficient budget")
            if all(general):
                generic += 1
                check(unrestricted<=crude*delta, "unrestricted sufficient budget")
            k = d-1
            N = max(2*M,math.ceil(1+rho))
            limit = min(F(1,4*N),1/(2*k*(1+rho)))
            named = d==1024 and M==2**20
            eps = F(1,10**10) if named else limit/10**8
            for mass in (limit,eps):
                r = k*mass
                bulk = (1-r)/N
                check(0<mass<=limit and mass<bulk<F(1,M) and r<=F(k,8*M),
                      "Hamilton drops rare rows")
                check(max(r/(1-r),F(1,N-1))*rho<=1, "covariance")
                f = F(k,M)
                y = (f-r)/(1-r)
                check(y>=f/2 and f*y*y>=f**3/4, "rare cubic obstruction")
                simplex = F(N-M,M*(N-1))
                check(simplex==(F(N,M)-1)/(N-1)>=F(1,2*M), "simplex obstruction")
                terms = (3*rho/(4*M),3*rho*y*y/2,rho**2*f**3/8)
                check(terms==(3*rho*F(1,2*M)/2,3*rho*(f-r)**2/(2*(1-r)**2),
                              (rho*f)**2*f/8), "independent witness terms")
                if any(low):
                    check(max(terms)>=delta, "necessary budget")
                if named:
                    named_hits += 1
                    check(low==(False,False,False,True) and terms[0]==F(3,16)
                          and terms[1]<=3*rho*f*f/2==F(3139587,8388608)<delta
                          and terms[2]==F(1070599167,134217728)>delta, "cubic alone")
    check(active==[set(range(4)),set(range(3))] and all(isolated)
          and positive and generic and below and named_hits==2, "independent budget coverage")
    note("PASS EXACT B finite budgets:",cases,"32H/32H0 passes",positive,generic,
         "below H/4",below,"isolated rank/simplex/quadratic/cubic",isolated)
    note("PASS EXACT B cubic alone: d=1024 M=2^20 rho=2^18 delta=2/5 eps=1e-10;",
         "3/16 and 3139587/8388608 < 2/5 < 1070599167/134217728")


def filter_histograms():
    # For d=3 the last slot type alone measures coordinate 3. Both losses
    # are supported in the first two coordinates: e1 and (1,1,0).
    def compositions(M,n):
        if n==1:
            yield (M,)
        else:
            for i in range(M+1):
                for rest in compositions(M-i,n-1):
                    yield (i,)+rest

    for d,M in ((2,40),(3,5),(3,24)):
        rare = F(1,10**6)
        p = (F(1,3),F(1,2),F(1,6)) if d==2 else (F(1,3),F(1,2),F(1,6)-rare,rare)
        eta = {40:F(3,4),24:F(9,10),5:F(2)}[M]
        m = F(9,25)
        cd = math.prod(1-F(i,M) for i in range(d))
        cm = cd/(1-F(d-1,M))
        bound = (1+1/eta)*(d*d+M-d)*(1-m)/M**2
        prices = [(1,0,0),(0,1,0),(0,0,1),(0,1,2),(3,2,1)]
        def minors(w):
            a,b,c = w[:3]
            extra = w[3] if d==3 else F(1)
            return ((a*b+a*c+b*c)*extra,(b+c)*extra,(a+b)*extra)

        ref = minors(p)
        data = []
        for n in compositions(M,len(p)):
            w = tuple(F(i,M) for i in n)
            det,v,w2 = minors(w)
            U,V,W = det/(cd*ref[0]),v/(cm*ref[1]),w2/(cm*ref[2])
            # Independent evaluation of h,z from the two group projections.
            y = 1-2*w[1]
            h = m+(1-m)*y*y
            z = sum(mass*(m+sgn*(1-m)*y)**2 for mass,sgn in ((1-w[1],1),(w[1],-1)))
            R = h-m
            check(z==m*m+(1+m)*R, "collinear support identity")
            dist = R<=bound
            tilt = (1+h)*(m*m+(1+m)*bound)**2 >= (1+m)*z*z
            check(not dist or tilt, "distance implies tilt test")
            if d==3:
                check(not U or n[3]>0, "rank without rare row")
            data.append((n,U,V,W,R,dist,tilt))
        check(len(data)==math.comb(M+len(p)-1,len(p)-1), "complete histograms")
        if d==3:
            flo = [int(M*x) for x in p]
            for i in sorted(range(4),key=lambda i: flo[i]-M*p[i])[:M-sum(flo)]:
                flo[i] += 1
            check(not flo[-1] and not minors(flo)[0], "ordinary rounding rare loss")
            note("RARE p_min=1e-6 M=",M,"largest remainder",tuple(flo),"rank deficient")
        for powers in prices:
            a,b,c = powers
            exponent = a+d*(b+c)
            passed = Counter()
            first = {}
            rank_fail = {}
            for n,U,V,W,R,dist,tilt in data:
                full = U>0
                price = relaxed = combined = False
                if full:
                    # Raise F(J)/(K F(I)) to d*sum(powers); no roots/tolerances.
                    ratio = U**exponent/(V**(d*b)*W**(d*c))
                    price = ratio>=1
                    relaxed = ratio*(1+eta)**exponent>=1
                    z0 = (a+d*(b*V+c*W))/(exponent*U)
                    combined = z0+(1+eta)*R/bound<=1+eta
                joint = relaxed and dist and tilt
                check(not combined or joint, "combined implies joint")
                for label,ok in (("rank",full),("price",price),("relaxed",relaxed),
                                 ("R",dist),("T",tilt),("combined",combined),("joint",joint)):
                    passed[label] += int(ok)
                    first.setdefault((label,ok),n)
                    if full and not ok:
                        rank_fail.setdefault(label,n)
            check(passed["price"] and passed["combined"] and passed["joint"], "missing witness")
            check(all(0<count<len(data) for count in passed.values()), "vacuous filter")
            check({"R","T","combined","joint"} <= rank_fail.keys(),"no full-rank selection failure")
            if d==2:
                check({"price","relaxed"}<=rank_fail.keys(), "price tests vacuous on full rank")
            if M>=24:
                check(passed["T"]>passed["R"], "T vs R filter not distinguished")
            note("HIST", "d="+str(d),"M="+str(M),"powers="+str(powers),
                 "eta="+str(eta),"total="+str(len(data)),"R_M="+str(bound),
                 " ".join(f"{key}={val}/{len(data)-val}" for key,val in passed.items()))
            note("  witnesses pass/fail",
                 " ".join(f"{key}:{first.get((key,True))}/{rank_fail.get(key,first.get((key,False)))}" for key in passed))
    note("PASS EXACT non-vacuity enforced at M=40, 5 and 24; full-rank failures shown when possible")


def main(argv=None):
    global mainpdf
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source-only", action="store_true", help="check source and math only")
    mode.add_argument("--full-release", action="store_true", help="require PDF and log too")
    args = parser.parse_args(argv)
    files = (P.with_suffix(".pdf"), P.with_suffix(".log"))
    present = [p.exists() or p.is_symlink() for p in files]
    full = args.full_release or (not args.source_only and any(present))
    mainpdf = None
    note("Paper III |", "publication and mathematical checks" if full else "SOURCE ONLY",
         "| mpmath", mp.__version__, "dps =", mp.mp.dps)
    source_checks()
    note("PIN", SOURCE.name, PINS[SOURCE])
    if full:
        check(all(p.is_file() and not p.is_symlink() for p in files),
              "full release requires regular PDF and log")
        outputs = {p: sha(p) for p in files}
        publication()
    else:
        note("SKIP publication: PDF, log, metadata and Poppler NOT checked")
    tilt_and_idling()
    selection()
    supporting_plane()
    joint_design()
    filter_histograms()
    phase()
    frontier()
    exact_dual()
    realization()
    K = algebra()
    incidence()
    service(K)
    for path in PINS:
        pinned(path)
    if full:
        for path, digest in outputs.items():
            check(sha(path) == digest, "output changed: " + path.name)
        note("Log SHA256", outputs[files[1]])
        note("PASS exact inputs rechecked; PDF and log stable during verification")
    else:
        check(args.source_only or not any(p.exists() or p.is_symlink() for p in files),
              "publication inputs appeared during verification")
        note("PASS source pin rechecked; SOURCE ONLY, no publication attestation")
    note("Finite and symbolic checks are not a proof of all theorems or a review score.")
    note("PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        note("FAIL", exc)
        raise
