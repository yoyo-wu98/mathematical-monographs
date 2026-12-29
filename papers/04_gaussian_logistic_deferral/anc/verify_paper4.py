#!/usr/bin/env python3
"""Standalone checks of the logistic-deferral article. Run with Python 3 and mpmath."""
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from math import comb, factorial
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile
import unicodedata

try:
    import mpmath as mp
except ModuleNotFoundError:
    raise SystemExit("Install mpmath in the interpreter used to run this script.")

# Public arXiv layout: reconstruct the PDF and log away from the source.
STEM = "gaussian_logistic_deferral"
_release = Path(__file__).resolve().parent
if _release.name == "anc":
    _release = _release.parent
_source = _release / (STEM + ".tex")
if not _source.is_file() or _source.is_symlink():
    raise FileNotFoundError(_source)
_build = tempfile.TemporaryDirectory(prefix="verify-")
HERE = Path(_build.name)
(HERE / _source.name).write_bytes(_source.read_bytes())
subprocess.run(["tectonic", "--keep-logs", _source.name], cwd=HERE, check=True)
TITLE = "Gaussian Characterization by One-Step Logistic Deferral"
CHEN_PARIS = "https://doi.org/10.7153/mia-2017-20-64"
NAMES = "cutoff budget tanh rigidity jet bimodal finite orientation student".split()
mp.mp.dps = 120
M = mp.mpf


def need(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, reason, tol="1e-95"):
    need(abs(actual - expected) <= M(tol), f"{reason}: {actual} vs {expected}")


def show(x):
    return mp.nstr(x, 21)


def number(rational):
    return M(rational.numerator) / rational.denominator


def compact(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s).replace("−", "-"))


def run(*args, cwd=HERE):
    job = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if job.returncode or job.stderr:
        raise RuntimeError((args, job.returncode, job.stdout, job.stderr))
    return job.stdout


def in_print(name, s):
    local = r"(?i)/(?:users|home|tmp|private|opt|var/folders|mnt/data)/|file:|~/|\b[a-z]:\\(?:users|temp|windows)\\|(?:\.\./)+"
    leak = r"(?i)exp[_]wave|paper[\s~]*(?:I{3}|3)|of this series|volume\s+IV\b|\bL\s*[_]?\s*\{?[023]\}?(?!\d)"
    for v in [s, compact(s)]:
        for pattern in (local, leak):
            bad = re.search(pattern, v)
            need(not bad, f"{name}: local path or series leak: {bad}")


def builds(d):
    src, pdf, log = [d / (STEM + ext) for ext in (".tex", ".pdf", ".log")]
    tex, transcript = src.read_text(encoding="utf8"), log.read_text(encoding="utf8")
    info = run("pdfinfo", pdf)
    meta = run("pdfinfo", "-meta", pdf)
    links = run("pdfinfo", "-url", pdf)
    plain = run("pdftotext", pdf, "-")
    layout = run("pdftotext", "-layout", pdf, "-")
    pages = int(re.search(r"(?m)^Pages:\s+(\d+)", info)[1])
    need(pages == len(layout.rstrip("\f").split("\f")), "pages")
    need(tex.count(TITLE) == 2 and re.search(r"(?m)^Title:\s+" + re.escape(TITLE) + r"\s*$", info)
         and compact(layout).upper().startswith(compact(TITLE).upper()), "title mismatch")
    need("Output written on " + STEM + ".xdv (" + str(pages) + " pages," in transcript,
         "incomplete build")
    need(min(pdf.stat().st_mtime_ns, log.stat().st_mtime_ns) >= src.stat().st_mtime_ns,
         "stale build; recompile")
    # infwarerr describes itself as providing 'info/warning/error messages'.
    messages = transcript.replace("Providing info/warning/error messages", "")
    pattern = (r"(?im)\bwarning(?:s)?\b|^!|(?:LaTeX|Package \S+|Class \S+) Error:|^error:"
               r"|missing character:|emergency stop|fatal error|(?:over|under)full\s+\\[hv]box"
               r"|undefined (?:references?|citations?)|multiply defined|rerun to get")
    bad = re.search(pattern, messages)
    need(not bad, f"build diagnostics: {bad}")
    need(not re.search(r"\?\?|�", plain + layout), "unresolved PDF text")
    fonts = run("pdffonts", pdf).splitlines()[2:]
    need(fonts and all(re.search(r"\byes\s+(?:no|yes)\s+(?:yes|no)\s+\d+\s+\d+\s*$", f)
                       for f in fonts), "non-embedded font")
    for name, data in [("TeX", tex), ("text", plain), ("layout", layout),
                       ("metadata", info + meta), ("links", links)]:
        in_print(name, data)
    for eq in ("4.33.E3", "4.36.E2"):
        need("https://dlmf.nist.gov/" + eq in links, "missing NIST hyperlink")
    need(CHEN_PARIS in links, "missing Chen–Paris DOI hyperlink")
    for term in ("ImportedTheorem(ChenandParis", "Theorem2,Eqs.(12)–(14)", "1003–1016",
                 "Coefficienttranslation", "distinctabsoluteshifts", "halftheresponseresidual",
                 "DLMF4.36.2", "DLMF4.33.3", "0.44<b(U)<0.47",
                 "0.48", "Localorientation", "Approachtolossofintegrability"):
        need(term in compact(layout), "missing rendered text: " + term)
    print(f"Build: {pages} pages; warnings=0 errors=0 bad_boxes=0; embedded fonts={len(fonts)}")
    print("ZERO_LOCAL_REFS PASS | series leaks=0 (TeX, both PDF text modes, metadata, links)")
    for p in (src, pdf, log):
        print(p.name, p.stat().st_size, sha256(p.read_bytes()).hexdigest())
    return tex, layout


def structure(tex):
    tags = [s + "_" + k for k in ("CUSTOM_MACROS", "BODY", "BIB") for s in ("BEGIN", "END")]
    need(re.findall(r"(?m)^% === (\w+) ===$", tex) == tags and tex.count("% === ") == 6,
         "six ordered markers required")
    for boundary in ("\\maketitle\n% === BEGIN_BODY ===",
                     "% === END_BODY ===\n\\begin{thebibliography}{99}\n% === BEGIN_BIB ===",
                     "% === END_BIB ===\n\\end{thebibliography}"):
        need(boundary in tex, boundary)
    custom = tex.split("% === BEGIN_CUSTOM_MACROS ===")[1].split("% === END_CUSTOM_MACROS ===")[0]
    macros = re.findall(r"\\new(?:command|theorem)\{\\?(\w+)\}", custom)
    need(macros and all(n.startswith("pIV") for n in macros), "custom macro prefix")
    body = tex.split("% === BEGIN_BODY ===")[1].split("% === END_BODY ===")[0]
    need(not re.search(r"\\(?:newcommand|renewcommand|def|newtheorem|chapter|appendix)\b", body),
         "nonportable body")
    need(not re.search(r"\\(?:input|include|includegraphics|bibliography|externaldocument)\b", tex),
         "external TeX dependency")
    need(not re.search(r"(?i)archived diagnostics|walsh|routing|turing|integer tilt|"
                       r"binary tree|mixture.of.experts|\\label\{p4:(?:audit|policy)\}", tex),
         "out-of-scope material")
    clean = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
    cmd = r"\\(label|ref|eqref|bibitem|cite)\b"
    uses = re.findall(cmd + r"(?:\[[^\]]*\])?\s*\{([^}]+)\}", clean)
    need(len(uses) == len(re.findall(cmd, clean)), "unparsed key")
    ids = defaultdict(list)
    for kind, keys in uses:
        for key in keys.split(","):
            key = key.strip()
            need(re.fullmatch("p4:[A-Za-z0-9._:-]+", key), "prefix " + key)
            ids[kind].append(key)
    defs = ids["label"] + ids["bibitem"]
    need(len(set(defs)) == len(defs), "duplicate key")
    for kind, refs in [("label", ids["ref"] + ids["eqref"]), ("bibitem", ids["cite"])]:
        extra = set(ids[kind]) ^ set(refs)
        need(not extra, f"unused or undefined {kind}: {extra}")
    parts = re.split(r"\\begin\{pIV\w+\}\[[^]]+\]\\label\{p4:(\w+)\}", clean)
    need(parts[1::2] == NAMES, "theorem inventory")
    # Lemma 3.1 translates an import. No local proof there; exactly one for each other result.
    proofs = 0
    for key, section in zip(parts[1::2], parts[2::2]):
        expected = [] if key == "tanh" else ["begin", "end"]
        need(re.findall(r"\\(begin|end)\{proof\}", section) == expected, "proofs: " + key)
        proofs += bool(expected)
    need(clean.count(r"\begin{proof}") == clean.count(r"\end{proof}") == proofs, "stray proof")
    imported = clean.split(r"\subsection{A global remainder with alternating sign}")[1].split(
        r"\subsection{Accumulation from two sides}")[0]
    need(r"\pIVimport{Chen and Paris~\cite[Theorem~2, Eqs.~(12)--(14)]{p4:chenparis}}" in imported
         and r"\label{p4:tanh}" in imported and r"\begin{proof}" not in imported, "Chen–Paris import")
    need(r"\sigma" not in clean and "q^2-[q^2]" not in compact(clean), "obsolete notation or proof")
    print(f"Omnibus: 6/6 ordered markers; pIV macros, p4: keys; {proofs} local proofs PASS")
    print("p4:tanh imported: Chen–Paris, Theorem 2, (12)–(14); coefficient translation only PASS")
    print(f"labels={len(ids['label'])} bibitems={len(ids['bibitem'])}; "
          "unused labels=0 unused bibitems=0 duplicate or undefined keys=0")
    # Bind the computations to the statements and the signed identity being typeset.
    flat = compact(clean)
    for token in [
        r"0<\epsilon<1", r"fix$v>0$", "initiallyassumingonlyafinitefirstmoment",
        "furtherdistinctabsoluteshifts$u>0$", r"Theresponseresidual$D(2u/v,X+u)-u$iszero",
        r"on$A$and$\pm\tau$on$B$", "halftheresponseresidual",
        r"$\pm\tau/2$",
        r"\bibitem{p4:chenparis}C.-P.ChenandR.B.Paris,\emph{Seriesrepresentationsofthe"
        r"remaindersintheexpansionsforcertaintrigonometricfunctionsandsomerelatedinequalities,I},"
        r"Math.Inequal.Appl.\textbf{20}(2017),no.~4,1003--1016.",
        r"\tfrac12\{D(\beta,U)-|\mu|\}", r"z_0\tanhz_0=1", r"C_0=(1+z_0)/2",
        r"\leC_0\,\E|U-V|", r"P_n(x)=\sum_{j=1}^n(-1)^{j-1}c_jx^{2j-1},\qquadP_0=0",
        r"a_j=4/[\pi^2(2j-1)^2]",
        r"0<(-1)^n(\tanhx-P_n(x))=2x^{2n+1}\sum_{j\ge1}\frac{a_j^{n+1}}{1+a_jx^2}<c_{n+1}x^{2n+1}",
        r"$x=0$bycontinuity", r"dominatedconvergence(majorant$2a_j^{n+1}$)",
        r"2\sum_{j\ge1}a_j^{n+1}=c_{n+1}", r"0\leB_n(t,y)\lec_{n+1}|y|^{2n+2}",
        r"b(X+\mu)=\frac{2|\mu|}{v}", r"+\frac{2nc_n\epsilonv\,\delta}{t}",
        r"b(X+a)-2a/v=o(a^{2m-1})", r"\frac{2(-1)^mc_m}{v^{2m}}",
        r"0.44<b(U)<0.47", r"\frac{2}{4+d^2/6}", r"(\logf)''\le-1/(2v)",
        r"b_+-b_-=\frac{16M_3}{3v^4}a^4+o(a^4)", r"-4M_3a^4/(3v^3)",
        r"\frac{\Gamma((\nu+1)/2)\nu^{\nu/2}}{\sqrt\pi\,\Gamma(\nu/2)}",
        r"I_\nu=\int_0^\inftyy^{-\nu}\tanh(y/2)\,dy",
        r"b(a+T_\nu)\sim\left(\frac{|a|}{2C_\nuI_\nu}\right)^{1/(\nu-1)}",
    ]:
        need(token in flat, "missing mathematical anchor: " + token)
    print("Printed formulas and hypothesis anchors PASS")


def tanh_check():
    # Divide sinh(x) by cosh(x) over Q; neither the Riccati recurrence nor tanh() is used.
    coeff = [F(0)]
    for j in range(1, 14):
        b = F(1, factorial(2*j-1)) - sum(coeff[i] / factorial(2*(j-i)) for i in range(1, j))
        bern = F(*mp.bernfrac(2*j))
        need(b == 4**j * (4**j-1) * bern / factorial(2*j), "Bernoulli coefficient")
        need((-1)**(j-1)*b > 0, "coefficient sign")
        coeff.append(b)

    # Keep the independent polynomial diagnostics; they are not a proof in the article.
    # q^2=(cosh(2x)-1)/(cosh(2x)+1).
    square = [F(0)]
    h = [F(2**(2*j), factorial(2*j)) for j in range(13)]
    for j in range(1, 13):
        square.append((h[j] - sum(square[i]*h[j-i] for i in range(1, j))) / 2)
    poles = [4/(mp.pi*(2*j-1))**2 for j in range(1, 18)]
    for n in range(13):
        # Compare every coefficient of x^k Q^l with Q a free indeterminate.
        rhs = defaultdict(F, {(0, 2): F(1)})
        for i in range(1, n+1):
            rhs[2*i-1, 1] -= coeff[i]
        for i in range(1, n+1):
            rhs[2*i-1, 1] += coeff[i]
            for j in range(1, n+2-i):
                rhs[2*(i+j)-2, 0] -= coeff[i]*coeff[j]
        lhs = {(0, 2): F(1), **{(2*j, 0): -square[j] for j in range(1, n+1)}}
        need(lhs == {k: v for k, v in rhs.items() if v}, "convolution degree")
        need((2*n+1)*coeff[n+1] == (1 if not n else -square[n]), "derivative")
        # Twice the sum of a_j^(n+1), independently via the odd part of zeta.
        k = n+1
        total = 2*(4/mp.pi**2)**k * (1-M(4)**(-k)) * mp.zeta(2*k)
        close(total, number(abs(coeff[k])), "Chen–Paris normalization")
        tail = total - 2*mp.fsum(a**k for a in poles[:-1])
        need(tail > 0, "positive pole tail")
        for x in map(M, ["0", ".01", ".5", "1", "2", "4", "20"]):
            terms = [number(coeff[j])*x**(2*j-1) for j in range(1, n+2)]
            err = (-1)**n * (mp.tanh(x) - mp.fsum(terms[:-1]))
            need(0 <= err <= abs(terms[-1]), f"global signs n={n} x={x}")
            if x:
                # Bound the omitted denominators between 1 and 1 + a_17 x^2.
                head = 2*mp.fsum(a**k/(1+a*x*x) for a in poles[:-1])
                ratio = err / x**(2*n+1)
                need(head + tail/(1+poles[-1]*x*x) < ratio < head + tail,
                     f"Chen–Paris remainder n={n} x={x}")
    print("p4:tanh n=0..12 PASS: exact free-Q convolution and derivative, 13 Bernoulli "
          "and pole coefficients, 91 signed bounds, 78 Chen–Paris remainder brackets")
    return [abs(b) for b in coeff]


def advantage(law, beta, shift=0):
    # Directly price all three actions, without using the tanh formula.
    take = mp.fsum(p*(x+shift) for p, x in law)
    ask = mp.fsum(p*(x+shift)/(1+mp.exp(-beta*(x+shift))) for p, x in law)
    return ask - max(0, take)


def price(law, shift):
    answer = mp.findroot(lambda b: advantage(law, b, shift), (M(0), abs(shift)), tol=M("1e-110"))
    close(advantage(law, answer, shift), 0, "price root")
    return answer


def stability():
    z = mp.findroot(lambda u: u*mp.tanh(u)-1, (1, 2))
    C = (1+z)/2
    close(z, M("1.199678640257733834"), "z0", "1e-18")
    close(C, M("1.099839320128866917"), "C0", "1e-18")
    F0 = lambda u: mp.diff(lambda y: y*mp.tanh(y), u)
    close(F0(z), z, "F0 maximizer")
    close(mp.diff(F0, z), 0, "stationary point")
    h = M("1e-32")
    def pair(x, y):
        return [(M(".5"), x), (M(".5"), y)]
    base = advantage(pair(z, -2*z), 2)
    sharp = 2*(advantage(pair(z+h, -2*z), 2)-base)/h
    same = (advantage(pair(z+h, -z-h), 2)-advantage(pair(z, -z), 2))/h
    close(sharp, C, "advantage ratio", "1e-60")
    close(same, z/2, "equal means", "1e-60")
    print(f"p4:budget z0={show(z)} C0={show(C)} sharpness={show(sharp)} equal means={show(same)} PASS")


def gaussian(c):
    for v, a in [(M(1), M(".75")), (M(3), M("-.5"))]:
        f = lambda x: x*mp.exp(-(x-a)**2/(2*v))/(1+mp.exp(-2*abs(a)*x/v))
        ask = mp.quad(f, [-mp.inf, 0, mp.inf]) / mp.sqrt(2*mp.pi*v)
        close(ask, max(0, a), "Gaussian tie", "1e-65")
    # Coefficient of the unmatched (2n-1)st raw moment after subtracting Y P_n.
    for sign in (-1, 1):
        v, t = F(7, 3), F(3, 20)
        for n in range(1, 13):
            raw = sum((-1)**(i-1)*c[i]*t**(2*i-1)*comb(2*i, 2*n-1) *
                      (sign*v*t)**(2*i-2*n+1) for i in range(1, n+1) if 2*i >= 2*n-1)
            need((-1)**(n+1)*raw/t**(2*n+1) == 2*n*c[n]*sign*v/t, "odd sign")
    print("p4:rigidity Gaussian integration on both rays; exact signed 1/t coefficient n=1..12 PASS")


def local_prices(c):
    half = M(".5")
    rademacher = [(half, -1), (half, 1)]
    h = M("1e-12")
    close(advantage(rademacher, 0), 0, "centered tie")
    close(price([(p, 3*x) for p, x in rademacher], 3*h), price(rademacher, h)/3, "scaling")
    d = M(".01")
    gap = price(rademacher, h)/d - price(rademacher, h)/(2*d)
    scaled = [price([(p, scale*x) for p, x in rademacher], scale*h) for scale in (d, 2*d)]
    close(scaled[0]-scaled[1], gap, "inverse-price counterexample")
    print("p4:cutoff centered tie, rescaling and inverse-price gap PASS")
    # Second law matches Gaussian moments through degree four, at nonunit variance.
    for m, law in [(2, rademacher), (3, [(M(1)/6, s*2*mp.sqrt(3)) for s in (-1, 1)]
                                        + [(M(2)/3, 0)])]:
        moment = lambda j: mp.fsum(p*x**j for p, x in law)
        v, normal = moment(2), M(1)
        for j in range(1, m+1):
            normal *= v*(2*j-1)
            if j < m:
                close(moment(2*j), normal, "lower moment")
        expected = 2*(-1)**m * number(c[m])*(moment(2*m)-normal)/v**(2*m)
        ratio = (price(law, h)-2*h/v)/h**(2*m-1)
        close(ratio, expected, "jet", "1e-21")
        print(f"p4:jet m={m} v={show(v)} normalized error={show(ratio)} target={show(expected)} PASS")

    for d in [M(1), M("-1.5")]:
        law = [(M(1)/3, 2*d), (M(2)/3, -d)]
        v, third = 2*d**2, 2*d**3
        plus, minus = price(law, h), price(law, -h)
        for cutoff in (plus, minus):
            close(cutoff/h, 2/v, "linear slope", "1e-21")
        split = (plus-minus)/h**4
        gap = (advantage(law, 2*h/v, h)-advantage(law, 2*h/v, -h))/h**4
        close(split, 16*third/(3*v**4), "orientation", "1e-21")
        close(gap, -4*third/(3*v**3), "advantage difference", "1e-21")
        print(f"p4:orientation d={d} split/a^4={show(split)} advantage gap/a^4={show(gap)} PASS")
    print("Bounded two-point tests check coefficients and signs only, not moment sufficiency.")


def bimodal():
    d = F(1, 10000)
    residual = lambda z: (3/(1+z**3) - z/(1+z))/2
    for t, lo, hi, sign in [(F(".44"), F("1.552"), F("1.553"), 1),
                            (F(".47"), F("1.599"), F("1.601"), -1)]:
        lower = sum(t**k / factorial(k) for k in range(7))
        upper = lower + t**7 / (factorial(7)*(1-t/8))
        need(lo < lower < upper < hi, "rational exponential brackets")
        endpoint = residual(hi if sign == 1 else lo)
        need(sign*endpoint > F(".009") > 2*d, "smoothing margin")
    # Directly integrate the two triangular components at all three prices.
    results = []
    for beta in map(M, [".44", ".47", ".48"]):
        def integrand(s):
            law = [(M(".5"), a+number(d)*s) for a in (3, -1)]
            return (1-abs(s))*advantage(law, beta)
        results.append(mp.quad(integrand, [-1, 0, 1]))
    need(results[0] < 0 < results[1] < results[2], "bimodal reversal")
    need(F(".48") < 2/(4+d*d/6) < F(".50"), "Gaussian comparison")
    print("p4:bimodal exact brackets PASS; smoothed gains at .44, .47, .48:",
          *(show(r) for r in results))


def finite_test():
    # A sampled linear map, not a proof about compact smooth perturbations.
    def k(x, a):
        return mp.fsum((x+s*a)*mp.tanh(a*(x+s*a)) for s in (-1, 1))/2
    points = [M(i)/2 for i in range(1, 7)]
    basis = mp.matrix([[1, x*x, x**4, k(x, M(".5")), k(x, 1), k(x, 2)] for x in points]).T
    for s in (-1, 1):
        target = mp.matrix([0, 0, 0, 0, 1, s])
        weights = mp.lu_solve(basis, target)
        close(mp.norm(basis*weights - target), 0, "finite kernel sample")
        # Price the signed even perturbation directly. Mass and mean do not change.
        for u, residual in [(M(".5"), 0), (M(1), 1), (M(2), s)]:
            gain = mp.fsum(w*(u+y)/(1+mp.exp(-2*u*(u+y)))/2
                           for x, w in zip(points, weights) for y in (x, -x))
            close(2*gain, residual, "response residual = twice the advantage")
    x, a = M(80), M(".75")
    first = -2*mp.exp(-2*a*x)*(x*mp.cosh(2*a*a)-a*mp.sinh(2*a*a))
    close((k(x, a)-x)/first, 1, "separating tail", "1e-48")
    print("p4:finite sampled moment / price constraints, two sign patterns, residual = 2 x advantage and tail coefficient PASS")


def student_check():
    # The prediction uses the tail integral. Independently bracket the true price
    # by integrating the *full shifted density*, with no power-law replacement.
    nodes, weights = mp.gauss_quadrature(48, "legendre")
    unit = [((x+1)/2, w/2) for x, w in zip(nodes, weights)]
    for decimal, tol in [("1.10", "1e-5"), ("1.05", "1e-14")]:
        nu, a = M(decimal), M(1)
        delta = nu-1
        C = mp.gamma((nu+1)/2)*nu**(nu/2)/(mp.sqrt(mp.pi)*mp.gamma(nu/2))
        I = 1/delta + mp.quad(lambda u: 4*u**(3-4*nu)*mp.tanh(u**4/2), [0, 1])
        I -= mp.quad(lambda y: 2*y**(-nu)/(1+mp.exp(y)), [1, 5, 30, mp.inf])
        prediction = (a/(2*C*I))**(1/delta)
        need(0 < prediction < delta**2, "Student scale")

        norm = 1/(mp.sqrt(nu)*mp.beta(M(".5"), nu/2))
        def f(u):
            return norm*(1+u*u/nu)**(-(nu+1)/2)
        def measure():
            # x in (0,1); then log(x) in (0,80); finally
            # r=exp[-delta*(log(x)-80)] in (0,1). No tail truncation.
            yield from unit
            for j in range(0, 80, 2):
                for t, w in unit:
                    x = mp.exp(j+2*t)
                    yield x, 2*w*x
            for r, w in unit:
                x = mp.exp(80)*r**(-1/delta)
                yield x, w*x/(delta*r)
        grid = [(x, w*(f(x-a)+f(x+a))) for x, w in measure()]
        close(mp.fsum(w for x, w in grid), 1, "Student quadrature mass", "1e-28")
        def gap(ratio):
            return mp.fsum(w*x*mp.tanh(prediction*ratio*x/2) for x, w in grid)-a
        eps = M(tol)
        below, above = gap(1-eps), gap(1+eps)
        need(below < 0 < above, f"Student ratio {nu}: {below}, {above}")
        print(f"p4:student nu={decimal} prediction={show(prediction)} "
              f"|price/prediction-1| < {tol} (quadrature) "
              f"endpoint gaps=({mp.nstr(below, 7)}, {mp.nstr(above, 7)}) PASS")


def rebuild(tex, layout):
    with tempfile.TemporaryDirectory(dir=HERE, prefix=".build-") as folder:
        dest = Path(folder)
        (dest / (STEM+".tex")).write_bytes((HERE / (STEM+".tex")).read_bytes())
        cmd = ["tectonic", "-X", "compile", "--keep-logs", STEM+".tex"]
        job = subprocess.run(cmd, cwd=dest, capture_output=True, text=True)
        print(" ".join(cmd), "exit", job.returncode, "stdout", repr(job.stdout),
              "stderr", repr(job.stderr))
        job.check_returncode()
        need(not re.search(r"(?im)^(warning|error):", job.stdout + job.stderr), "compiler message")
        need(builds(dest) == (tex, layout), "extracted PDF layout differs after rebuild")
        print("Isolated rebuild: same TeX and extracted page text PASS")


def main():
    if sys.argv[1:] not in ([], ["--rebuild"]):
        raise SystemExit("usage: verify_paper4.py [--rebuild]")
    print("Logistic deferral | standalone verification", flush=True)
    tex, layout = builds(HERE)
    structure(tex)
    print(f"Arithmetic: exact fractions and mpmath {mp.__version__}, {mp.mp.dps} decimal working digits")
    c = tanh_check()
    stability()
    gaussian(c)
    local_prices(c)
    bimodal()
    finite_test()
    student_check()
    if sys.argv[1:]:
        rebuild(tex, layout)
    print("Numerical checks are diagnostics; they do not prove limit statements.")
    print("PASS")


if __name__ == "__main__":
    main()
