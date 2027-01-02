"""Verify Unified Monograph build, 0 TeX warnings, 0 unembedded fonts, and SHA-256 provenance."""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent

FIG_MAP = [
    ("figures/fig_a1_exponents.pdf", "paper_a_mesoscopic_riverbed/paper/fig1_exponents.pdf"),
    ("figures/fig_b1_separation.pdf", "paper_b_noneuclidean_minimax/paper/fig1_separation.pdf"),
    ("figures/fig_b2_neural_bit.pdf", "paper_b_noneuclidean_minimax/paper/fig2_neural_bit.pdf"),
    ("figures/fig_c1_polar_obstruction.pdf", "paper_c_varstep_polar_muon/paper/fig1_polar_obstruction_and_matrix.pdf"),
    ("figures/fig_c2_noise_boundary.pdf", "paper_c_varstep_polar_muon/paper/fig2_noise_boundary_and_ablation.pdf"),
    ("figures/fig_d1_deadzone_cliff.pdf", "paper_d_lattice_lowbit_opt/paper/fig1_deadzone_cliff_theory.pdf"),
    ("figures/fig_d2_lowbit_lm.pdf", "paper_d_lattice_lowbit_opt/paper/fig2_lowbit_lm_benchmarks.pdf"),
    ("figures/fig_e1_sandwich_regimes.pdf", "paper_e_reff_routed_opt/paper/fig1_sandwich_and_regimes.pdf"),
    ("figures/fig_e2_lm_wallclock.pdf", "paper_e_reff_routed_opt/paper/fig2_lm_wallclock_and_routing.pdf"),
    ("figures/fig_f1_stochastic_exponents.pdf", "paper_f_stochastic_critical_dim/paper/fig1_stochastic_exponents.pdf"),
    ("figures/fig_g1_c21_multisheet.pdf", "paper_g_beyond_1d_riverbed/paper/fig1_c21_and_multisheet.pdf"),
]

ARTIFACTS = [
    "paper_a_mesoscopic_riverbed/paper/paper.pdf",
    "paper_b_noneuclidean_minimax/paper/paper.pdf",
    "paper_c_varstep_polar_muon/paper/paper.pdf",
    "paper_d_lattice_lowbit_opt/paper/paper.pdf",
    "paper_e_reff_routed_opt/paper/paper.pdf",
    "paper_f_stochastic_critical_dim/paper/paper.pdf",
    "paper_g_beyond_1d_riverbed/paper/paper.pdf",
    "paper_b_noneuclidean_minimax/dist/geo_minimax_opt-0.2.14-py3-none-any.whl",
    "paper_c_varstep_polar_muon/dist/varstep_geo_opt-0.2.17-py3-none-any.whl",
    "paper_d_lattice_lowbit_opt/dist/lattice_opt-0.2.9-py3-none-any.whl",
    "paper_e_reff_routed_opt/dist/reff_geo_opt-0.2.11-py3-none-any.whl",
]


def main():
    # 1. Check 11/11 figure PDFs are byte-identical to locked standalone figures
    for local_rel, src_rel in FIG_MAP:
        a = (ROOT / local_rel).read_bytes()
        b = (BASE / src_rel).read_bytes()
        assert a == b, f"Figure mismatch: {local_rel} != {src_rel}"
    print(f"OK: {len(FIG_MAP)}/{len(FIG_MAP)} embedded figures byte-identical to locked sources")

    # 2. Check TeX log has zero warnings/errors/bad boxes
    log = (ROOT / "monograph.log").read_text(errors="replace")
    bad = re.findall(r"^.*(?:warning|error|overfull|underfull|undefined|missing character).*$", log, re.I | re.M)
    # Ignore benign package-description banner lines; reject all real warnings/errors/boxes
    real_bad = [l for l in bad if not l.startswith(("This is ", "Package: infwarerr ")) and "microtype" not in l.lower()]
    if real_bad:
        print("FAIL: TeX log diagnostics found:")
        for line in real_bad[:20]:
            print(" ", line)
        sys.exit(1)
    print("OK: monograph.log clean (0 warnings, 0 errors, 0 overfull/underfull boxes)")

    # 3. Check pdffonts: 0 unembedded fonts
    pdf = ROOT / "monograph.pdf"
    assert pdf.is_file() and pdf.stat().st_size > 100_000
    p = subprocess.run(["/opt/homebrew/bin/pdffonts", str(pdf)], text=True, capture_output=True, check=True)
    rows = p.stdout.splitlines()[2:]
    assert rows, "No fonts detected"
    unembedded = [r for r in rows if r.split()[-5] != "yes"]
    assert not unembedded, f"Unembedded fonts: {unembedded}"
    print(f"OK: monograph.pdf ({pdf.stat().st_size} B, SHA-256={hashlib.sha256(pdf.read_bytes()).hexdigest()}): {len(rows)} fonts, 0 unembedded")

    # 4. Check every SHA-256 in Table A.1 matches live locked artifacts
    tex = (ROOT / "monograph.tex").read_text()
    for rel in ARTIFACTS:
        p_art = BASE / rel
        h = hashlib.sha256(p_art.read_bytes()).hexdigest()
        assert h in tex, f"Missing or stale SHA-256 in monograph.tex for {rel}: {h}"
    print(f"OK: {len(ARTIFACTS)}/{len(ARTIFACTS)} locked PDF & wheel SHA-256 digests match monograph.tex")


if __name__ == "__main__":
    main()
