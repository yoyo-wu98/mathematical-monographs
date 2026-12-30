"""Export all grid responses and selection summaries using the independent audit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify_a02 import strict, HERE
from audit_round2 import audit


def render(s):
    lines = ["# cheby_muon 0.4.0 | CPU response curves","",
             "Every rate below was evaluated on three pilots. F = incomplete rate; excluded, never imputed.",
             "Pilot values are step-150 means. Eval uses ten other streams; minima count ties. "
             "SE is conditional on the selected rate. See the paper for separate warmed clocks.",""]
    for job,cells in s["cells"].items():
        lines += ["## "+job,"","Lowest evaluation mean: "+", ".join(s["minima"][job]),"",
                  "| Arm | Chosen LR | Eval ± SE | Cheby minus arm ± SE | Seed minima / 10 | Terminal degree histogram |",
                  "|---|---:|---:|---:|---:|---|"]
        for a,c in cells.items():
            def pm(key):
                return "%.7f ± %.7f"%tuple(c[key])
            lines.append(f'| {a} | {c["lr"]:.8g} | {pm("loss")} | {pm("delta")} | {s["win_counts"][job][a]} | {c["hist"]} |')
        lines += ["","### Pilot LR → mean loss",""]
        for a,c in cells.items():
            lines.append("* "+a+": "+", ".join("%.8g → "%x+("F" if y is None else "%.8g"%y) for x,y in c["pilot"]))
        lines.append("")
    lines += ["## Independent map panel","",
              "| Batch/noise SD | Arm | MSE ± map SE | Cheby minus arm ± map SE | Lower / 6 |",
              "|---|---|---:|---:|---:|"]
    for key,group in s["panel"].items():
        for a,c in group.items():
            lines.append(("| %s | %s | %.7f ± %.7f | %.7f ± %.7f | %d |")%(key,a,*c["loss"],*c["delta"],c["lower"]))
    lines += ["","## Rotated D frames (six independent target and noise pairs)",
              "Fixed suffix = Cheby LR for both arms; otherwise use each arm's frozen rate.","",
              "| Arm | Squared error ± SE | Cheby minus arm ± SE | Lower / 6 |",
              "|---|---:|---:|---:|"]
    for a,c in s["frames"].items():
        lines.append(("| %s | %.7f ± %.7f | %.7f ± %.7f | %d |")%(a,*c["loss"],*c["delta"],c["lower"]))
    lines += ["","## Matched one-step draws",
              "Mean ± seed SE. Components are pre-blend norms; legacy uses the old residual denominator on the same ray.",
              "At zero the coordinate is a null diagnostic, not signal alignment.","",
              "| Rows/strength | Input | Raw | Soft | Auto | Legacy res | Bounded res | Signal | MP weight |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,c in s["alignment"].items():
        lines.append("| "+k+" | "+" | ".join("%.5f ± %.5f"%tuple(v) for v in c.values())+" |")
    lines += ["","## Shared-host clock dispersion","",
              "One CPU thread. Paired blocks I / II in ms/step by stream. SD across three stream means, not six independent seeds. Last column uses the common time budget.","",
              "| Task | Arm | 15101 | 15102 | 15103 | SD | Equal-time loss |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for task,arms in s["clocks"].items():
        for arm,c in arms.items():
            vals=["%.4f / %.4f"%tuple(v) for v in c["per_seed"]]
            lines.append("| "+ " | ".join([task,arm,*vals,"%.5f"%c["seed_sd"],"%.6f"%c["loss"]])+" |")
    lines += ["","## Replay changes: v0.3.0 to v0.4.0","",
        "Any unequal logged loss counts as a changed curve. Match pilots by rate and seed within arm; other matches use the same experimental unit and policy, also showing equal-rate subsets. Timers excluded.","",
        "| File | Old | New | Paired | Curves changed | Endpoints changed | Same rate | Changed there | Max common-checkpoint gap there |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for file,r in s["changes"].items():
        lines.append(("| %s | %d | %d | %d | %d | %d | %d | %d | %.8g |")%
                     (file,r["before"],r["after"],r["matched"],r["curve_changes"],r["changed_endpoints"],
                      r["same_lr"],r["same_lr_changes"],r["max_same_lr_gap"]))
    lines += ["","## Complete original-rate replay","",
              "C-clean rate changes are replayed separately, outside selection, including old midpoint pilots absent from the new search. Repeated clock blocks reuse the same stream for this loss-only comparison. Timings are never imputed.","",
              "| File | Original records | Changed curves | Changed endpoints |",
              "|---|---:|---:|---:|"]
    for file,r in s["changes"].items():
        lines.append("| %s | %d | %d | %d |"%(file,r["before"],r["original_lr_changed"],r["original_lr_endpoints"]))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    inputs={str(p.relative_to(HERE)):p.read_bytes() for d in ("cheby_muon","benchmarks","results")
            for p in (HERE/d).rglob("*") if p.is_file()}
    held=list(map(strict,inputs["results/heldout.jsonl"].splitlines()))
    out=Path(sys.argv[1])
    s=audit(inputs,strict,held)
    out.write_text(render(s))
    print(out.read_text().splitlines()[0],out.stat().st_size,s["counts"],s["failures"],s["boundaries"])
