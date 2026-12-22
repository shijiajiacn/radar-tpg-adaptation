"""Every decimal number in paper_tits/main.tex must occur in a verified source file (as written, or rounded)."""
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
src = ["v8res/results_v8/RESULTS_V8.md", "v9res/own/results_v9/RESULTS_V9.md", "v9bres/results_v9b/RESULTS_V9B.md",
       "scripts/analysis_v9_local.out", "V8_FINDINGS.md", "V9_FINDINGS.md", "ANALYSIS_V9_LOCAL.md", "V5DATA_FINDINGS.md",
       "v9res/pantomime/data/pantomime_v9_summary.json",
       "E4_SAFETY_V8.md", "scripts/e4_pooled_v8.out", "scripts/cost_v8.out",
       "v10res/results_v10/RESULTS_V10.md", "scripts/v10_derived.out", "scripts/transfer_per_ref_v9.out", "scripts/misc_sources.out",
       "v11res/x/results_v11/RESULTS_V11.md", "v11bres/x/results_v11b/RESULTS_V11B.md", "scripts/v11_derived.out", "v12res/x/results_v12/RESULTS_V12.md", "scripts/audit5_derived.out", "scripts/radar_config.out", "scripts/scene_stats.out", "v13res/x/results_v13/RESULTS_V13.md", "scripts/v13_derived.out", "scripts/latency_v8.out", "scripts/v13_scene.out", "v13res/x/CHANGES_v13.md", "experiments/v13_overlay/src/models_v13.py"]
text = "\n".join(open(p, encoding="utf-8").read() for p in src)
nums = set(re.findall(r"-?\d+\.\d+", text))
vals = [float(x) for x in nums]
tex = open(sys.argv[1] if len(sys.argv) > 1 else "paper_tits/main.tex", encoding="utf-8").read()
tex = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
miss = []
neg = set(re.findall(r"-\$?\s*(\d+\.\d+)", tex))       # written with a minus sign: may match a signed source value
for m in sorted(set(re.findall(r"(?<![\w.])\d+\.\d+", tex)), key=float):
    v = float(m); d = len(m.split(".")[1])
    cand = [v] + ([-v] if m in neg else [])
    ok = m in nums or ("-" + m) in nums and m in neg or any(abs(round(u, d) - c) < 1e-9 or abs(round(100 * u, d) - c) < 1e-9 for u in vals for c in cand)
    if not ok: miss.append(m)
print("numbers in tex:", len(set(re.findall(r'(?<![\w.])\d+\.\d+', tex))), "| not found in sources:", miss)
