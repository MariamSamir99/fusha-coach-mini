"""Member D - integration test: the demo pipeline must reproduce runs/final/preds.csv exactly.

Each held-out recording is sent through member_d.pipeline.FushaCoach (the code the app uses,
one clip at a time) and compared with the row Member C's evaluation wrote:
same decision, same pred, same abstain flag, and p_mis within 1e-6.

  python -m member_d.integration_test              # 10 recordings (both contrasts, every decision type)
  python -m member_d.integration_test --all        # every held-out row
  python -m member_d.integration_test --latency 50 # also write member_d/latency.md from 50 clips
"""
import argparse
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from member_d.pipeline import ROOT, FushaCoach

TOL = 1e-6


def pick_ten(p):
    """Deterministic sample: per contrast, every decision type present, then fill in path order."""
    chosen = []
    for c in sorted(p["contrast"].unique()):
        sub = p[p["contrast"] == c].sort_values("audio_path")
        for dec in ["correct", "needs_practice", "uncertain"]:
            chosen += sub[sub["decision"] == dec].head(2 if dec != "uncertain" else 1).index.tolist()
    rest = p.drop(index=chosen).sort_values(["contrast", "audio_path"])
    chosen += rest.index[: max(0, 10 - len(chosen))].tolist()
    return p.loc[chosen[:10]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(ROOT / "runs" / "final" / "preds.csv"))
    ap.add_argument("--audio-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--latency", type=int, default=0, help="also time N clips and write member_d/latency.md")
    ap.add_argument("--report", default=str(ROOT / "member_d" / "integration_report.md"))
    ap.add_argument("--tol", type=float, default=TOL,
                    help="largest allowed |p_mis| difference; 1e-6 on the machine that produced preds.csv, "
                         "about 1e-4 across operating systems / CPU kernels (e.g. inside Docker)")
    args = ap.parse_args()

    p = pd.read_csv(args.preds, keep_default_na=False)
    rows = p if args.all else pick_ten(p)
    coach = FushaCoach()
    print(f"recogniser + classifiers loaded in {coach.load_seconds:.1f} s; checking {len(rows)} recordings", flush=True)

    out, timings = [], []
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        res = coach.predict_word(Path(args.audio_dir) / r["audio_path"], r["text"], r["contrast"])
        timings.append(res["timings"])
        same_decision = (res["decision"] == r["decision"] and res["pred"] == int(r["pred"])
                         and res["abstain"] == int(r["abstain"]))
        ok = same_decision and abs(res["p_mis"] - float(r["p_mis"])) <= args.tol
        out.append({"audio_path": r["audio_path"], "contrast": r["contrast"], "word": r["text"],
                    "expected": r["decision"], "demo": res["decision"], "p_expected": float(r["p_mis"]),
                    "p_demo": res["p_mis"], "abs_diff": abs(res["p_mis"] - float(r["p_mis"])),
                    "same_decision": same_decision, "match": ok})
        if i % 25 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)} checked, mismatches so far: {sum(not o['match'] for o in out)}", flush=True)

    df = pd.DataFrame(out)
    n_bad = int((~df["match"]).sum())
    lines = ["# Integration test - demo pipeline vs runs/final/preds.csv", "",
             f"- Recordings checked: **{len(df)}** ({'all held-out rows' if args.all else 'deterministic sample of 10'})",
             f"- Mismatches: **{n_bad}** (different decision: {int((~df['same_decision']).sum())}; "
             f"probability difference above tolerance: {int((df['abs_diff'] > args.tol).sum())})",
             f"- Largest |p_mis difference|: {df['abs_diff'].max():.2e} (tolerance {args.tol:.0e})",
             f"- Decisions covered: {', '.join(f'{k} {v}' for k, v in df['expected'].value_counts().items())}",
             f"- Environment: Python {platform.python_version()}, {platform.system()} {platform.machine()}"
             f"{', in Docker' if os.path.exists('/.dockerenv') else ''}", ""]
    if not args.all or n_bad:
        lines += ["| contrast | word | expected | demo | p expected | p demo | match |", "|---|---|---|---|---|---|---|"]
        for o in (df if not args.all else df[~df["match"]]).itertuples():
            lines.append(f"| {o.contrast} | {o.word} | {o.expected} | {o.demo} | {o.p_expected:.6f} | {o.p_demo:.6f} | {'yes' if o.match else 'NO'} |")
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))

    if args.latency:
        lat_rows = p.sort_values("audio_path").head(args.latency)
        lat, durs = [], []
        for _, r in lat_rows.iterrows():
            res = coach.predict_word(Path(args.audio_dir) / r["audio_path"], r["text"], r["contrast"])
            lat.append(res["timings"]); durs.append(res["duration_sec"])
        t = pd.DataFrame(lat) * 1000
        md = ["# Latency - one request at a time, CPU", "",
              f"Measured by `python -m member_d.integration_test --latency {args.latency}` on {len(t)} held-out clips "
              f"(after preprocessing: median {np.median(durs):.2f} s, max {max(durs):.2f} s of audio).",
              f"Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, "
              f"{'Docker container' if os.path.exists('/.dockerenv') else platform.system()}. "
              f"Model load at start-up (once): {coach.load_seconds:.1f} s.", "",
              "| stage | mean ms | p95 ms |", "|---|---|---|"]
        for k in ["preprocess", "inference", "features", "classify", "total"]:
            md.append(f"| {k} | {t[k].mean():.1f} | {np.percentile(t[k], 95):.1f} |")
        Path(ROOT / "member_d" / "latency.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print("\n".join(md[-6:]))

    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
