"""Run paired EP64 experiments from one controller. See ../EP64_TEST.md."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import signal
import statistics
import sys
import uuid

import batch_launch
from ep64_variants import VARIANTS

ROOT = Path(__file__).resolve().parents[3]
SUITES = {
    "smoke": "upstream,full",
    "small": "full,no_inline,no_wave,no_prefix,no_early_issue,keep2,keep3,keep_max",
    "compute": "full,no_origins,no_bias,no_reverse,no_split,no_reuse,no_native_b,act64,no_defer_store,no_flag_group",
    "transport": "full,no_udma,no_batch,early_quiet,no_dense,no_first_tile",
    "shared": "full,serial_route,aiv_writeback,no_reuse,no_native_b,no_defer_store,no_flag_group",
    "new": "full,early_reduce,first_expert,cast4,cast8",
    "all": ",".join(VARIANTS),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def quantiles(samples):
    values = sorted(samples)

    def percentile(p):
        pos = (len(values) - 1) * p
        i = int(pos)
        return values[i] + (pos - i) * (values[math.ceil(pos)] - values[i])

    return [percentile(p) for p in (0.5, 0.95, 0.99)]


def timings(samples):
    """Recompute max over ranks for each individual launch, never over rank means."""
    if len(samples) != 64:
        raise ValueError("Missing rank samples")
    for data in samples:
        if [block["timer"] for block in data] != [False, True, True, False]:
            raise ValueError("Unexpected timer phases")
        for block in data:
            xs = block["duration_us"]
            if len(xs) != 30 or any(not math.isfinite(x) or x <= 0 for x in xs):
                raise ValueError("Expected 30 finite positive times per phase")
    phases = [[max(times) for times in zip(*(data[i]["duration_us"] for data in samples))] for i in range(4)]
    p50, p95, p99 = quantiles(phases[0] + phases[3])
    on = statistics.median(phases[1] + phases[2])
    return dict(
        p50_us=p50,
        p95_us=p95,
        p99_us=p99,
        timer1_p50_us=on,
        timer_cost_pct=100 * (on / p50 - 1),
        first_off_15th_us=sorted(phases[0])[14],
        last_off_15th_us=sorted(phases[3])[14],
    )


def read_case(run, bs):
    launch = load(run / "launch.json")
    stamp = load(run / "ep64_build.json")
    artifact = load(run / "artifacts.json")
    status = load(run / "success.json")
    if (
        status != {"run_id": run.name, "prepared_only": False}
        or launch["run_id"] != run.name
        or stamp["variant"] != launch["ep64_variant"]
        or stamp["commit"] != artifact["commit"]
        or len(launch["hosts"]) != 8
    ):
        raise ValueError(f"Run identity mismatch: {run}")
    config = launch["config"]
    case = run / f"bs_{bs}/rank_0/bs_{bs}"
    probe = load(case / "ep64_probe.json")
    if (
        sorted(r["rank"] for r in probe) != list(range(64))
        or len({r["transport"] for r in probe}) != 1
        or any(r["bs"] != bs or r["variant"] != stamp["variant"] for r in probe)
    ):
        raise ValueError(f"Missing or inconsistent path diagnostics: {case}")
    row = dict(
        variant=stamp["variant"],
        experts=config["model"]["num_experts"],
        bs=bs,
        routing=launch["routing"],
        input=launch["input"],
        transport=probe[0]["transport"],
        batching_cores=sum(p["batching_cores"] for p in probe),
        early_tokens=sum(p["early_tokens"] for p in probe),
        first_expert_rows=sum(p["first_expert_rows"] for p in probe),
        commit=stamp["commit"],
        wheel_sha256=artifact["wheel_sha256"],
        run=run.name,
    )
    if launch["mode"] == "accuracy":
        reports = sorted(load(case / "accuracy.json"), key=lambda x: x["rank"])
        if [r["rank"] for r in reports] != list(range(64)) or not all(
            r["passed"]
            and r["counts_equal"]
            and r["cumulative_counts_equal"]
            and r["finite"]
            and r["checked_token_count"] == bs
            for r in reports
        ):
            raise ValueError(f"Full check failed or incomplete: {case}")
        row.update(
            accuracy="PASS",
            max_mixed_error=max(r["max_mixed_error"] for r in reports),
            digest=hashlib.sha256("".join(r["output_sha256"] for r in reports).encode()).hexdigest(),
        )
    else:
        result = timings([load(run / f"bs_{bs}/rank_{rank}/bs_{bs}/timer_samples.json") for rank in range(64)])
        paired = load(case / "timer_pair.json")
        if (
            paired["backend"] != "mte_optimized"
            or paired["samples_per_mode"] != 60
            or paired["ranks"] != 64
            or not all(math.isclose(result[k], paired["timer0"][k]) for k in ("p50_us", "p95_us", "p99_us"))
        ):
            raise ValueError(f"Rank samples disagree with timer_pair.json: {case}")
        row.update(result)
    return row


def report(directory):
    jobs = load(directory / "runs.json")
    rows, reference, accuracy = [], {}, {}
    signature = None
    for name in jobs:
        run = directory.parent / name
        launch = load(run / "launch.json")
        key = [launch[k] for k in ("hosts", "config", "input", "routing")]
        key += [load(run / "ep64_build.json")["commit"], load(run / "artifacts.json")["cann"]]
        if signature is not None and signature != key:
            raise ValueError("Do not mix hardware, revisions, CANN, shapes or routing in one report")
        signature = key
        for bs in launch["config"]["bs_values"]:
            row = read_case(run, bs)
            if "accuracy" in row:
                accuracy[row["wheel_sha256"], bs] = row
                if row["variant"] == "full":
                    reference["digest", bs] = row["digest"]
            else:
                checked = accuracy.get((row["wheel_sha256"], bs))
                if checked is None:
                    raise ValueError("No matching full accuracy run for this wheel")
                row.update(
                    accuracy=checked["accuracy"],
                    digest=checked["digest"],
                    max_mixed_error=checked["max_mixed_error"],
                    accuracy_run=checked["run"],
                )
                if row["variant"] == "full":
                    reference["p50", bs] = row["p50_us"]
            rows.append(row)
    for row in rows:
        bs = row["bs"]
        if ("digest", bs) in reference:
            row["exact_vs_full"] = row["digest"] == reference["digest", bs]
        if "p50_us" in row and ("p50", bs) in reference:
            base = reference["p50", bs]
            row["delta_vs_full_us"] = row["p50_us"] - base
            row["delta_vs_full_pct"] = 100 * (row["p50_us"] / base - 1)
    if rows:
        with (directory / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            if "p50_us" in row:
                print(
                    f"{row['variant']:18s} BS={row['bs']:4} P50={row['p50_us']:9.3f} "
                    f"P95={row['p95_us']:9.3f} delta_us={row.get('delta_vs_full_us', float('nan')):+.3f} "
                    f"exact={row.get('exact_vs_full', 'N/A')}"
                )
        print("[CSV]", directory / "summary.csv", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Recompute a suite summary from the original files")
    parser.add_argument("--hosts-file", type=Path)
    parser.add_argument("--suite", choices=SUITES, default="smoke")
    parser.add_argument("--variants", help="Comma-separated override, e.g. full,no_udma,no_batch")
    parser.add_argument("--experts", type=int, choices=(384, 448), default=384)
    parser.add_argument("--bs", default="32,512")
    parser.add_argument("--input", choices=("fp8", "bf16"), default="fp8")
    parser.add_argument("--routing", choices=("balanced", "random", "skewed"), default="balanced")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--accuracy-only", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Also export traces on ranks 0-7")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args(argv)
    if args.report:
        return report(args.report.resolve())
    variants = (args.variants or SUITES[args.suite]).split(",")
    if not args.hosts_file or len(set(variants)) != len(variants) or set(variants) - VARIANTS.keys():
        parser.error("Supply --hosts-file and distinct names from " + ", ".join(VARIANTS))
    if any(not 1 <= int(s) <= 1025 for s in args.bs.split(",")):
        parser.error("Use 1..1024 or 1025 as a fallback check")
    directory = ROOT / "benchmark-runs" / f"flash_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    if not args.plan:
        directory.mkdir(parents=True)
        print("[SUITE]", directory, flush=True)
    completed = []
    for variant in variants:
        common = [
            "--shared-code",
            str(ROOT),
            "--hosts-file",
            str(args.hosts_file),
            "--ep64-variant",
            variant,
            "--ep64-experts",
            str(args.experts),
            "--bs-values",
            args.bs,
            "--input",
            args.input,
            "--routing",
            args.routing,
            "--timeout",
            str(args.timeout),
        ]
        if args.plan:
            common += ["--plan"]
        wheel = None
        for mode in ["accuracy"] if args.accuracy_only else ["accuracy", "perf"]:
            flags = ["--mode", mode]
            if mode == "perf":
                flags += ["--measure-timer"]
                if wheel:
                    flags += ["--wheel", wheel]
            if mode == "accuracy" or not args.trace:
                flags += ["--no-timer"]
            print("[EP64]", variant, mode, "fresh build" if mode == "accuracy" else "reuse accuracy wheel", flush=True)
            run = batch_launch.main(common + flags)
            if args.plan:
                continue
            wheel = load(run / "artifacts.json")["wheel"]
            completed.append(run.name)
            (directory / "runs.json").write_text(json.dumps(completed, indent=2), encoding="utf-8")
            report(directory)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, batch_launch.interrupt)
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"[ERROR] {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
