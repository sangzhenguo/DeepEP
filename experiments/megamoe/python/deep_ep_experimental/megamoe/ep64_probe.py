"""Read diagnostic padding from one separate, untimed launch on all 64 ranks."""

from importlib.resources import files
import json

from .timer.w4a8.protocol import FIXED_NAMES, LAYOUT, MAX_DYNAMIC_ITER, N_CORE_COUNT


def decode(words, variant, bs, *, flash_shape=True):
    # Each physical group has the AIC, AIV0 and AIV1 in this order.
    if len(words) != N_CORE_COUNT or any(len(row) != 4 for row in words):
        raise ValueError("Unexpected EP64 timer shape")
    owners = words[2::3]
    path_ids = {int(row[0]) for row in owners}
    expected = 1 if variant == "no_udma" or bs > 1024 or not flash_shape else 2
    if path_ids != {expected}:
        raise RuntimeError(
            f"Expected path {expected} (1=MTE, 2=UDMA), observed {path_ids}. "
            "Check SHMEM UDMA, QPs, board, optimized kernel and wheel."
        )
    return dict(
        transport="udma" if expected == 2 else "mte",
        early_tokens=sum(int(row[1]).bit_count() for row in words),
        first_expert_rows=max(int(row[2]) for row in owners),
        batching_cores=sum(int(row[3]) for row in owners),
    )


def check_run(variant, buffer, bs, call, group, rank, case, model):
    stamp = json.loads(files(__package__).joinpath("configs", "_ep64_build.json").read_text())
    if stamp["variant"] != variant or buffer.last_launched_backend != "mte_optimized":
        raise RuntimeError(f"Wrong variant or kernel: {stamp}, {buffer.last_launched_backend}")
    if variant == "upstream":
        diagnostic = dict(transport="upstream_mte", early_tokens=0, first_expert_rows=0, batching_cores=0)
    else:
        timer = buffer.allocate_timer(bs=bs)
        call(timer)
        start = 2 * (len(FIXED_NAMES) + len(LAYOUT.names) * MAX_DYNAMIC_ITER)
        counters = timer.reshape(-1)[: LAYOUT.timing_counters].view(N_CORE_COUNT, LAYOUT.counters_per_core)
        flash_shape = (
            model["hidden"] == 5120
            and model["intermediate_hidden"] == 2304
            and model["num_experts"] in (384, 448)
            and model["num_topk"] == 6
            and model["num_shared_experts"] == 1
        )
        diagnostic = decode(
            counters[:, start : start + 4].contiguous().cpu().tolist(), variant, bs, flash_shape=flash_shape
        )
    diagnostic.update(variant=variant, rank=rank, bs=bs)
    peers = group.all_gather(diagnostic, f"Flash EP64 probe BS={bs}")
    if rank == 0:
        (case / "ep64_probe.json").write_text(json.dumps(peers, indent=2), encoding="utf-8")
        print(
            f"[EP64] variant={variant} bs={bs} transport={diagnostic['transport']} "
            f"early_tokens={sum(p['early_tokens'] for p in peers)} "
            f"batching_cores={sum(p['batching_cores'] for p in peers)}",
            flush=True,
        )
