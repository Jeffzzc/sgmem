"""Time-aligned allocator replay and GPU capacity charts. No live dependencies."""

from collections import Counter, defaultdict
from pathlib import Path
from bisect import bisect_left
import heapq
from sgmem import analysis, common, pie

MIB = 1 << 20
LABEL = dict(
    weights="Model Weights",
    kv_cache="KV Cache",
    workspace="Operator Workspace",
    graph="Torch Graph Pool",
    activation="Activation (estimated)",
    inactive_free="Allocator slack / rounding",
    unknown_torch="Unclassified Torch",
    persistent_buffer="Persistent buffers",
    communication="Torch communication",
    static_io="Static I/O",
    kv_metadata="KV metadata",
    sampling="Sampling",
    logits="Logits",
    transient="Other request tensors",
    pending="Awaiting free",
    nccl="NCCL",
    sglang_custom_allreduce="Custom AllReduce",
    cuda_module_kernel_loading="Module static data",
    cublas_cublaslt="cuBLAS / Lt internal",
    cuda_context="CUDA Context",
    collector_instrumentation="Collector",
    free="Free",
    baseline="Baseline",
    residual="Unexplained",
    external="External incl. baseline",
    other="Other persistent",
)
COLORS = dict(
    weights="#265089",
    kv_cache="#159e97",
    workspace="#9570ca",
    graph="#cc5090",
    activation="#ff853e",
    inactive_free="#9db5cd",
    free="#e1e8f0",
    baseline="#586478",
    nccl="#387dce",
    external="#5480b8",
    other="#607087",
    transient="#55b6a9",
    logits="#cf5061",
    sampling="#eab737",
    residual="#a78b72",
    cuda_context="#75b068",
    pending="#a588cd",
)
TEMP = ["transient", "pending", "sampling", "logits", "activation"]


def blocks(rows, rank, snapshot):
    return [
        r
        for r in rows
        if str(r["rank"]) == str(rank)
        and r["snapshot"] == snapshot
        and r.get("row_role", "block") == "block"
    ]


def category(r):
    return "graph" if r["pool"] == "graph_private" else r["purpose"]


def split(rows, rank, snapshot):
    result = Counter()
    for r in blocks(rows, rank, snapshot):
        result[category(r)] += int(r["bytes"])
    return result


def external(row):
    result = Counter(baseline=int(row["D_bytes"]))
    for key, n in row.items():
        if key.startswith(("ext_", "diff_")) and key.endswith("_bytes") and n:
            result[key.split("_", 1)[1][:-6]] += int(n)
    return result


def capacity(out, stem, values, total, subtitle):
    if (
        not total
        or any(n < 0 for n in values.values())
        or sum(values.values()) != total
    ):
        return False
    slices = []
    for i, (key, n) in enumerate(Counter(values).most_common()):
        if not n:
            continue
        color = COLORS.get(key)
        rgb = (
            tuple(bytes.fromhex(color[1:]))
            if color
            else pie.PALETTE[i % len(pie.PALETTE)]
        )
        slices.append(dict(label=LABEL.get(key, key), bytes=n, color=rgb))
    common.write_csv_rows(out / f"{stem}.csv", ["label", "bytes"], slices)
    return pie.draw_pie(
        out / f"{stem}.png",
        out / f"{stem}.svg",
        title=f"Complete GPU memory breakdown   /   {total / 1024**3:.2f} GiB",
        subtitle=subtitle,
        slices=slices,
        pct_decimals=3,
    )


def replay(run, rank, rows, start):
    meta = common.read_json(run / f"rank{rank}_history_meta.json") or {}
    if meta.get("truncated") or not meta.get("history_complete"):
        return None
    events = common.read_jsonl(run / f"rank{rank}_history.jsonl")
    if not events or len(events) != meta.get("event_count"):
        return None
    state = split(rows, rank, "ready")
    if sum(state.values()) != start:
        return None
    live = defaultdict(Counter)
    for r in blocks(rows, rank, "ready"):
        key = category(r)
        if key not in ("graph", "inactive_free"):
            live[int(r["address_start"])][key] += int(r["bytes"])
    # Snapshot block fragments may share an allocation. Reassemble by generation.
    snap = common.read_json(run / f"rank{rank}_snapshot_ready.json")
    if not meta.get("verification", {}).get("matched"):
        end = common.read_json(run / f"rank{rank}_snapshot_request_end.json")
        if (
            not end
            or not analysis.verify_history(
                analysis.replay_history(snap["segments"], events), end["segments"]
            )["matched"]
        ):
            return None
    groups = {}
    for seg in snap["segments"]:
        for b in seg["blocks"]:
            if b["state"] in analysis.ACTIVE_STATES:
                groups[int(b["address"])] = Counter()
    bases = sorted(groups)
    for addr, parts in live.items():
        idx = bisect_left(bases, addr + 1) - 1
        if idx >= 0:
            groups[bases[idx]].update(parts)
    delta = []
    for e in events:
        t = int(e.get("time_us") or 0)
        if not t:
            continue
        a = e["action"]
        addr = int(e.get("addr") or 0)
        n = int(e.get("size") or 0)
        private = analysis.normalize_pool_id(e.get("pool_id")) != analysis.DEFAULT_POOL
        change = Counter()
        if a in ("segment_alloc", "segment_free"):
            change["graph" if private else "inactive_free"] = (
                n if a == "segment_alloc" else -n
            )
        elif a == "alloc" and not private:
            key = analysis.classify_frames(analysis.trim_frames(e.get("frames")))
            if key not in TEMP:
                key = "transient"
            groups[addr] = Counter({key: n})
            change[key] += n
            change["inactive_free"] -= n
        elif a in ("free_requested", "free_completed") and addr in groups:
            old = groups.pop(addr)
            change.subtract(old)
            if a == "free_requested":
                groups[addr] = Counter(pending=sum(old.values()))
                change.update(groups[addr])
            else:
                change["inactive_free"] += sum(old.values())
        if change:
            delta.append((t, change))
    return state, sorted(delta, key=lambda pair: pair[0])


def timeline(run, out, rows, ready, end):
    if not ready or {r["rank"] for r in end} != {r["rank"] for r in ready}:
        return None
    start = Counter()
    streams = []
    steps = []
    for r in ready:
        rank = int(r["rank"])
        data = replay(run, rank, rows, int(r["R_bytes"]))
        if not data:
            return None
        start.update(data[0])
        streams.append(data[1])
        if not (run / f"rank{rank}_steps.csv").is_file():
            return None
        for step in common.read_csv_dicts(run / f"rank{rank}_steps.csv"):
            if step["phase"] == "business":
                steps.append(
                    (
                        int(step["wall_start_us"]),
                        int(step["wall_end_us"]),
                        step["is_decode"].lower() == "true",
                    )
                )
    if not steps:
        return None
    left = min(s[0] for s in steps)
    right = max(s[1] for s in steps)
    if right <= left:
        return None
    decode = min((s[0] for s in steps if s[2]), default=right)
    nv = defaultdict(list)
    for s in common.read_csv_dicts(run / "nvml.csv"):
        nv[s["uuid"]].append((int(s["wall_ns"]) // 1000, int(s["free_bytes"])))
    samples = [sorted(nv[r["uuid"]]) for r in ready]
    if not all(samples):
        return None
    total = sum(int(r["T_bytes"]) for r in ready)

    def measure(t):
        free = 0
        for seq in samples:
            i = bisect_left(seq, (t,))
            free += min(seq[max(0, i - 1) : i + 1], key=lambda p: abs(t - p[0]))[1]
        v = start.copy()
        v["free"] = free
        v["external"] = total - free - sum(start.values())
        return v

    points = []
    peak = None
    # Preserve short-lived activation peaks even within one NVML sample.
    grid = [(left + i * (right - left) // 600, Counter()) for i in range(601)]
    for t, change in heapq.merge(*streams, grid, key=lambda pair: pair[0]):
        start.update(change)
        if left <= t <= right:
            v = measure(t)
            points.append((t, v))
            if peak is None or v["activation"] > peak[1]["activation"]:
                peak = (t, v)
    if any(min(v.values()) < 0 for _, v in points):
        return None
    if sum(start.values()) != sum(int(r["R_bytes"]) for r in end):
        return None
    keys = sorted(set().union(*(v.keys() for _, v in points)))
    common.write_csv_rows(
        out / "inference_stack.csv",
        ["wall_us", "elapsed_us", "phase"] + keys,
        [
            dict(
                wall_us=t,
                elapsed_us=t - left,
                phase="decode" if t >= decode else "prefill",
                **{k: v[k] for k in keys},
            )
            for t, v in points
        ],
    )
    draw_stack(out, points, decode, len(ready))
    t, v = peak
    v = v.copy()
    outside = v.pop("external")
    # Only carry forward buckets identical at both boundaries for each GPU.
    for r in ready:
        other = next(x for x in end if x["rank"] == r["rank"])
        final = external(other)
        for k, n in external(r).items():
            if n and n == final[k]:
                v[k] += n
                outside -= n
    v["residual"] = outside
    rendered = capacity(
        out,
        "capacity",
        v,
        total,
        f"{len(ready)} GPUs   /   Estimated activation peak at {(t - left) / 1000:.2f} ms   /   NVML nearest sample",
    )
    return (t - left) / 1000, v, rendered


def draw_stack(out, points, decode, ranks):
    left, right = points[0][0], points[-1][0]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="900" viewBox="0 0 1500 900" font-family="DejaVu Sans, sans-serif"><rect width="100%" height="100%" fill="#f7f9fc"/>'
    ]
    try:
        from PIL import Image, ImageDraw, ImageFont

        im = Image.new("RGB", (1500, 900), "#f7f9fc")
        draw = ImageDraw.Draw(im)
    except ImportError:
        draw = None

    def label(x, y, s, size=16):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="#162a47">{pie._escape(s)}</text>'
        )
        if draw:
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", size)
            except OSError:
                font = ImageFont.load_default()
            draw.text((x, y - size), s, fill="#162a47", font=font)

    def poly(coords, color):
        svg.append(
            '<polygon fill="'
            + color
            + '" points="'
            + " ".join(f"{x},{y}" for x, y in coords)
            + '"/>'
        )
        if draw:
            draw.polygon(coords, fill=color)

    def xat(t):
        return 95 + round(1080 * (t - left) / (right - left))

    label(55, 55, f"Inference memory   /   {ranks} ranks", 31)
    label(
        55,
        89,
        "Wall time from first forward   |   Stacked GPU usage above, request tensors expanded below",
        18,
    )
    label(95, 134, "PREFILL" if decode > left else "DECODE")
    if left < decode < right:
        label(min(1100, xat(decode) + 5), 134, "DECODE")
    main = [
        "weights",
        "kv_cache",
        "workspace",
        "graph",
        "other",
        "inactive_free",
        "external",
    ] + TEMP
    bins = {}
    for t, v in points:
        x = xat(t)
        if x not in bins or sum(v[k] for k in TEMP) > sum(bins[x][k] for k in TEMP):
            bins[x] = v
    for top, height, keys, unit in [
        (155, 295, main, 1024 * MIB),
        (560, 215, TEMP, MIB),
    ]:

        def values(v):
            return [
                v[k]
                if k != "other"
                else sum(n for j, n in v.items() if j not in main and j != "free")
                for k in keys
            ]

        data = [(x, values(v)) for x, v in bins.items()]
        ceiling = max(max(sum(vals) for _, vals in data), unit) * 1.05
        if top == 560:
            label(95, 536, "Request tensors   /   peak transient sample per pixel", 20)
        for j in range(5):
            y = top + round(height * j / 4)
            label(13, y + 5, f"{ceiling * (4 - j) / 4 / unit:.1f}", 14)
            poly([(95, y), (1175, y), (1175, y + 1), (95, y + 1)], "#d7e0ed")
        label(17, top - 18, "GiB" if unit > MIB else "MiB")
        lower = [(x, top + height) for x, _ in data]
        for i, k in enumerate(keys):
            upper = [
                (x, top + height - round(height * sum(vals[: i + 1]) / ceiling))
                for x, vals in data
            ]
            poly(lower + upper[::-1], COLORS[k])
            lower = upper
            y = top + 21 * i
            poly([(1195, y), (1208, y), (1208, y + 13), (1195, y + 13)], COLORS[k])
            label(1217, y + 13, LABEL[k], 15)
        if left < decode < right:
            x = xat(decode)
            for y in range(top, top + height, 10):
                poly([(x, y), (x + 1, y), (x + 1, y + 5), (x, y + 5)], "#17283c")
        for i in range(7):
            label(
                82 + 180 * i, top + height + 25, f"{(right - left) * i / 6e6:.3f}s", 14
            )
    label(
        95,
        859,
        "Free capacity omitted. External = NVML used minus Torch reserved. Activation inferred from allocation stacks.",
        16,
    )
    (out / "inference_stack.svg").write_text("\n".join(svg + ["</svg>"]))
    if draw:
        im.save(out / "inference_stack.png")


def build(run, out, rows, recon):
    ready = [r for r in recon if r["checkpoint"] == "ready"]
    end = [r for r in recon if r["checkpoint"] == "request_end_idle"]
    if not ready or any(
        r.get(k) in (None, "")
        for r in ready + end
        for k in ("rank", "T_bytes", "R_bytes", "D_bytes", "F_median_bytes")
    ):
        return ""
    selected = end or ready
    if not selected:
        return ""
    idle = Counter()
    total = 0
    for r in selected:
        details = split(rows, int(r["rank"]), "request_end" if end else "ready")
        if sum(details.values()) != int(r["R_bytes"]):
            return ""
        idle.update(details)
        idle.update(external(r))
        idle["free"] += int(r["F_median_bytes"])
        idle["residual"] += int(r.get("E_new_bytes", r.get("E_bytes")))
        total += int(r["T_bytes"])
    output = ["## Complete GPU memory breakdown", ""]
    result = timeline(Path(run), out, rows, ready, end) if ready and end else None
    if result:
        t, v, ok = result
        output += [
            f"Estimated activation peak across ranks reached **{v['activation'] / MIB:.2f} MiB** at {t:.2f} ms. All slices use this same instant.",
            "Torch history is replayed from ready. Activation uses allocation-stack heuristics. Allocator slack includes rounding. NVML uses the nearest sample. External components equal at both checkpoints are held constant as estimates. Changes remain in the residual.",
            "",
        ]
        if ok:
            output += [
                "![Complete breakdown](capacity.svg)",
                "",
                "[Exact slice values](capacity.csv)",
                "",
            ]
        output += [
            "![Inference memory](inference_stack.svg)",
            "",
            "[Timeline in bytes](inference_stack.csv)",
            "",
        ]
    else:
        output += ["No verified business history. Only snapshot values are shown.", ""]
    stem = "capacity_idle" if result and result[2] else "capacity"
    if capacity(out, stem, idle, total, selected[0]["checkpoint"] + "   /   All ranks"):
        output += [
            "### Reconciled checkpoint",
            "",
            f"![Checkpoint breakdown]({stem}.svg)",
            "",
        ]
    output += [
        "Graph pool includes its active and inactive blocks exactly once. KV cache represents allocated capacity. Released activations have no idle slice.",
        "",
    ]
    return "\n".join(output)


def publish(out, sections, model, tp):
    """One standalone HTML file, including vector charts and readable tables."""
    from html import escape
    import re

    text = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GPU memory breakdown</title>
<style>body{font:16px/1.5 system-ui;color:#193052;background:#f2f5fa;margin:0}main{max-width:1320px;margin:auto;padding:3vw}svg{width:100%;height:auto}figure,section{background:white;padding:1rem;margin:1rem 0;border-radius:14px;overflow:auto}h1{letter-spacing:-1px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:6px 12px;border-bottom:1px solid #dbe5ef;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#e9eff8}summary{font-weight:600;cursor:pointer}p{overflow-wrap:anywhere}</style><main>""",
        f"<h1>GPU memory breakdown</h1><p>{escape(str(model))} · TP {tp}</p>",
    ]
    for line in sections.splitlines():
        match = re.search(r"!\[.*?\]\((\w+.svg)\)", line)
        if match:
            text.append("<figure>" + (out / match[1]).read_text() + "</figure>")
        elif line.startswith("### "):
            text.append(f"<h2>{escape(line[4:])}</h2>")
        elif line and not line.startswith(("[", "#")):
            text.append("<p>" + escape(line.replace("**", "")) + "</p>")
    for filename, title in [
        ("full_reconciliation", "Rank reconciliation"),
        ("reconciliation", "Torch reconciliation"),
        ("collector_coverage", "Native coverage"),
        ("coverage", "Torch coverage"),
        ("resource_counts", "CUDA resource counts"),
    ]:
        path = out / (filename + ".csv")
        if not path.exists():
            continue
        data = common.read_csv_dicts(path)
        if not data:
            continue
        text.append(
            f"<section><details><summary>{title}</summary><table><tr>"
            + "".join(f"<th>{escape(k)}</th>" for k in data[0])
            + "</tr>"
        )
        for r in data:
            text.append(
                "<tr>"
                + "".join(f"<td>{escape(str(v))}</td>" for v in r.values())
                + "</tr>"
            )
        text.append("</table></details></section>")
    (out / "report.html").write_text(
        "\n".join(text) + "</main></html>", encoding="utf-8"
    )
