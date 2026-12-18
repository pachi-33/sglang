"""Produce a PP and per-request KV view from an existing merged trace."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def _bounds(event):
    # Chrome trace uses microseconds. Compare integer ns at touching boundaries.
    start = round(event["ts"] * 1000)
    return start, start + round(event["dur"] * 1000)


def _stage(events, start, end):
    """Partition crossing rank envelopes so Perfetto can show one row per stage."""
    changes = defaultdict(list)
    complete = all(e["args"].get("complete", True) for e in events)
    for i, event in enumerate(events):
        a, b = _bounds(event)
        if a < b:
            changes[a].append((i, True))
            changes[b].append((i, False))
    active = {}
    left = start
    changes.setdefault(end, [])
    for right in sorted(changes):
        if left < right:
            if active:
                first = next(iter(active.values()))
                if len(active) == 1:
                    args = dict(first["args"], start_us=first["ts"], duration_us=first["dur"])
                else:
                    args = dict(forwards=[
                        dict(e["args"], start_us=e["ts"], duration_us=e["dur"])
                        for e in active.values()
                    ])
                yield dict(name=" + ".join(e["name"] for e in active.values()),
                           cat="stage_forward_envelope", ts=left / 1000, dur=(right - left) / 1000,
                           cname=first.get("cname", "good"), args=args)
            elif complete:
                yield dict(name="GAP", cat="gap", ts=left / 1000, dur=(right - left) / 1000,
                           cname="thread_state_sleeping",
                           args=dict(note="Outside forward, may include KV transfer or scheduling"))
        for i, entering in changes[right]:
            if entering:
                active[i] = events[i]
            else:
                del active[i]
        left = right


def _sends(events, label, rid, dp):
    # A logical segment may be written by every stage/rank. Merge replicas
    # before splitting concurrent *different* segments onto a single row.
    groups = defaultdict(list)
    for event in sorted(events, key=lambda e: e["ts"]):
        args = event["args"]
        key = (args.get("token_start"), args.get("tokens"))
        intervals = groups[key]
        start, end = _bounds(event)
        if end <= start:
            continue
        # Old captures lack offsets. Preserve adjacent sends even if lengths match.
        if not intervals or start > intervals[-1][1] or (
            key[0] is None and start == intervals[-1][1]
        ):
            intervals.append([start, end, set(), set()])
        span = intervals[-1]
        span[1] = max(span[1], end)
        span[2].add(args["pp_rank"])
        span[3].add(args["rank"])

    changes = defaultdict(list)
    for key, intervals in groups.items():
        for start, end, stages, ranks in intervals:
            changes[start].append((key, (stages, ranks)))
            changes[end].append((key, None))
    active = {}
    left = None
    for right in sorted(changes):
        if active:
            segments = [dict(token_start=offset, tokens=count,
                             pp_ranks=sorted(stages), ranks=sorted(ranks))
                        for (offset, count), (stages, ranks) in active.items()]
            counts = [str(n) if n is not None else "?" for _, n in active]
            title = f"{label} KV_SEND ({' + '.join(counts)} tokens)"
            args = dict(rid=rid, dp_rank=dp, segments=segments,
                        measured="Logical segment lengths during successful Host KV_SEND")
            if len(segments) == 1:
                args.update(segments[0])
            yield dict(name=title, cat="pp_kv", ts=left / 1000,
                       dur=(right - left) / 1000, cname="rail_animation", args=args)
        for key, value in changes[right]:
            if value is None:
                del active[key]
            else:
                active[key] = value
        left = right


def compact(trace):
    meta = trace["metadata"]
    if meta.get("view") == "compact":
        return trace
    labels = meta["requests"]
    stages = defaultdict(list)
    sends = defaultdict(list)
    for event in trace["traceEvents"]:
        if event.get("ph") != "X":
            continue
        args = event.get("args", {})
        if event.get("cat") == "stage_forward_envelope":
            stages[args["dp_rank"], args["pp_rank"]].append(event)
        elif (event.get("cat") == "pp_kv" and event["name"].endswith(" KV_SEND")
              and args.get("status") == "finished"):
            sends[args["dp_rank"], args["rid"]].append(event)
    if not stages:
        raise ValueError("Expected a full pp_chunk_trace trace.json with stage envelopes")
    bounds = [_bounds(e) for group in stages.values() for e in group]
    start = min(a for a, b in bounds)
    end = max(b for a, b in bounds)
    output = []
    tid = 0

    def track(name, slices):
        nonlocal tid
        tid += 1
        output.append(dict(ph="M", name="thread_name", pid=pid, tid=tid, args=dict(name=name)))
        output.append(dict(ph="M", name="thread_sort_index", pid=pid, tid=tid, args=dict(sort_index=tid)))
        output.extend(dict(e, ph="X", pid=pid, tid=tid) for e in slices)

    for dp in sorted({d for d, _ in stages} | {d for d, _ in sends}):
        pid = dp + 1
        output.append(dict(ph="M", name="process_name", pid=pid, args=dict(name=f"DP{dp}")))
        for d, pp in sorted(stages):
            if d == dp:
                track(f"PP{pp}", _stage(stages[d, pp], start, end))
        requests = (rid for d, rid in sends if d == dp)
        for rid in sorted(requests, key=lambda r: int(labels[r][1:])):
            track(f"{labels[rid]} KV", _sends(sends[dp, rid], labels[rid], rid, dp))
    note = ("GAP covers time outside recorded forward envelopes. KV_SEND is the union "
            "of successful Host send intervals per request, excluding queue and wait.")
    return dict(trace, traceEvents=output, metadata=dict(meta, view="compact", note=note))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.trace.with_name("summary_trace.json")
    if output.resolve() == args.trace.resolve():
        parser.error("Choose a different output path to preserve the original trace")
    result = compact(json.loads(args.trace.read_text(encoding="utf-8")))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
