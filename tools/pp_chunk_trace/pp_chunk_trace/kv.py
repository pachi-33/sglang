"""Host-side P→D intervals. Times share the forward trace's reference origin."""

from collections import defaultdict
from heapq import heappop, heappush

FIELDS = ("worker_id rank pp_rank dp_rank tp_rank cp_rank rid room last tokens pages "
          "token_start status attempts thread submit_ms queued_ms dequeued_ms ready_ms end_ms "
          "hold_ms queue_ms wait_ms send_ms total_ms uncertainty_ns").split()


def map_send(record, meta, clock, worker_id):
    row = {key: int(meta[key]) for key in ("rank", "pp_rank", "dp_rank", "tp_rank", "cp_rank")}
    row.update(worker_id=worker_id, token_start=record.get("token_start"))
    for key in ("rid", "room", "last", "tokens", "pages", "status", "attempts", "thread"):
        row[key] = record[key]
    if not isinstance(row["rid"], str) or row["status"] not in (
        "finished", "failed", "dummy", "skipped", "exception"
    ):
        raise ValueError("invalid KV identity or status")
    previous = None
    errors = []
    for key in ("submit", "queued", "dequeued", "ready", "end"):
        raw = record.get(key + "_ns")
        if raw is None and key == "ready" and row["status"] in ("skipped", "exception"):
            continue
        if type(raw) is not int or (previous is not None and raw < previous):
            raise ValueError("invalid KV boundaries")
        previous = raw
        row[key + "_ns"], error = clock.map_host(raw)
        errors.append(error)
    row["uncertainty_ns"] = max(errors)
    return row


def render(rows, origin, pid, rids, first_tid):
    events = []
    # Requests queued at the same time must not produce crossing Chrome slices.
    lanes = defaultdict(list)
    next_tid = first_tid
    rows.sort(key=lambda r: (r["submit_ns"], r["rank"]))
    for row in rows:
        rank, rid = row["rank"], row["rid"]
        label = rids.setdefault(rid, f"R{len(rids) + 1}")
        process = pid(row["dp_rank"], row["pp_rank"])
        heap = lanes[process, rank]
        if heap and heap[0][0] <= row["submit_ns"]:
            _, tid = heappop(heap)
        else:
            tid = next_tid
            next_tid += 1
            events.append(dict(ph="M", pid=process, tid=tid, name="thread_name",
                               args=dict(name=f"rank {rank} / KV send {len(heap) + 1}")))
        heappush(heap, (row["end_ns"], tid))
        for key in ("submit", "queued", "dequeued", "ready", "end"):
            if key + "_ns" in row:
                row[key + "_ms"] = (row[key + "_ns"] - origin) / 1e6
        row["total_ms"] = (row["end_ns"] - row["submit_ns"]) / 1e6
        phases = [("hold", "submit", "queued"), ("queue", "queued", "dequeued")]
        if "ready_ns" in row:
            phases.extend([("wait", "dequeued", "ready"), ("send", "ready", "end")])
        else:
            phases.append(("wait", "dequeued", "end"))
        for name, start, end in phases:
            row[name + "_ms"] = (row[end + "_ns"] - row[start + "_ns"]) / 1e6
        args = {k: row[k] for k in FIELDS if k in row}
        args["measured"] = "Host transfer worker, including control and retries"
        for name, start, end in phases:
            phase = "KV_" + name.upper()
            if end == "end" and row["status"] != "finished":
                phase = "KV_" + row["status"].upper()
            events.append(dict(ph="X", cat="pp_kv", name=f"{label} {phase}", pid=process,
                               tid=tid, ts=(row[start + "_ns"] - origin) / 1000,
                               dur=(row[end + "_ns"] - row[start + "_ns"]) / 1000,
                               args=args))
    return events
