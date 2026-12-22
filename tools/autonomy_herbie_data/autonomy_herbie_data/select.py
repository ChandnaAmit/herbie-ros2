"""select: pick the frames worth labeling, and copy them out of the bag.

Groups, each a share of the target (select.shares in the config):
  near_failure   the planner found 0 or 1 good bands (band 1 or 2 failed),
                 spread evenly over the brightness buckets
  worked         2 or more good bands
  hard_negative  lots of grass or leaves in the lower image (vegetation >=
                 hard_negative_min_vegetation): teaches "not drivable"
  marks          within mark_window_s of an R1 mark
  spread         the rest, spread over the run and the brightness buckets

Planner verdicts come from the bag (path_planner only plans in Autonomous) or,
if `score --frames all` has been run with the current model, from that replay,
which covers every mode. Near-duplicates are never picked, and no two picked
frames are closer than min_gap_s. Picks are deterministic for a given seed.
"""
import csv
import random
from pathlib import Path

from autonomy_herbie_data import bag as bagmod
from autonomy_herbie_data import common
from autonomy_herbie_data.config import check_free_space, out_dir
from autonomy_herbie_data.score import ensure_manifest, model_tag

FIELDS = ["frame", "name", "bag_time", "mode", "brightness", "bucket", "vegetation",
          "good_bands", "verdict_source", "mark", "reason", "tags", "image"]


def _replay_verdicts(cfg, run_path, model_path):
    """{frame: good_bands} from a `score --frames all` replay of this model, if any."""
    tag = model_tag(model_path or cfg["model"], 1.0)
    p = out_dir(cfg, run_path, "score", f"{tag}__all", create=False) / "per_frame.csv"
    if not p.exists():
        return None, None
    with open(p, newline="") as f:
        return {int(r["frame"]): int(r["good_bands"]) for r in csv.DictReader(f)}, str(p)


def _pick(pool, n, chosen_times, min_gap, rng, buckets):
    """Up to n frames from pool, round-robin over brightness buckets, gap-respecting."""
    by_b = {}
    for r in pool:
        by_b.setdefault(r["bucket"], []).append(r)
    for lst in by_b.values():
        rng.shuffle(lst)
    order = [b for b in buckets if b in by_b] + [b for b in by_b if b not in buckets]
    picked = []
    while len(picked) < n and any(by_b[b] for b in order):
        for b in order:
            if len(picked) >= n:
                break
            while by_b[b]:
                r = by_b[b].pop()
                if all(abs(r["bag_time"] - t) >= min_gap for t in chosen_times):
                    picked.append(r)
                    chosen_times.append(r["bag_time"])
                    break
    return picked


def select(cfg, run_path, model_path=None, target=None, log=print):
    check_free_space(cfg)
    scfg = cfg["select"]
    target = int(target or scfg["target"])
    rows = [r for r in ensure_manifest(cfg, run_path, log) if not r["dup"]]
    replay, replay_path = _replay_verdicts(cfg, run_path, model_path)
    for r in rows:
        if replay is not None and r["frame"] in replay:
            r["gb"], r["src"] = replay[r["frame"]], "replay"
        elif r["good_bands"] is not None:
            r["gb"], r["src"] = r["good_bands"], "live"
        else:
            r["gb"], r["src"] = None, ""
        tags = []
        if r["gb"] is not None and r["gb"] <= 1:
            tags.append("near_failure")
        if r["gb"] is not None and r["gb"] >= cfg["score"]["usable_min_bands"]:
            tags.append("worked")
        if r["vegetation"] >= scfg["hard_negative_min_vegetation"]:
            tags.append("hard_negative")
        if r["mark"] is not None:
            tags.append("marks")
        r["tags"] = tags

    rng = random.Random(scfg["seed"])
    buckets = common.bucket_labels(cfg["brightness"]["buckets"])
    shares = scfg["shares"]
    quota = {g: int(round(target * shares[g])) for g in shares}
    chosen, chosen_times, reason = [], [], {}
    taken = set()
    for g in ("marks", "near_failure", "worked", "hard_negative"):
        pool = [r for r in rows if g in r["tags"] and r["frame"] not in taken]
        got = _pick(pool, quota[g], chosen_times, scfg["min_gap_s"], rng, buckets)
        for r in got:
            taken.add(r["frame"])
            reason[r["frame"]] = g
        chosen += got
        quota["spread"] += quota[g] - len(got)     # spare places go to spread
    # spread: even over the run's time, then brightness
    rest = [r for r in rows if r["frame"] not in taken]
    if rest and quota["spread"] > 0:
        t_lo, t_hi = rest[0]["bag_time"], rest[-1]["bag_time"]
        slots = max(1, quota["spread"])
        step = (t_hi - t_lo) / slots if t_hi > t_lo else 1.0
        for k in range(slots):
            window = [r for r in rest if t_lo + k * step <= r["bag_time"] < t_lo + (k + 1) * step
                      and r["frame"] not in taken]
            got = _pick(window, 1, chosen_times, scfg["min_gap_s"], rng, buckets)
            for r in got:
                taken.add(r["frame"])
                reason[r["frame"]] = "spread"
            chosen += got
    chosen.sort(key=lambda r: r["frame"])

    # copy the selected frames out of the bag, as recorded (no re-encoding)
    dest = out_dir(cfg, run_path)
    fdir = out_dir(cfg, run_path, "frames")
    for old in fdir.glob("*.jpg"):
        old.unlink()
    wanted = {r["frame"]: r for r in chosen}
    for i, t, st, jpeg in bagmod.iter_frames(run_path, cfg["topics"]["color"], wanted=set(wanted)):
        p = fdir / f"{wanted[i]['name']}.jpg"
        p.write_bytes(jpeg)
        wanted[i]["image"] = str(p)

    sel = dest / "selection.csv"
    with open(sel, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in chosen:
            w.writerow({"frame": r["frame"], "name": r["name"], "bag_time": r["bag_time"], "mode": r["mode"],
                        "brightness": r["brightness"], "bucket": r["bucket"], "vegetation": r["vegetation"],
                        "good_bands": "" if r["gb"] is None else r["gb"], "verdict_source": r["src"],
                        "mark": "" if r["mark"] is None else r["mark"], "reason": reason[r["frame"]],
                        "tags": ";".join(r["tags"]), "image": r.get("image", "")})

    def count(key):
        out = {}
        for r in chosen:
            k = reason[r["frame"]] if key == "reason" else r[key]
            out[k] = out.get(k, 0) + 1
        return out

    summary = {
        "run": Path(run_path).name, "target": target, "selected": len(chosen),
        "candidates_after_dedup": len(rows),
        "verdicts": "replay of every frame: " + replay_path if replay_path else "live planner (Autonomous frames only)",
        "by_reason": count("reason"), "by_brightness_bucket": count("bucket"), "by_mode": count("mode"),
        "min_gap_s": scfg["min_gap_s"], "seed": scfg["seed"],
        "outputs": {"selection": str(sel), "frames_dir": str(fdir)},
    }
    return common.write_summary(dest / "select_summary.json", "select", summary)
