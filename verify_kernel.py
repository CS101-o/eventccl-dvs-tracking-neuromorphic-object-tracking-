"""
Check that the compiled EventCCL kernel (numba) gives exactly the same results
as the original Python loop, and time both.

Subcommands
  reset       label-reset path: label_reset lowered to 500 so it runs many
              times; kernel vs Python loop compared batch by batch.
  trackers    end to end: every tracker A-G run twice on the same sequence, in
              two processes, one with DVS_NO_NUMBA=1 (Python loop) and one with
              the kernel. Every per-frame output (cx, cy, w, h) of every tracker
              must be bit-identical, plus G's track creation/deletion counts.
  clusters    cluster level, full sequences: for each config (tie-break x
              surface), both implementations get the same 33 ms batches; the
              returned cluster lists (order, id, centre, count, var_x, var_y)
              must be equal for EVERY batch; at the end the surface map, the
              dropped count and the reset count must be equal.
  throughput  EventCCL alone on full sequences in 33 ms batches: one warm-up
              call (compiles the kernel), then the median of --runs timed runs.

Exact equality is used everywhere (no tolerance). Results go to verification/.

Usage
  python verify_kernel.py reset
  python verify_kernel.py trackers --model models/foveal_csnn_fold0.pth \
      --seqs Godec/cliff-dive1 Kwon/trans Cehovin/torus
  python verify_kernel.py clusters --jobs 4            # all 49 sequences
  python verify_kernel.py throughput --seqs Kwon_VTD/skating2 Cehovin/hand --runs 3
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np

import config as C

OUT = "verification"
CONFIGS = [("recent", 1), ("first", 1), ("recent", 6), ("first", 6)]   # (tie_break, pool)


def frame_batches(t):
    """[a, b) index ranges of consecutive 33 ms batches over the whole sequence."""
    edges = np.searchsorted(t, np.arange(int(t[0]), int(t[-1]) + C.FRAME_US + 1, C.FRAME_US))
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def pooled(ev, p):
    if p == 1:
        return ev
    e = ev.copy(); e["x"] //= p; e["y"] //= p
    return e


def make_pair(pool, tie_break, **kw):
    from eventCCL import DVSEventCCL
    res = (-(-C.SENSOR_W // pool), -(-C.SENSOR_H // pool))
    return (DVSEventCCL(res, C.CCL_DT_US, C.CCL_MIN_EVENTS, tie_break, use_numba=False, **kw),
            DVSEventCCL(res, C.CCL_DT_US, C.CCL_MIN_EVENTS, tie_break, use_numba=True, **kw))


def compare_stream(ev, pool, tie_break, **kw):
    py, nb = make_pair(pool, tie_break, **kw)
    if not nb.use_numba:
        raise SystemExit("numba kernel not active (numba missing or DVS_NO_NUMBA set)")
    e = pooled(ev, pool)
    n_batches = n_clusters = 0
    first_bad = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a, b in frame_batches(e["t"]):
            ra, rb = py.process_events(e[a:b]), nb.process_events(e[a:b])
            n_batches += 1; n_clusters += len(ra)
            if ra != rb and first_bad is None:
                first_bad = {"batch": n_batches - 1, "python": ra[:3], "kernel": rb[:3]}
                break
    return {"tie_break": tie_break, "pool": pool, "events": int(len(e)), "batches": n_batches,
            "clusters_compared": n_clusters, "batches_identical": first_bad is None,
            "surface_identical": bool(np.array_equal(py.surface, nb.surface)),
            "dropped": [py.dropped, nb.dropped], "resets": [py.resets, nb.resets],
            "identical": (first_bad is None and np.array_equal(py.surface, nb.surface)
                          and py.dropped == nb.dropped and py.resets == nb.resets),
            "first_mismatch": None if first_bad is None else str(first_bad)}


def load_seq(seq):
    from data_utils import load_raw, transform_events
    raw, _, _ = load_raw(C.HDF5_PATH, seq)
    return transform_events(raw, C.EVENTS_TRANSFORM)


def labelled_sequences():
    from data_utils import list_sequences, find_csv
    return [s for s in list_sequences(C.HDF5_PATH) if find_csv(C.FIXED_CSV_DIR, s)]


# ---------------------------------------------------------------- reset ------
def cmd_reset(args):
    ev = load_seq(args.seq)[:args.events]
    out = []
    for tie_break, pool in CONFIGS:
        r = compare_stream(ev, pool, tie_break, label_reset=args.limit)
        r["label_reset"] = args.limit
        out.append(r)
        print(f"reset test {tie_break:<6} pool {pool}: {r['batches']} batches, "
              f"{r['clusters_compared']} clusters, resets py/kernel {r['resets']}, "
              f"identical={r['identical']}")
    ok = all(r["identical"] and r["resets"][0] >= 3 for r in out)
    save("reset_test.json", {"sequence": args.seq, "events": int(len(ev)), "passed": ok, "runs": out})
    print("PASSED" if ok else "FAILED (or fewer than 3 resets)")
    return 0 if ok else 1


# ------------------------------------------------------------- trackers ------
def dump_trackers(seq, model, out_path):
    """Run all trackers exactly as Automated_Evaluator does; save every output."""
    import torch
    torch.set_num_threads(1)
    from data_utils import load_raw, transform_events, load_labels, find_csv, frame_slices
    from Automated_Evaluator import ROSTER
    import eventCCL
    raw, _, _ = load_raw(C.HDF5_PATH, seq)
    ev = transform_events(raw, C.EVENTS_TRANSFORM)
    rows, _ = load_labels(find_csv(C.FIXED_CSV_DIR, seq))
    valid = [r for r in rows if np.isfinite(r["x"])]
    rows = rows[rows.index(valid[0]):]
    sx, sy = valid[0]["x"], valid[0]["y"]
    trackers = {n: cls(sx, sy, C.SENSOR_W, C.SENSOR_H, **({"model_path": model} if snn else {}))
                for n, (cls, snn) in ROSTER.items()}
    outs = {n: [] for n in trackers}
    for _, a, b in frame_slices(ev["t"], rows, C.FRAME_US):
        for n, trk in trackers.items():
            outs[n].append(trk.process_events(ev[a:b]))
    g = trackers["G_ShapeAware"].mot
    np.savez(out_path, numba=eventCCL._HAVE_NUMBA,
             g_created=len(g.engines), g_alive=len(g.tracks),
             **{n: np.array(v, dtype=np.float64) for n, v in outs.items()})


def cmd_trackers(args):
    res = {}
    for seq in args.seqs:
        paths = {}
        for mode, env_extra in (("python", {"DVS_NO_NUMBA": "1"}), ("kernel", {})):
            p = os.path.join(OUT, f"trk_{seq.replace('/', '_')}_{mode}.npz")
            env = {k: v for k, v in os.environ.items() if k != "DVS_NO_NUMBA"} | env_extra
            env["OMP_NUM_THREADS"] = "1"
            t0 = time.perf_counter()
            subprocess.run([sys.executable, __file__, "_dump", seq, args.model, p], env=env, check=True)
            print(f"{seq}: {mode} run {time.perf_counter() - t0:.0f} s")
            paths[mode] = p
        A, B = np.load(paths["python"]), np.load(paths["kernel"])
        assert not bool(A["numba"]) and bool(B["numba"]), "modes were not what they claim"
        per = {}
        for n in A.files:
            if n in ("numba",):
                continue
            same = bool(np.array_equal(A[n], B[n]))
            per[n] = {"identical": same, "frames": int(A[n].shape[0]) if A[n].ndim else None}
            if not same and A[n].ndim:
                d = np.flatnonzero(np.any(A[n] != B[n], axis=1))
                per[n]["first_diff_frame"] = int(d[0])
                per[n]["max_abs_diff"] = float(np.max(np.abs(A[n] - B[n])))
        g_created, g_alive = int(A["g_created"]), int(A["g_alive"])
        ok = all(v["identical"] for v in per.values())
        res[seq] = {"identical": ok, "G_tracks_created": g_created,
                    "G_tracks_deleted": g_created - g_alive, "trackers": per}
        print(f"{seq}: {'IDENTICAL' if ok else 'DIFFERENT'} across {len(per) - 2} trackers x "
              f"{per['A_CCL']['frames']} frames (x cx,cy,w,h); G created {g_created}, "
              f"deleted {g_created - g_alive} tracks")
        for n, v in per.items():
            if not v["identical"]:
                print(f"   {n}: {v}")
    ok = all(r["identical"] for r in res.values())
    save("tracker_equivalence.json", {"model": args.model, "passed": ok, "sequences": res})
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ------------------------------------------------------------- clusters ------
def _cluster_job(seq):
    ev = load_seq(seq)
    return seq, [compare_stream(ev, pool, tb) for tb, pool in CONFIGS]


def cmd_clusters(args):
    seqs = args.seqs or labelled_sequences()
    res, t0 = {}, time.time()
    if args.jobs > 1:
        import multiprocessing as mp
        it = mp.get_context("spawn").Pool(args.jobs).imap_unordered(_cluster_job, seqs)
    else:
        it = map(_cluster_job, seqs)
    for seq, runs in it:
        res[seq] = runs
        ok = all(r["identical"] for r in runs)
        print(f"[{len(res)}/{len(seqs)}] {seq}: {'identical' if ok else 'DIFFERENT'} "
              f"({runs[0]['events']:,} events, {sum(r['clusters_compared'] for r in runs):,} clusters, "
              f"{time.time() - t0:.0f} s)", flush=True)
    ok = all(r["identical"] for runs in res.values() for r in runs)
    total_ev = sum(runs[0]["events"] for runs in res.values())
    total_cl = sum(r["clusters_compared"] for runs in res.values() for r in runs)
    total_b = sum(r["batches"] for runs in res.values() for r in runs)
    save("cluster_equivalence.json", {"passed": ok, "configs": CONFIGS, "sequences": len(res),
                                      "events_per_config": total_ev, "batches_compared": total_b,
                                      "clusters_compared": total_cl, "results": res})
    print(f"{'PASSED' if ok else 'FAILED'}: {len(res)} sequences, {total_ev:,} events x {len(CONFIGS)} "
          f"configs, {total_b:,} batches, {total_cl:,} clusters compared")
    return 0 if ok else 1


# ----------------------------------------------------------- throughput ------
def cmd_throughput(args):
    from eventCCL import DVSEventCCL
    res = []
    for seq in args.seqs:
        ev = load_seq(seq)
        for pool in args.pools:
            e = pooled(ev, pool)
            batches = [e[a:b] for a, b in frame_batches(e["t"])]
            res_px = (-(-C.SENSOR_W // pool), -(-C.SENSOR_H // pool))
            row = {"sequence": seq, "events": int(len(e)), "pool": pool, "surface": list(res_px)}
            for impl in ("python", "kernel"):
                times = []
                for run in range(args.runs + 1):            # run 0 = warm-up, not counted
                    ccl = DVSEventCCL(res_px, C.CCL_DT_US, C.CCL_MIN_EVENTS, "recent",
                                      use_numba=(impl == "kernel"))
                    if run == 0 and impl == "python":
                        ccl.process_events(batches[0]); continue   # Python needs no compile
                    t0 = time.perf_counter()
                    for bt in batches:
                        ccl.process_events(bt)
                    if run > 0:
                        times.append(time.perf_counter() - t0)
                med = statistics.median(times)
                row[f"{impl}_runs_s"] = [round(t, 3) for t in times]
                row[f"{impl}_events_per_s_median"] = round(len(e) / med)
            row["speedup"] = round(row["kernel_events_per_s_median"] / row["python_events_per_s_median"], 1)
            res.append(row)
            print(f"{seq:<28} pool {pool} {len(e):>11,} ev  python {row['python_events_per_s_median']:>11,}/s  "
                  f"kernel {row['kernel_events_per_s_median']:>12,}/s  x{row['speedup']}", flush=True)
    import platform
    import numba
    save("throughput.json", {"tie_break": "recent", "batch": "33 ms frames", "runs": args.runs,
                             "warm_up": "one full pass before timing (kernel); first batch (python)",
                             "python": platform.python_version(), "numpy": np.__version__,
                             "numba": numba.__version__, "results": res})


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"-> {OUT}/{name}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_dump":
        dump_trackers(*sys.argv[2:5]); return 0
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reset"); r.add_argument("--seq", default="Kwon_VTD/skating2")
    r.add_argument("--events", type=int, default=600_000); r.add_argument("--limit", type=int, default=500)
    t = sub.add_parser("trackers"); t.add_argument("--model", required=True); t.add_argument("--seqs", nargs="+", required=True)
    c = sub.add_parser("clusters"); c.add_argument("--seqs", nargs="*"); c.add_argument("--jobs", type=int, default=1)
    h = sub.add_parser("throughput"); h.add_argument("--seqs", nargs="+", required=True)
    h.add_argument("--pools", nargs="+", type=int, default=[1, 2, 6]); h.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    return {"reset": cmd_reset, "trackers": cmd_trackers, "clusters": cmd_clusters,
            "throughput": cmd_throughput}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
