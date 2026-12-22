"""autonomy-herbie-data command line. Every subcommand takes --run (default: the latest
run) and --model (default: the config's model), and writes a *_summary.json."""
import argparse
import contextlib
import json
import os
import sys

from autonomy_herbie_data.config import find_run, load_config


def _common(p):
    p.add_argument("--config", help="YAML file merged over the defaults")
    p.add_argument("--run", help="run folder path or name under runs_dir (default: latest)")
    p.add_argument("--model", help="model file (.pt or .engine); default from the config")
    p.add_argument("--runs-dir", help="override runs_dir")
    p.add_argument("--data-dir", help="override data_dir")
    p.add_argument("--device", help="override device, e.g. 0 or cpu")


def build_parser():
    ap = argparse.ArgumentParser(prog="autonomy-herbie-data", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="list every recorded frame in manifest.csv")
    _common(p)

    p = sub.add_parser("select", help="pick frames to label and copy them out")
    _common(p)
    p.add_argument("--target", type=int, help="how many frames (default select.target)")

    p = sub.add_parser("prelabel", help="draft labels and overlays from the model")
    _common(p)
    p.add_argument("--gamma", type=float, help="brighten frames before the model (drafts only)")

    p = sub.add_parser("score", help="replay scorecard for a model")
    _common(p)
    p.add_argument("--frames", choices=["autonomous", "all", "selected", "labeled"])
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--images", help="score a folder of images instead of a run")
    p.add_argument("--masks", help="with --images: PNG masks for IoU, same relative paths")
    p.add_argument("--out", help="with --images: output folder")

    p = sub.add_parser("export", help="frames and drafts for CVAT")
    _common(p)
    p.add_argument("--source", choices=["prelabel", "labels"], default="prelabel")

    p = sub.add_parser("import", help="corrected labels back from CVAT (or convert a YOLO polygon set)")
    _common(p)
    p.add_argument("--format", choices=["cvat", "yolo-seg"], default="cvat")
    p.add_argument("--zip", help="CVAT 'Segmentation mask 1.1' export (default: newest zip in <data>/<run>/import/)")
    p.add_argument("--src", help="yolo-seg: dataset folder with images/ and labels/")
    p.add_argument("--out", help="yolo-seg: output folder")
    return ap


def main(argv=None):
    """Only the final JSON summary goes to stdout; libraries' prints go to stderr."""
    a = build_parser().parse_args(argv)
    # Native libraries (TensorRT) write to file descriptor 1 directly, so move it too.
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            s = _run(a)
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
    print(json.dumps(s, indent=2))
    return 0


def _run(a):
    over = {}
    if a.runs_dir:
        over["runs_dir"] = a.runs_dir
    if a.data_dir:
        over["data_dir"] = a.data_dir
    if a.device:
        over["device"] = a.device
    cfg = load_config(a.config, over)
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731

    if a.cmd == "import" and a.format == "yolo-seg":
        from autonomy_herbie_data.exchange import import_yolo_seg
        if not (a.src and a.out):
            raise SystemExit("import --format yolo-seg needs --src and --out")
        return import_yolo_seg(cfg, a.src, a.out, log=log)
    if a.cmd == "score" and a.images:
        from autonomy_herbie_data.score import score_images
        return score_images(cfg, a.images, a.model, a.masks, a.out, a.gamma, log=log)

    run, how = find_run(cfg, a.run, data_only_ok=a.cmd in ("export", "import"))
    log(f"run: {run.name} ({how['selected_by']})")
    if how["unordered"]:
        log(f"note: these runs have no usable clock and cannot be ordered by time; name them with --run: "
            f"{', '.join(how['unordered'])}")
    if a.cmd == "analyze":
        from autonomy_herbie_data.analyze import analyze
        s = analyze(cfg, run, log=log)
    elif a.cmd == "select":
        from autonomy_herbie_data.select import select
        s = select(cfg, run, a.model, a.target, log=log)
    elif a.cmd == "prelabel":
        from autonomy_herbie_data.prelabel import prelabel
        s = prelabel(cfg, run, a.model, a.gamma, log=log)
    elif a.cmd == "score":
        from autonomy_herbie_data.score import score_run
        s = score_run(cfg, run, a.model, a.frames, a.gamma, log=log)
    elif a.cmd == "export":
        from autonomy_herbie_data.exchange import export
        s = export(cfg, run, a.source, log=log)
    elif a.cmd == "import":
        from autonomy_herbie_data.exchange import import_cvat
        s = import_cvat(cfg, run, a.zip, log=log)
    s["run_selected_by"] = how["selected_by"]
    return s
