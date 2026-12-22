"""Configuration, run folders and output folders.

The defaults live in default_config.yaml next to this file. A user file passed
with --config is merged over them key by key, so it only needs the keys that
change.
"""
import copy
import datetime as _dt
import os
import shutil
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("default_config.yaml")
PLAUSIBLE_YEAR = 2020   # file times before this come from an unset clock


def deep_merge(base, override):
    """A copy of base with override's keys merged in, recursively for dicts."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path=None, overrides=None):
    with open(DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    if path:
        with open(os.path.expanduser(path)) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    for key in ("runs_dir", "data_dir", "model", "herbie_core_path"):
        if cfg.get(key):
            cfg[key] = os.path.expanduser(str(cfg[key]))
    return cfg


def is_run_folder(p):
    p = Path(p)
    return p.is_dir() and (p / "bag").is_dir() and any((p / "bag").glob("*.mcap"))


def _mtime(p):
    """Newest modification time of the run folder's bag files."""
    times = [f.stat().st_mtime for f in Path(p, "bag").glob("*.mcap")]
    return max(times) if times else Path(p).stat().st_mtime


def find_run(cfg, run=None, data_only_ok=False):
    """Resolve --run to a run folder.

    run may be a path, or a folder name under runs_dir. Without it, the latest
    run is the one with the highest run counter (r<counter>_... folders), else
    the one whose bag files were written last by the file system clock.
    That clock is wrong on runs started without network (1969/1970 dates), so
    such runs cannot be ordered: they are reported in `unordered` and should be
    named with --run.

    data_only_ok: for steps that need no bag (export, import), a run that
    exists only as <data_dir>/<run> is accepted, for example on a desktop that
    has the USB copy of the data folder but not the robot's bags.
    """
    if run:
        p = Path(os.path.expanduser(run))
        if not p.is_absolute() and not p.exists():
            p = Path(cfg["runs_dir"]) / run
        if not is_run_folder(p) and data_only_ok:
            d = Path(cfg["data_dir"]) / Path(run).name
            if (d / "selection.csv").exists():
                return d.resolve(), {"selected_by": "data folder (no bag)", "unordered": []}
        if not is_run_folder(p):
            raise FileNotFoundError(f"not a run folder (needs bag/*.mcap): {p}")
        return p.resolve(), {"selected_by": "argument", "unordered": []}

    runs = [p for p in Path(cfg["runs_dir"]).iterdir() if is_run_folder(p)]
    if not runs:
        raise FileNotFoundError(f"no run folders with bag/*.mcap in {cfg['runs_dir']}")
    # Runs named r<counter>_... (herbie_field.sh from December 19, 2026) are
    # ordered by their counter, which does not depend on the clock.
    from autonomy_herbie_data.core import load_herbie_core
    load_herbie_core(cfg)
    from herbie_core.report import latest_run, run_counter
    if any(run_counter(p.name) is not None for p in runs):
        name = latest_run([p.name for p in runs])
        return (Path(cfg["runs_dir"]) / name).resolve(), {"selected_by": "highest run counter", "unordered": []}
    plausible, unordered = [], []
    for p in runs:
        year = _dt.datetime.fromtimestamp(_mtime(p)).year
        (plausible if year >= PLAUSIBLE_YEAR else unordered).append(p)
    pool = plausible or runs
    latest = max(pool, key=_mtime)
    return latest.resolve(), {"selected_by": "latest bag file time",
                              "unordered": sorted(p.name for p in unordered)}


def out_dir(cfg, run_path, *parts, create=True):
    d = Path(cfg["data_dir"]) / Path(run_path).name
    d = d.joinpath(*parts)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def check_free_space(cfg, need_gb=None):
    """Raise if the data disk has less than min_free_gb free. Returns free GB."""
    target = Path(cfg["data_dir"])
    probe = target
    while not probe.exists():
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / 1e9
    need = cfg.get("min_free_gb", 5) if need_gb is None else need_gb
    if free_gb < need:
        raise OSError(f"only {free_gb:.1f} GB free under {probe}; need {need} GB (min_free_gb)")
    return free_gb
