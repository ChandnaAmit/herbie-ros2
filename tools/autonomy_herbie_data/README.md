# autonomy_herbie_data

Turns a Herbie field run into sidewalk training data and a model scorecard.
Run it after every field run. You correct the draft labels in CVAT and train on
a desktop GPU (`training/`); the tool does the rest.

```
autonomy-herbie-data analyze   list every recorded frame:  manifest.csv
autonomy-herbie-data score     replay a model, usable-frame scorecard
autonomy-herbie-data select    pick ~350 frames to label:  selection.csv, frames/
autonomy-herbie-data prelabel  draft labels and overlays from the current model
autonomy-herbie-data export    frames + drafts as CVAT zips
autonomy-herbie-data import    corrected labels back from CVAT (or convert a YOLO polygon set)
```

Every subcommand takes `--run` (a folder name under `runs_dir` or a path;
default: the latest run) and `--model` (default from the config), prints one
JSON summary on stdout (logs go to stderr), and writes the same JSON next to
its files as `<step>_summary.json`. Outputs go to `~/herbie_data/<run folder name>/`.

## Running it

On the Jetson, use the data venv. It sees the herbie venv's packages
(Ultralytics, TensorRT) read-only and adds only the MCAP readers, so it never
changes `~/venvs/herbie`:

```bash
cd ~/herbie_ws/tools/autonomy_herbie_data
alias autonomy-herbie-data='~/venvs/data/bin/python -m autonomy_herbie_data'
```

No ROS is needed: bags are read with `mcap` and `mcap-ros2-support`, which
decode Herbie's custom messages from the definitions stored in each bag file.

On a desktop: `pip install -e ~/herbie_ws/tools/autonomy_herbie_data[model,test]` in a
venv with a CUDA PyTorch, then use `autonomy-herbie-data ...` with a `.pt` model
(`--model herbie_seg.pt`). The repo's `src/herbie_core` is found automatically;
no ROS or colcon build is needed.

## After a field run

```bash
autonomy-herbie-data analyze  --run 19691231_190410
autonomy-herbie-data score    --run 19691231_190410 --frames autonomous   # baseline: usable % by brightness
autonomy-herbie-data score    --run 19691231_190410 --frames all          # verdicts for every frame (helps select)
autonomy-herbie-data select   --run 19691231_190410
autonomy-herbie-data prelabel --run 19691231_190410
autonomy-herbie-data export   --run 19691231_190410
# label in CVAT (see export/cvat/HOW_TO.txt), export "Segmentation mask 1.1", then:
autonomy-herbie-data import   --run 19691231_190410 --zip ~/Downloads/task_export.zip
```

Scoring a new model on the same run, or on a folder of images with masks:

```bash
autonomy-herbie-data score --run 19691231_190410 --model ~/herbie_models/weights/herbie_seg_v2.pt
autonomy-herbie-data score --images ds/images/test_winter --masks ds/masks/test_winter --model herbie_seg_v2.pt
```

Converting the original YOLO-polygon training set to PNG masks:

```bash
autonomy-herbie-data import --format yolo-seg --src /path/yolo_seg --out /path/yolo_seg_masks
```

## Files per run (`~/herbie_data/<run>/`)

| File | From | What |
| --- | --- | --- |
| `run.json` | analyze | run identity from the bag: frames, bag times, fingerprint (no dates) |
| `manifest.csv` | analyze | one row per recorded color frame (see below) |
| `score/<model>__<frames>/` | score | `per_frame.csv`, `score_summary.json` |
| `selection.csv`, `frames/` | select | picked frames with the reason, as the original JPEGs |
| `prelabel/{masks,labels,overlays}/` | prelabel | draft PNG masks, YOLO polygons, review overlays |
| `export/cvat/` | export | `images.zip`, `annotations_segmask11.zip`, `HOW_TO.txt` |
| `labels/{images,masks,labels}/` | import | corrected labels in both training formats |

`manifest.csv` columns: `frame` (index of the color message in the run),
`name` (`<run>_f<index>`, the stem of every file made from this frame),
`bag_time`, `stamp` (camera), `mode`, `path_status`, `good_bands`,
`first_failed_band` (only where path_planner planned exactly this frame),
`brightness` (HSV V in front of the car), `bucket`, `vegetation` (share of
grass- or leaf-coloured pixels in the lower image), `mark`, `mark_dt`,
`dup`/`dup_of` (near-duplicate of an earlier kept frame).

## Label format

herbie_seg is Ultralytics' **semantic** task (not detection, not instance
segmentation): `nc: 1`, `names: {0: drivable_area}`, 640 px. Labels are PNG
masks, one per image with the same stem and size, pixel `1` = drivable_area,
`0` = background, `255` = ignore, with `masks_dir: masks` in `data.yaml`.
Ultralytics also accepts YOLO polygon `.txt` files (no `masks_dir`); the tool
writes those too, but polygons cannot hold holes (obstacles in the path).

## Config

`autonomy_herbie_data/default_config.yaml` holds every path, topic, threshold and
share. Pass a copy with only your changes: `--config my.yaml`. `--runs-dir`,
`--data-dir` and `--device` override single keys.

## Tests

```bash
cd ~/herbie_ws/tools/autonomy_herbie_data && ~/venvs/data/bin/python -m pytest -q tests
```

The tests write small synthetic bags with Herbie's real message definitions,
so they need no recorded run, ROS or GPU.

## Notes

- Run folders may be dated 1969/1970 (Jetson clock unset in the field). Runs
  are identified by folder name and the bag's own data. Without `--run`, the
  latest run is chosen by bag file time, which is wrong for those runs, so the
  tool lists them and asks for `--run`.
- `score` replays the recorded JPEG frames, not the raw camera frames
  path_planner saw. On field run 1 the replay agreed with the live planner's
  usable/not usable verdict on 93% of frames, and was a few points lower on
  the darkest ones. Compare models with each other on the same frames.
- Frames are not face-blurred. Keep them on your own machines.
