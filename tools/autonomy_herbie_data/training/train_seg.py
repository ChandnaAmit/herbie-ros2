#!/usr/bin/env python3
"""Fine-tune herbie_seg on the desktop (RTX 2070). NOT for the Jetson.

Starts from the current herbie_seg.pt, so what it learned from the old
sidewalk set is kept, and trains on the mixed old + winter dataset from
make_dataset.py. Brightness augmentation is weighted toward dark images:
Ultralytics' HSV value jitter (hsv_v) plus Albumentations RandomGamma and
RandomBrightnessContrast, because field run 1 failed on underexposed asphalt.

  python train_seg.py --data /path/herbie_seg_v2/data.yaml --model herbie_seg.pt

Needs: ultralytics (same version as the Jetson, 8.4.227), a CUDA build of
PyTorch, albumentations. The result is runs/semantic/herbie_seg_v2/weights/best.pt.
"""
import argparse


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="herbie_seg.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)        # the original run used 8 at 640
    ap.add_argument("--imgsz", type=int, default=640)      # must stay 640 (the planner's engine size)
    ap.add_argument("--hsv-v", type=float, default=0.6)    # original 0.4
    ap.add_argument("--name", default="herbie_seg_v2")
    ap.add_argument("--no-albumentations", action="store_true")
    a = ap.parse_args(argv)

    from ultralytics import YOLO
    extra = {}
    if not a.no_albumentations:
        import albumentations as A
        extra["augmentations"] = [
            # gamma above 100 darkens: biased toward the dark frames that failed
            A.RandomGamma(gamma_limit=(70, 190), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=(-0.35, 0.10), contrast_limit=(-0.2, 0.2), p=0.4),
            A.CLAHE(p=0.05),
            A.ImageCompression(quality_range=(70, 95), p=0.3),   # field frames are JPEG 80
        ]
    model = YOLO(a.model, task="semantic")
    model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, hsv_v=a.hsv_v,
                close_mosaic=10, patience=20, project="runs/semantic", name=a.name, **extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
