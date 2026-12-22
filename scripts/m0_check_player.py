#!/usr/bin/env python3
"""M0 check: did video_player deliver every MP4 frame, in order, once?

Compares the lockstep_stub log (n, stamp, md5 of image data) with frames
decoded directly from the MP4.

Usage: python scripts/m0_check_player.py VIDEO.mp4 STUB_LOG.csv
"""
import csv
import hashlib
import sys

import cv2


def main():
    video, log = sys.argv[1], sys.argv[2]
    cap = cv2.VideoCapture(video)
    want = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[:2] != (480, 848):
            frame = cv2.resize(frame, (848, 480), interpolation=cv2.INTER_AREA)
        want.append(hashlib.md5(frame.tobytes()).hexdigest())
    rows = list(csv.DictReader(open(log)))
    got = [r["md5"] for r in rows]
    stamps = [r["stamp"] for r in rows]

    print(f"MP4 frames: {len(want)}   received: {len(got)}")
    mismatches = [i + 1 for i, (a, b) in enumerate(zip(want, got)) if a != b]
    print(f"frames whose pixels differ from MP4 frame N: {len(mismatches)} {mismatches[:10]}")
    print(f"unique stamps: {len(set(stamps))}  increasing: {stamps == sorted(stamps)}")
    ok = len(want) == len(got) and not mismatches and len(set(stamps)) == len(stamps)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
