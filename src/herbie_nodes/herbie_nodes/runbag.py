"""Reading a run's bag (M5): run_report and hud_from_bag.

read_messages() yields (topic, message, bag time in s) in recording order,
for the topics asked for, straight from the MCAP files, so a bag left by a
power cut needs no repair first.
"""
import glob
import os
import re

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def bag_dir(run):
    """The run's bag folder if it has any MCAP file, else None."""
    d = os.path.join(run, "bag")
    return d if glob.glob(os.path.join(d, "*.mcap")) else None


def bag_files(bag):
    """The bag's MCAP files in recording order (bag_0, bag_1, ...)."""
    def index(path):
        m = re.search(r"_(\d+)\.mcap$", path)
        return int(m.group(1)) if m else 0
    return sorted(glob.glob(os.path.join(bag, "*.mcap")), key=index)


def read_messages(bag, topics, raw=False):
    """Each MCAP file is opened on its own, without metadata.yaml: after a
    power cut there is none, and `ros2 bag reindex` refuses a folder with
    an empty file. Empty or unreadable files are skipped; a file cut off
    mid-write is read as far as it goes."""
    for path in bag_files(bag):
        if os.path.getsize(path) == 0:
            continue
        reader = rosbag2_py.SequentialReader()
        try:
            reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                        rosbag2_py.ConverterOptions("cdr", "cdr"))
        except RuntimeError:
            continue
        types = {t.name: t.type for t in reader.get_all_topics_and_types()}
        wanted = [t for t in topics if t in types]
        if not wanted:
            continue
        reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))
        classes = {t: get_message(types[t]) for t in wanted}
        while True:
            try:
                if not reader.has_next():
                    break
                topic, data, t = reader.read_next()
            except RuntimeError:
                break       # cut off mid-write
            yield topic, (data if raw else deserialize_message(data, classes[topic])), t * 1e-9


def stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9
