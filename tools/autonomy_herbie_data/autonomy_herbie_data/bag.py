"""Read a run's MCAP bag without ROS.

Uses the `mcap` and `mcap-ros2-support` libraries, which decode CDR messages
from the message definitions stored in each MCAP file, so custom Herbie
messages need no ROS install. Each file is opened on its own, without
metadata.yaml: after a power cut there is none, the last file can be empty,
and a file cut off mid-write is read as far as it goes.
"""
import hashlib
import re
from pathlib import Path

from mcap.reader import SeekingReader
from mcap.records import Channel, Message, Schema
from mcap.stream_reader import StreamReader
from mcap_ros2.decoder import DecoderFactory


def bag_files(run_path):
    """The run's MCAP files in recording order (bag_0, bag_1, ... bag_10)."""
    files = list(Path(run_path, "bag").glob("*.mcap"))

    def index(p):
        m = re.search(r"_(\d+)\.mcap$", p.name)
        return int(m.group(1)) if m else 0

    return sorted(files, key=lambda p: (index(p), p.name))


def stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _iter_file(path, topics):
    """(topic, decoded message, log time in s) from one file; tolerates truncation."""
    with open(path, "rb") as fh:
        try:
            reader = SeekingReader(fh, decoder_factories=[DecoderFactory()])
            summary = reader.get_summary()
        except Exception:
            summary = None
        if summary is not None:
            for _, ch, msg, dec in reader.iter_decoded_messages(topics=topics, log_time_order=True):
                yield ch.topic, dec, msg.log_time * 1e-9
            return
    # No summary: the file was cut off. Read its records front to back and stop
    # at the cut. (NonSeekingReader drops everything when the stream ends early.)
    schemas, channels, decoders = {}, {}, {}
    factory = DecoderFactory()
    want = set(topics)
    with open(path, "rb") as fh:
        try:
            for rec in StreamReader(fh).records:
                if isinstance(rec, Schema):
                    schemas[rec.id] = rec
                elif isinstance(rec, Channel):
                    channels[rec.id] = rec
                elif isinstance(rec, Message):
                    ch = channels.get(rec.channel_id)
                    if ch is None or ch.topic not in want:
                        continue
                    if ch.id not in decoders:
                        decoders[ch.id] = factory.decoder_for(ch.message_encoding, schemas.get(ch.schema_id))
                    yield ch.topic, decoders[ch.id](rec.data), rec.log_time * 1e-9
        except Exception:
            return


def read_messages(run_path, topics):
    """Every message on the given topics, file by file in recording order."""
    for path in bag_files(run_path):
        if path.stat().st_size == 0:
            continue
        try:
            yield from _iter_file(path, list(topics))
        except Exception:
            continue    # unreadable file: skip, keep the rest of the run


def run_identity(run_path, color_topic):
    """Who this run is, from the folder name and the bag's own data (no dates).

    fingerprint: a hash of the first color frames' camera stamps and the frame
    count, so the same recording is recognised even if the folder is renamed.
    """
    files = bag_files(run_path)
    first = last = None
    n_color = 0
    head = []
    for topic, msg, t in read_messages(run_path, [color_topic]):
        first = t if first is None else first
        last = t
        n_color += 1
        if len(head) < 5:
            head.append(f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}")
    fp = hashlib.sha1((",".join(head) + f"|{n_color}").encode()).hexdigest()[:16]
    return {
        "run_name": Path(run_path).name,
        "run_path": str(Path(run_path).resolve()),
        "bag_files": len(files),
        "bag_bytes": sum(f.stat().st_size for f in files),
        "color_frames": n_color,
        "bag_time_start_s": first,
        "bag_time_end_s": last,
        "duration_s": (last - first) if first is not None else 0.0,
        "fingerprint": fp,
        "note": "bag times are the recording clock (seconds since boot or since 1970); not a calendar date",
    }


def iter_frames(run_path, color_topic, wanted=None):
    """(frame index, bag time, camera stamp, JPEG bytes) for the run's color frames.

    The index counts every color message in recording order, the same way
    analyze numbers manifest rows. wanted: a set of indexes to return (None = all).
    Stops early once every wanted frame has been seen.
    """
    remaining = None if wanted is None else set(wanted)
    for i, (topic, msg, t) in enumerate(read_messages(run_path, [color_topic])):
        if remaining is not None:
            if i not in remaining:
                continue
            remaining.discard(i)
        yield i, t, stamp(msg.header), bytes(msg.data)
        if remaining is not None and not remaining:
            return
