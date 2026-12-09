import csv, sys
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader

GPS_EPOCH = 315964800   # Unix time of 1980-01-06
LEAP = 18               # GPS - UTC, s
WEEK = 2410             # same week as the truth CSV

def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

with AnyReader([Path(sys.argv[1])]) as bag:
    def read(topic):
        conns = [c for c in bag.connections if c.topic == topic]
        for conn, _, raw in bag.messages(connections=conns):
            yield bag.deserialize(raw, conn.msgtype)

    # PC clock error against GPS, one sample per second
    pc, err = [], []
    for m in read("/novatel/oem7/time"):
        h = m.nov_header
        utc = GPS_EPOCH + h.gps_week_number * 604800 + h.gps_week_milliseconds / 1000 - LEAP
        pc.append(stamp(m))
        err.append(stamp(m) - utc)
    pc, err = np.array(pc), np.array(err)
    fit = np.polyfit(pc - pc[0], err, 1)
    scatter = np.std(err - np.polyval(fit, pc - pc[0]))
    print(f"PC - GPS: {fit[1]:+.3f} s at start, drift {fit[0]*3600:+.3f} s/hour, scatter {scatter:.3f} s")

    cam = np.array([stamp(m) for m in read("/flir_blackfly/image_raw")])

utc = cam - np.polyval(fit, cam - pc[0])
tow = utc + LEAP - GPS_EPOCH - WEEK * 604800

with open("frames.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "gps_tow_s"])
    w.writerows((i, f"{t:.4f}") for i, t in enumerate(tow))

gap = np.diff(tow)
print(f"{len(tow)} images, median gap {np.median(gap)*1000:.1f} ms, gaps over 50 ms: {np.sum(gap > 0.05)}")
if len(tow) >= 25920:
    print(f"frame 21060: {tow[21060]:.2f}   frame 25919: {tow[25919]:.2f}")