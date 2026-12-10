import csv, sys
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader

GPS_EPOCH = 315964800   # Unix time of 1980-01-06
LEAP = 18               # GPS - UTC, s
WEEK = 2410             # same week as the truth CSV

def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

path = Path(sys.argv[1])
# Messages are zstd-compressed one by one, and only metadata.yaml says so,
# so open the bag folder even when given the .mcap inside it.
if path.suffix == ".mcap" and (path.parent / "metadata.yaml").exists():
    path = path.parent

with AnyReader([path]) as bag:
    def read(topic):
        conns = [c for c in bag.connections if c.topic == topic]
        for conn, _, raw in bag.messages(connections=conns):
            yield bag.deserialize(raw, conn.msgtype)

    # PC clock error against GPS, one sample per second
    pc, err = [], []
    for m in read("/novatel/oem7/time"):
        if m.clock_status != 0:   # 0 = VALID
            continue
            
        h = m.nov_header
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

# Number frames as the mp4 does: bag image i is video frame i + 1
# (measured with check_frames.py on the 2026-03-20 recording).
VIDEO_OFFSET = 1

with open("frames.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "gps_tow_s"])
    w.writerows((i + VIDEO_OFFSET, f"{t:.4f}") for i, t in enumerate(tow))

gap = np.diff(tow)
print(f"{len(tow)} images, median gap {np.median(gap)*1000:.1f} ms, gaps over 50 ms: {np.sum(gap > 0.05)}")
if len(tow) + VIDEO_OFFSET >= 25920:
    print(f"video frame 21060: {tow[21060 - VIDEO_OFFSET]:.2f}   "
          f"video frame 25919: {tow[25919 - VIDEO_OFFSET]:.2f}")


# ---- Plot the PC clock error and the scatter around the fit ----
import matplotlib.pyplot as plt

minutes = (pc - pc[0]) / 60
line = np.polyval(fit, pc - pc[0])
resid = err - line

fig, (top, bot) = plt.subplots(2, 1, sharex=True, figsize=(9, 7))

top.scatter(minutes, err * 1000, s=8, color="#257de0", label="GPS time messages")
top.plot(minutes, line * 1000, color="#191919", lw=1.5,
         label=f"Fit: {fit[1]*1000:+.1f} ms at start, {fit[0]*3.6e6:+.1f} ms/hour")
top.set_title("PC clock minus GPS time", loc="left")
top.set_ylabel("PC - GPS (ms)")

bot.axhspan(-scatter * 1000, scatter * 1000, color="#e7e7e7",
            label=f"±1 standard deviation ({scatter*1000:.2f} ms)")
bot.axhline(0, color="#191919", lw=1.5)
bot.scatter(minutes, resid * 1000, s=8, color="#257de0")
bot.set_title("Scatter around the fit", loc="left")
bot.set_ylabel("Distance from fit (ms)")
bot.set_xlabel("Minutes since first GPS time message")

for ax in (top, bot):
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.grid(color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    # legend sits above the plot so it never covers a point
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9, frameon=False)

fig.tight_layout()
fig.savefig("clock_error.png", dpi=200)
plt.show()