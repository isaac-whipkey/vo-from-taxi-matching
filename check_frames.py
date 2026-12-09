import sys
from pathlib import Path
import cv2
import numpy as np
from rosbags.highlevel import AnyReader

CHECK = [3000, 21060, 23000, 25900, 45000, 65000]   # bag image indices
SEARCH = 3                                          # try mp4 frames n-3 .. n+3

def prep(gray):
    """Shrink and normalise so brightness and colour differences don't matter."""
    small = cv2.resize(gray.astype(np.float32), (404, 310), interpolation=cv2.INTER_AREA)
    return (small - small.mean()) / (small.std() + 1e-6)

cap = cv2.VideoCapture(sys.argv[2])

def video_frame(n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)             # same seek main.py uses
    ok, img = cap.read()
    return prep(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) if ok else None

path = Path(sys.argv[1])
# Messages are zstd-compressed one by one, and only metadata.yaml says so,
# so open the bag folder even when given the .mcap inside it.
if path.suffix == ".mcap" and (path.parent / "metadata.yaml").exists():
    path = path.parent

with AnyReader([path]) as bag:
    conns = [c for c in bag.connections if c.topic == "/flir_blackfly/image_raw"]
    for i, (conn, _, raw) in enumerate(bag.messages(connections=conns)):
        if i not in CHECK:
            continue
        m = bag.deserialize(raw, conn.msgtype)
        pixels = np.asarray(m.data, dtype=np.uint8).reshape(m.height, m.step)
        channels = 3 if m.encoding in ("rgb8", "bgr8") else 1
        pixels = pixels[:, : m.width * channels].reshape(m.height, m.width, channels)
        ref = prep(pixels.mean(axis=2))             # also fine for Bayer images

        diff = {}
        for k in range(-SEARCH, SEARCH + 1):
            frame = video_frame(i + k)
            if frame is not None:
                diff[k] = np.mean(np.abs(frame - ref))
        best, second = sorted(diff, key=diff.get)[:2]
        note = "  (unclear, probably not moving)" if diff[second] < 1.15 * diff[best] else ""
        print(f"bag {i} = mp4 {i + best}  offset {best:+d}  "
              f"diff {diff[best]:.3f}, next best {diff[second]:.3f}  [{m.encoding}]{note}")
        if i >= max(CHECK):
            break