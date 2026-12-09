import cv2
import numpy as np
from collections import Counter

start = 21060          # first t to process (0-based, inclusive)
end   = 25920          # exclusive bound: both t and t+step must be < end
step  = 1              # frame stride
MIN_ECC        = 0.90  # treat ECC fits scoring below this as failures
MIN_NORMAL_DOT = 0.95  # chosen normal must be within ~18 deg of the expected ground normal
CAM_HEIGHT = 1.5

def corridor_mask(shape, vp_xy, y_top, y_bot, k=None, half_w_top=None):
    """Perspective trapezoid for a road/runway. Give either half_w_top or k."""
    h, w = shape[:2]
    vx, vy = vp_xy
    if k is None:
        if half_w_top is None:
            raise ValueError("need half_w_top or k")
        k = half_w_top / (y_top - vy)
    hw_top = k * (y_top - vy)
    hw_bot = k * (y_bot - vy)

    pts = np.array([
        [vx - hw_top, y_top],   # TL
        [vx + hw_top, y_top],   # TR
        [vx + hw_bot, y_bot],   # BR
        [vx - hw_bot, y_bot],   # BL
    ], np.int32)

    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask, pts


def pick_ground_solution(Rs, normals, ref_norm1, ref_norm2, n_ground):
    """Returns (index or None, n_visible, best_alignment)."""
    visible = cv2.filterHomographyDecompByVisibleRefpoints(Rs, normals, ref_norm1, ref_norm2)
    if visible is None or len(visible) == 0:
        return None, 0, float("nan")

    candidates = visible.ravel().astype(int)
    alignment = [float(normals[j].ravel() @ n_ground) for j in candidates]
    k = int(np.argmax(alignment))
    chosen = candidates[k] if alignment[k] > MIN_NORMAL_DOT else None
    return chosen, len(candidates), alignment[k]


cap =cv2.VideoCapture("./data/2026-03-20_video_blackfly.mp4")
if not cap.isOpened():
    raise RuntimeError("could not open video")

fps = cap.get(cv2.CAP_PROP_FPS)

cap.set(cv2.CAP_PROP_POS_FRAMES, start)
ret, frame_t = cap.read()              # frame(start)
if not ret:
    raise RuntimeError(f"could not read frame {start}")

h, w = frame_t.shape[:2]
vp_xy = (0.47 * w, 0.43 * h)
mask, pts = corridor_mask(
    frame_t.shape,
    vp_xy=vp_xy,
    y_top=0.49 * h,
    y_bot=h - 1,
    k=3.2,
)

# Create K matrix, specify intrinsics and distortion from calibration
fx, fy = 1091.0, 1091.0
cx = 788.9 - 1.0  # 787.9
cy = 612.7 - 1.0  # 611.7

K = np.array([
    [fx,  0.0, cx],
    [0.0, fy,  cy],
    [0.0, 0.0, 1.0],
], dtype=np.float64)

# Expected ground normal in camera coords (x right, y down, z forward).
# The horizon (vp) sits above the principal point when the camera is pitched down.
#pitch = np.arctan((cy - vp_xy[1]) / fy)
pitch = 0
n_ground = np.array([0.0, np.cos(pitch), np.sin(pitch)])

# OpenCV distortion order: [k1, k2, p1, p2, k3]
dist_coeffs = np.array(
    [-0.3217, 0.1410, 0.00004, -0.00022, -0.03554],
    dtype=np.float64,
)

# Precompute undistortion maps once
map1, map2 = cv2.initUndistortRectifyMap(
    K, dist_coeffs, None, K, (w, h), cv2.CV_32FC1
)
valid_mask = cv2.remap(
    np.full((h, w), 255, np.uint8), map1, map2, cv2.INTER_NEAREST
)
mask = cv2.bitwise_and(mask, valid_mask)

# Reference points inside the mask for disambiguating the 4 solutions
ys, xs = np.where(mask > 0)
sample = np.linspace(0, len(xs) - 1, 30, dtype=int)
ref_pts1 = np.column_stack([xs[sample], ys[sample]]).astype(np.float32).reshape(-1, 1, 2)
ref_norm1 = cv2.undistortPoints(ref_pts1, K, None)

criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5)

frame_t = cv2.remap(frame_t, map1, map2, cv2.INTER_LINEAR)
gray_t = cv2.cvtColor(frame_t, cv2.COLOR_BGR2GRAY)

H_prev = np.eye(3, dtype=np.float32)
idx = start
n_read = 0

rows = []
reject_counts = Counter()

while idx + step < end:
    eof = False
    for _ in range(step - 1):
        if not cap.grab():
            eof = True
            break
    if eof:
        break

    ret, frame_tk = cap.read()
    if not ret:
        break

    n_read += 1

    frame_tk = cv2.remap(frame_tk, map1, map2, cv2.INTER_LINEAR)
    gray_tk = cv2.cvtColor(frame_tk, cv2.COLOR_BGR2GRAY)

    H = H_prev.copy()
    ecc_raw = None                       # raw score; stays None if the solver threw
    try:
        ecc_raw, H = cv2.findTransformECC(
            gray_t, gray_tk, H, cv2.MOTION_HOMOGRAPHY, criteria, mask, 5
        )
    except cv2.error:
        pass

    ecc_ok = ecc_raw is not None and ecc_raw >= MIN_ECC
    H_prev = H.copy() if ecc_ok else np.eye(3, dtype=np.float32)   # don't poison next frame

    R_best = v = yaw_rate = None
    why = ""

    if not ecc_ok:
        why = "ECC error" if ecc_raw is None else f"ECC {ecc_raw:.3f} < {MIN_ECC}"
        reject_counts["ecc"] += 1
    else:
        H64 = H.astype(np.float64)
        _, Rs, ts, normals = cv2.decomposeHomographyMat(H64, K)

        ref_pts2 = cv2.perspectiveTransform(ref_pts1, H64)
        ref_norm2 = cv2.undistortPoints(ref_pts2, K, None)

        best, n_vis, dot = pick_ground_solution(Rs, normals, ref_norm1, ref_norm2, n_ground)
        if best is None:
            why = f"{n_vis} visible, best normal dot {dot:.3f} (need > {MIN_NORMAL_DOT})"
            reject_counts["normal"] += 1
        else:
            R_best = Rs[best]
            cam_shift_over_height = np.linalg.norm(-R_best.T @ ts[best])
            v = cam_shift_over_height * CAM_HEIGHT * (fps / step) * 3.6
            reject_counts["ok"] += 1

        if len(Rs) == 1 and not np.any(ts[0]):
            R_best, v, why = Rs[0], 0.0, ""   # stopped: OpenCV reports no translation

        if R_best is not None:
            rvec, _ = cv2.Rodrigues(R_best)
            yaw_rate = np.degrees(-rvec.ravel() @ n_ground) * (fps / step)

    speed = f"{v:.1f} km/h" if v is not None else "n/a"
    yaw = f"{yaw_rate:+.2f} deg/s" if yaw_rate is not None else "n/a"
    score = f"{ecc_raw:.4f}" if ecc_raw is not None else "error"
    print(f"pair {idx} -> {idx + step}  ECC {score}  v {speed}  yaw {yaw}"
          + (f"  [{why}]" if why else ""))

    rows.append((idx, idx + step,
                 np.nan if v is None else v,
                 np.nan if yaw_rate is None else yaw_rate))

    if n_read % 5 == 0:
        result = cv2.bitwise_and(frame_tk, frame_tk, mask=mask)
        preview = cv2.resize(result, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        cv2.putText(preview, speed, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(preview, yaw, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("frame", preview)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    idx += step
    gray_t = gray_tk

np.savetxt(f"vo_step{step}.csv", rows, delimiter=",", fmt=["%d", "%d", "%.4f", "%.4f"],
           header="frame_t,frame_tk,speed_kmh,yaw_dps", comments="")

cap.release()
cv2.destroyAllWindows()

print(dict(reject_counts))   # e.g. {'ok': 1200, 'normal': 3100, 'ecc': 40}