import cv2
import numpy as np

start = 21060          # first t to process (0-based, inclusive)
end   = 25920          # exclusive bound: both t and t+step must be < end
step  = 1              # frame stride
MIN_ECC        = 0.90  # treat ECC fits scoring below this as failures
MIN_NORMAL_DOT = 0.95  # chosen normal must be within ~18 deg of the expected ground normal
CAM_HEIGHT = 1.5


def corridor_mask(shape, vp_xy, y_top, y_bot, k):
    """Perspective trapezoid for a road/runway, widening by k pixels per pixel below the VP."""
    h, w = shape[:2]
    vx, vy = vp_xy
    hw_top = k * (y_top - vy)
    hw_bot = k * (y_bot - vy)

    pts = np.array([
        [vx - hw_top, y_top],
        [vx + hw_top, y_top],
        [vx + hw_bot, y_bot],
        [vx - hw_bot, y_bot],
    ], np.int32)

    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def pick_ground_solution(Rs, normals, ref_norm1, ref_norm2, n_ground):
    """Index of the decomposition whose normal matches the ground, or None."""
    visible = cv2.filterHomographyDecompByVisibleRefpoints(Rs, normals, ref_norm1, ref_norm2)
    if visible is None or len(visible) == 0:
        return None

    candidates = visible.ravel().astype(int)
    alignment = [float(normals[j].ravel() @ n_ground) for j in candidates]
    k = int(np.argmax(alignment))
    return candidates[k] if alignment[k] > MIN_NORMAL_DOT else None


cap = cv2.VideoCapture("./data/2026-03-20_video_blackfly.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)

cap.set(cv2.CAP_PROP_POS_FRAMES, start)
ret, frame_t = cap.read()
h, w = frame_t.shape[:2]

# Camera intrinsics and distortion from calibration
fx, fy = 1091.0, 1091.0
cx, cy = 787.9, 611.7
K = np.array([
    [fx,  0.0, cx],
    [0.0, fy,  cy],
    [0.0, 0.0, 1.0],
])
dist_coeffs = np.array([-0.3217, 0.1410, 0.00004, -0.00022, -0.03554])  # k1, k2, p1, p2, k3

# Corridor of ground to track
vp_xy = (0.47 * w, 0.43 * h)
mask = corridor_mask(frame_t.shape, vp_xy, y_top=0.49 * h, y_bot=h - 1, k=3.2)

# Expected ground normal in camera coords (x right, y down, z forward)
pitch = np.arctan((cy - vp_xy[1]) / fy)
n_ground = np.array([0.0, np.cos(pitch), np.sin(pitch)])

# Undistortion maps
map1, map2 = cv2.initUndistortRectifyMap(K, dist_coeffs, None, K, (w, h), cv2.CV_32FC1)
valid_mask = cv2.remap(np.full((h, w), 255, np.uint8), map1, map2, cv2.INTER_NEAREST)
mask = cv2.bitwise_and(mask, valid_mask)

# Reference points inside the mask, used to pick among the 4 decomposition solutions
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

while idx + step < end:
    for _ in range(step - 1):
        cap.grab()
    ret, frame_tk = cap.read()
    if not ret:
        break
    n_read += 1

    frame_tk = cv2.remap(frame_tk, map1, map2, cv2.INTER_LINEAR)
    gray_tk = cv2.cvtColor(frame_tk, cv2.COLOR_BGR2GRAY)

    # Align frame t to frame t+step, starting from the last good fit
    ecc = None
    H = H_prev.copy()
    try:
        ecc, H = cv2.findTransformECC(
            gray_t, gray_tk, H, cv2.MOTION_HOMOGRAPHY, criteria, mask, 5
        )
    except cv2.error:
        pass

    v = yaw_rate = None
    if ecc is not None and ecc >= MIN_ECC:
        H64 = H.astype(np.float64)
        _, Rs, ts, normals = cv2.decomposeHomographyMat(H64, K)

        R_best = None
        if len(Rs) == 1 and not np.any(ts[0]):
            R_best, v = Rs[0], 0.0                    # stopped: no translation
        else:
            ref_norm2 = cv2.undistortPoints(cv2.perspectiveTransform(ref_pts1, H64), K, None)
            best = pick_ground_solution(Rs, normals, ref_norm1, ref_norm2, n_ground)
            if best is not None:
                R_best = Rs[best]
                shift_over_height = np.linalg.norm(-R_best.T @ ts[best])
                v = shift_over_height * CAM_HEIGHT * (fps / step) * 3.6

        if R_best is not None:
            H_prev = H.copy()                         # only keep fits that passed both checks
            rvec, _ = cv2.Rodrigues(R_best)
            yaw_rate = np.degrees(-rvec.ravel() @ n_ground) * (fps / step)

    speed_txt = f"{v:.1f} km/h" if v is not None else "n/a"
    yaw_txt = f"{yaw_rate:+.2f} deg/s" if yaw_rate is not None else "n/a"
    ecc_txt = f"{ecc:.4f}" if ecc is not None else "error"
    print(f"pair {idx} -> {idx + step}  ECC {ecc_txt}  v {speed_txt}  yaw {yaw_txt}")

    rows.append((idx, idx + step,
                 np.nan if v is None else v,
                 np.nan if yaw_rate is None else yaw_rate))

    if n_read % 5 == 0:
        preview = cv2.resize(cv2.bitwise_and(frame_tk, frame_tk, mask=mask),
                             None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        cv2.putText(preview, speed_txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(preview, yaw_txt, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("frame", preview)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    idx += step
    gray_t = gray_tk

np.savetxt(f"vo_step{step}.csv", rows, delimiter=",", fmt=["%d", "%d", "%.4f", "%.4f"],
           header="frame_t,frame_tk,speed_kmh,yaw_dps", comments="")

cap.release()
cv2.destroyAllWindows()