import cv2
import numpy as np

start = 21060          # first t to process (0-based, inclusive)
end   = 25920          # exclusive bound: both t and t+step must be < end
step  = 1              # frame stride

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


cap = cv2.VideoCapture("./data/2026-03-20_video_blackfly.mp4")
if not cap.isOpened():
    raise RuntimeError("could not open video")

cap.set(cv2.CAP_PROP_POS_FRAMES, start)
ret, frame_t = cap.read()              # frame(start)
if not ret:
    raise RuntimeError(f"could not read frame {start}")

# Mask geometry depends only on frame size, so build it once.
h, w = frame_t.shape[:2]
mask, pts = corridor_mask(
    frame_t.shape,
    vp_xy=(0.47 * w, 0.43 * h),
    y_top=0.49 * h,
    y_bot=h - 1,
    k=3.2,
)

H = np.eye(3, dtype=np.float32)        # 3x3 identity for homography
H_prev = np.eye(3, dtype=np.float32)

criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 1e-6)

gray_t = cv2.cvtColor(frame_t, cv2.COLOR_BGR2GRAY)
idx = start                            # idx == frame number of frame_t
while idx + step <= end:
    # advance the decoder from idx to idx + step
    eof = False
    for _ in range(step - 1):
        if not cap.grab():
            eof = True
            break
    if eof:
        break

    ret, frame_tk = cap.read()         # frame(idx + step)
    if not ret:
        break

    # ---- process the pair (frame_t, frame_tk) ----
    gray_tk = cv2.cvtColor(frame_tk, cv2.COLOR_BGR2GRAY)

    H = H_prev.copy()                 # warm start instead of np.eye(3)
    try:
        correlation, H = cv2.findTransformECC(
            gray_t, gray_tk, H, cv2.MOTION_HOMOGRAPHY,
            criteria, mask, 5)
        H_prev = H.copy()
    except cv2.error:
        correlation = None
        H = H_prev.copy()             # keep the last good estimate

    

    score = f"{correlation:.4f}" if correlation is not None else "failed"

    if correlation is None or idx % 100 == 0:
        print(f"pair {idx} -> {idx + step}  ECC {score}")

    if idx % 5 == 0:
        result = cv2.bitwise_and(frame_tk, frame_tk, mask=mask)
        preview = cv2.resize(result, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        cv2.imshow("frame", preview)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # slide the window
    idx += step
    gray_t = gray_tk       

cap.release()
cv2.destroyAllWindows()