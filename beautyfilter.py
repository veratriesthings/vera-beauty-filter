#!/usr/bin/env python3
"""A beauty filter that touches only one face in a video.

Per frame:
1. MediaPipe Face Landmarker finds faces (478 points each). Small faces (e.g. a video-call thumbnail) are found
   by YuNet first and then handed to MediaPipe as a tight crop (--small-faces), because MediaPipe's detector
   expects faces that fill a large part of the image.
2. Matching: every face is compared with a reference photo.
   - looks (default): YuNet + SFace turn a face into a 128-number feature vector, compared by cosine similarity
     (1 = identical). A face counts as "mine" above --threshold (default 0.55).
   - shape (only for comparison): Procrustes distance of rigid landmarks. In our test it picked whichever face
     was large on screen, so do not use it for real work.
3. Skin mask: face outline minus eyes, brows and lips, feathered.
4. Smoothing: bilateral filter (blurs flat areas, keeps edges), only inside the mask.
5. Steadiness: landmarks are averaged over time (exponential, --averaging 0 = off).

Measurement (--csv): mask edge jitter in pixels (scaled to 720p): deviation of the outline points from their
centered 5-frame mean, median per frame, for raw and averaged points in the same run, plus "lag"
(averaged vs. raw).

Usage:
  python beautyfilter.py IN.mp4 OUT.mp4 --ref me.png [--csv values.csv] [--overlay overlay.mp4]
                         [--averaging 0.5] [--small-faces]
Models: run ./download_models.sh once (see README).
"""
import argparse, csv, os, sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
LANDMARKER = os.path.join(MODELS, "face_landmarker.task")                         # Apache 2.0 (Google)
YUNET = os.path.join(MODELS, "face_detection_yunet_2023mar.onnx")                 # MIT (OpenCV Zoo)
SFACE = os.path.join(MODELS, "face_recognition_sface_2021dec.onnx")               # Apache 2.0 (OpenCV Zoo)

# MediaPipe Face Mesh indices (canonical face model)
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
        149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_R = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
BROW_L = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
BROW_R = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
RIGID = sorted(set(OVAL + [1, 2, 4, 5, 6, 168, 197, 195, 33, 133, 362, 263, 9, 151]))


def need(path):
    if not os.path.exists(path):
        sys.exit(f"Model missing: {path}. Run ./download_models.sh first.")
    return path


class Looks:
    """YuNet finds faces, SFace turns each into a feature vector, cosine similarity against the reference."""
    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(need(YUNET), "", (320, 320), 0.6, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(need(SFACE), "")

    def faces(self, img):
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, f = self.det.detect(img)
        return [] if f is None else list(f)

    def feature(self, img, f):
        return self.rec.feature(self.rec.alignCrop(img, f))

    def similarity(self, a, b):
        return float(self.rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))


def landmarker(num, mode=vision.RunningMode.VIDEO):
    opt = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=need(LANDMARKER)),
                                       running_mode=mode, num_faces=num,
                                       min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    return vision.FaceLandmarker.create_from_options(opt)


def points(lms, w, h):
    return np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float64)


def small_faces(fl, det, img, known):
    """YuNet finds small faces; MediaPipe gets a tight crop around each one not found yet."""
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, found = det.detect(img)
    new = []
    for f in ([] if found is None else found):
        mx, my = f[0] + f[2] / 2, f[1] + f[3] / 2
        if any(x <= mx <= x + bw and y <= my <= y + bh
               for x, y, bw, bh in (cv2.boundingRect(q[:, :2].astype(np.int32)) for q in known + new)):
            continue
        side = int(3 * max(f[2], f[3]))
        x0, y0 = max(0, int(mx - side / 2)), max(0, int(my - side / 2))
        crop = img[y0:min(h, y0 + side), x0:min(w, x0 + side)]
        scale = max(1.0, 256 / max(1, min(crop.shape[:2])))
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        r = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        cand = []
        for l in r.face_landmarks:
            p = points(l, crop.shape[1], crop.shape[0]) / scale
            p[:, 0] += x0; p[:, 1] += y0
            cand.append(p)
        if cand:
            new.append(min(cand, key=lambda p: np.linalg.norm(p[:, :2].mean(0) - (mx, my))))
    return new


def shape(p):
    s = p[RIGID].copy()
    s -= s.mean(0)
    return s / np.linalg.norm(s)


def shape_distance(a, b):
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    return float(np.linalg.norm(a @ (u @ np.diag([1, 1, d]) @ vt) - b))


def skin_mask(p, h, w):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [p[OVAL, :2].astype(np.int32)], 255)
    size = np.linalg.norm(p[33, :2] - p[263, :2])          # eye distance as scale
    for part in (EYE_L, EYE_R, BROW_L, BROW_R, LIPS):
        hole = np.zeros_like(m)
        cv2.fillPoly(hole, [p[part, :2].astype(np.int32)], 255)
        k = max(3, int(size * 0.12) | 1)
        m[cv2.dilate(hole, np.ones((k, k), np.uint8)) > 0] = 0
    k = max(3, int(size * 0.15) | 1)
    return cv2.GaussianBlur(m, (k, k), 0).astype(np.float32) / 255.0


def smooth(img, m, strength, size):
    x, y, bw, bh = cv2.boundingRect((m > 0.01).astype(np.uint8))
    if bw == 0:
        return img
    roi = img[y:y + bh, x:x + bw]
    d = max(5, int(size * 0.08))
    soft = cv2.bilateralFilter(cv2.bilateralFilter(roi, d, 40, d), d, 30, d)
    a = (m[y:y + bh, x:x + bw] * strength)[..., None]
    out = img.copy()
    out[y:y + bh, x:x + bw] = (roi * (1 - a) + soft * a).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--ref", required=True, help="reference photo of the face to retouch")
    ap.add_argument("--csv", help="write per-frame values (similarity, jitter, lag)")
    ap.add_argument("--overlay", help="also write a video with mask and mine/skip boxes")
    ap.add_argument("--averaging", type=float, default=0.5, help="weight of the previous frame, 0 = off, 0.9 = very slow")
    ap.add_argument("--strength", type=float, default=0.8)
    ap.add_argument("--match", choices=["looks", "shape"], default="looks")
    ap.add_argument("--threshold", type=float, default=None,
                    help="looks: min. cosine similarity (default 0.55); shape: max. distance (default 0.06)")
    ap.add_argument("--max-faces", type=int, default=4)
    ap.add_argument("--small-faces", action="store_true", help="second pass for small faces via YuNet (slower)")
    a = ap.parse_args()
    thr = a.threshold if a.threshold is not None else (0.55 if a.match == "looks" else 0.06)

    ref = cv2.imread(a.ref)
    if ref is None:
        sys.exit(f"Cannot read reference photo: {a.ref}")
    with landmarker(1, vision.RunningMode.IMAGE) as fl:
        r = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        sys.exit("No face found in the reference photo.")
    ref_shape = shape(points(r.face_landmarks[0], ref.shape[1], ref.shape[0]))
    looks = Looks() if a.match == "looks" else None
    if looks:
        rf = looks.faces(ref)
        if not rf:
            sys.exit("YuNet finds no face in the reference photo.")
        ref_feat = looks.feature(ref, max(rf, key=lambda f: f[2] * f[3]))

    def score(img, faces):
        if not looks:
            vals = [shape_distance(shape(p), ref_shape) for p in faces]
            ok = [v < thr for v in vals]
            return vals, (int(np.argmin(vals)) if any(ok) else None)
        found = looks.faces(img)
        vals = []
        for p in faces:
            x, y, bw, bh = cv2.boundingRect(p[:, :2].astype(np.int32))
            hit = [f for f in found if x <= f[0] + f[2] / 2 <= x + bw and y <= f[1] + f[3] / 2 <= y + bh]
            vals.append(looks.similarity(looks.feature(img, hit[0]), ref_feat) if hit else float("nan"))
        cand = [k for k, v in enumerate(vals) if v >= thr]
        return vals, (max(cand, key=lambda k: vals[k]) if cand else None)

    cap = cv2.VideoCapture(a.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    to720 = 720.0 / h
    out = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    ov = cv2.VideoWriter(a.overlay, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if a.overlay else None
    sfl = landmarker(2, vision.RunningMode.IMAGE) if a.small_faces else None
    sdet = cv2.FaceDetectorYN.create(need(YUNET), "", (320, 320), 0.6, 0.3, 5000) if a.small_faces else None

    rows, raw_hist, avg_hist, avg = [], [], [], None
    i = 0
    with landmarker(a.max_faces) as fl:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            r = fl.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), int(i * 1000 / fps))
            faces = [points(l, w, h) for l in r.face_landmarks]
            if sfl is not None:
                faces += small_faces(sfl, sdet, img, faces)
            vals, mine = score(img, faces)
            result, overlay = img, img.copy()
            if mine is not None:
                raw = faces[mine]
                avg = raw.copy() if avg is None or a.averaging <= 0 else a.averaging * avg + (1 - a.averaging) * raw
                m = skin_mask(avg, h, w)
                result = smooth(img, m, a.strength, np.linalg.norm(avg[33, :2] - avg[263, :2]))
                raw_hist.append(raw[OVAL, :2] * to720); avg_hist.append(avg[OVAL, :2] * to720)
                if ov is not None:
                    tint = np.zeros_like(img); tint[:] = (180, 120, 255)
                    overlay = (img * (1 - 0.45 * m[..., None]) + tint * 0.45 * m[..., None]).astype(np.uint8)
            else:
                avg = None
                raw_hist.append(None); avg_hist.append(None)
            if ov is not None:
                for k, p in enumerate(faces):
                    x, y, bw, bh = cv2.boundingRect(p[:, :2].astype(np.int32))
                    cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (90, 200, 60) if k == mine else (60, 60, 230), 3)
                    cv2.putText(overlay, f"{'mine' if k == mine else 'skip'} {vals[k]:.3f}", (x, max(20, y - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                ov.write(overlay)
            out.write(result)
            rows.append({"frame": i, "faces": len(faces), "mine": "" if mine is None else mine,
                         "scores": " ".join(f"{v:.4f}" for v in vals)})
            i += 1
    cap.release(); out.release()
    if ov is not None:
        ov.release()

    def jitter(hist, j):
        win = hist[j - 2:j + 3]
        if j < 2 or len(win) < 5 or any(x is None for x in win):
            return None
        return float(np.median(np.linalg.norm(hist[j] - np.mean(win, axis=0), axis=1)))

    for j, z in enumerate(rows):
        jr, ja = jitter(raw_hist, j), jitter(avg_hist, j)
        z["jitter_raw_px"] = "" if jr is None else f"{jr:.3f}"
        z["jitter_averaged_px"] = "" if ja is None else f"{ja:.3f}"
        z["lag_px"] = "" if raw_hist[j] is None else \
            f"{float(np.median(np.linalg.norm(avg_hist[j] - raw_hist[j], axis=1))):.3f}"
    if a.csv and rows:
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)

    def med(k):
        xs = [float(z[k]) for z in rows if z.get(k)]
        return f"{np.median(xs):.3f}" if xs else "-"
    print(f"frames {len(rows)}, my face found in {sum(1 for z in rows if z['mine'] != '')}, averaging {a.averaging}")
    print(f"edge jitter raw {med('jitter_raw_px')} px, averaged {med('jitter_averaged_px')} px (720p, median), "
          f"lag {med('lag_px')} px")


if __name__ == "__main__":
    main()
