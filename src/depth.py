"""Imagen recortada -> mapa de alturas (Depth Anything v2, global + mosaico) y textura con bordes dilatados."""
import cv2, numpy as np, onnxruntime as ort, sys, os
W = sys.argv[1]
s = ort.InferenceSession(f'{W}/dl/da.onnx'); nm = s.get_inputs()[0].name
def run(rgb):
    h, w = rgb.shape[:2]
    x = (cv2.resize(rgb, (518, 518), interpolation=cv2.INTER_AREA) - [.485, .456, .406]) / [.229, .224, .225]
    d = np.squeeze(s.run(None, {nm: x.transpose(2, 0, 1)[None].astype('f4')})[0])
    return cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
out = []
for n in ['drum', 'thigh', 'tender']:
    i = cv2.imread(f'{W}/gen/{n}.png', -1).astype('f4') / 255
    a = i[..., 3:]; rgb = (i[..., :3] * a + (1 - a) * .45)[..., ::-1]; m = a[..., 0] > .5
    g = run(rgb); acc = np.zeros_like(g); ww = np.zeros_like(g) + 1e-6
    T = 900; win = np.outer(np.hanning(T), np.hanning(T)).astype('f4') + 1e-4
    for y in (0, 574, 1148):
        for x in (0, 574, 1148):
            mt = m[y:y+T, x:x+T]
            if mt.mean() < .05: continue
            t = run(rgb[y:y+T, x:x+T]); gt = g[y:y+T, x:x+T]
            k, b = np.polyfit(t[mt], gt[mt], 1)
            acc[y:y+T, x:x+T] += (max(k, 0) * t + b) * win; ww[y:y+T, x:x+T] += win
    t = np.where(ww > 1e-3, acc / ww, g)
    f = lambda z: cv2.GaussianBlur(z * m, (0, 0), 60) / (cv2.GaussianBlur(m.astype('f4'), (0, 0), 60) + 1e-4)
    d = f(g) + (t - f(t)) * 1.3
    lo, hi = np.percentile(d[m], [1, 99.8]); d = np.clip((d - lo) / (hi - lo), 0, 1.1) * m
    np.save(f'{W}/gen/{n}_d.npy', d.astype('f4')); out.append(cv2.resize(np.clip(d * 255, 0, 255).astype('uint8'), (600, 600)))
    # dilatar color fuera de la silueta
    core = cv2.erode((a[..., 0] > .97).astype('uint8'), np.ones((5, 5)))
    _, lab = cv2.distanceTransformWithLabels(1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(core); lut = np.zeros((lab.max() + 1, 2), int); lut[lab[ys, xs]] = np.c_[ys, xs]
    p = lut[lab]; col = i[..., :3][p[..., 0], p[..., 1]]
    cv2.imwrite(f'{W}/gen/{n}_col.png', (col * 255).astype('uint8'))
cv2.imwrite(f'{W}/gen/depth.jpg', np.hstack(out))
