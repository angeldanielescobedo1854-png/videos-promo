"""Composición 4K: fondo, humo, texto, producto, vapor, chispas, destellos, transiciones, grano.
uso: comp.py <trabajo> <ini> <fin> <salida.mp4>   (o PV=dir para guardar JPG)"""
import cv2, numpy as np, sys, os, math, subprocess
from PIL import Image, ImageDraw, ImageFont
cv2.setNumThreads(1)
W, F0, F1, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
X, Y, FPS = 3840, 2160, 24
SH = dict(s1a=(0, 2), s1b=(2, 5), s2a=(5, 7), s2b=(7, 9), s2c=(9, 11), s3a=(11, 15), s3b=(15, 18), s4a=(18, 18.5), s4b=(18.5, 19), s4c=(19, 19.5), s4d=(19.5, 20), s4e=(20, 20.5), s4f=(20.5, 21), s4g=(21, 22.5), s4h=(22.5, 25), s5a=(25, 27), s5b=(27, 30))
CUTS = [a for a, _ in SH.values()][1:]
def cl(x, a=0., b=1.): return min(b, max(a, x))
def sm(t): t = cl(t); return t * t * (3 - 2 * t)
def out(t, p=4): return 1 - (1 - cl(t)) ** p
yy, xx = np.mgrid[0:Y//8, 0:X//8].astype('f4'); U = (xx + .5) / (X/8); V = (yy + .5) / (Y/8)
up = lambda a: cv2.resize(a, (X, Y), interpolation=cv2.INTER_LINEAR)
VIG = up(1 - .42 * np.clip(((U - .5) * 1.25) ** 2 + ((V - .5) * 1.15) ** 2, 0, .8) / .5)[..., None].astype('f4')
def tile(seed, n=1024, p=1.75, lo=2):
    r = np.random.default_rng(seed); f = np.hypot(np.fft.fftfreq(n)[:, None] * n, np.fft.rfftfreq(n)[None] * n); f[0, 0] = 1
    a = np.fft.irfft2(np.fft.rfft2(r.normal(size=(n, n))) * np.where(f >= lo, f ** -p, 0)); a = (a - a.min()) / (a.max() - a.min()); return a.astype('f4')
T1, T2 = tile(1), tile(2)
def fog(t, sx, sy, sc, a=T1, b=T2):
    u = (U * 1.78 * sc * 512); v = V * sc * 512
    q = cv2.remap(b, (u * .7 + t * sx * 300) % 1023, (v * .7 - t * sy * 420) % 1023, 1) - .5
    return cv2.remap(a, (u + t * sx * 512 + q * 170) % 1023, (v - t * sy * 512 + q * 170) % 1023, 1)
GR = [np.random.default_rng(i).normal(0, 1, (Y // 2 + 64, X // 2 + 64)).astype('f4') for i in range(3)]

def font(s): return ImageFont.truetype(f'{W}/dl/Anton.ttf', s)
_c = {}
def glyphs(txt, size, track=0):
    """Texto como máscara (recorte ajustado)."""
    k = (txt, size, track)
    if k not in _c:
        f = font(size); w = sum(f.getlength(c) + track for c in txt); im = Image.new('L', (int(w) + 80, int(size * 1.5)), 0); d = ImageDraw.Draw(im); x = 40
        for c in txt: d.text((x, 0), c, 255, font=f); x += f.getlength(c) + track
        a = np.array(im); ys, xs = np.nonzero(a); _c[k] = a[ys.min():ys.max()+1, xs.min():xs.max()+1].astype('f4') / 255
    return _c[k]
def word(M, txt, size, cx, cy, t, t0, t1, drift=.02, track=0, frm=1.9, anchor='c'):
    """Entrada de golpe: escala con desenfoque y luego deriva lenta."""
    if t < t0 or t > t1: return
    g = glyphs(txt, size, track); e = out((t - t0) / .28, 4); o = sm((t1 - t) / .12); s = (1 + (frm - 1) * (1 - e)) * (1 + drift * (t - t0)) * (1 + .12 * (1 - o)); a = cl((t - t0) / .08) * o
    h, w = g.shape; ax = {'c': .5, 'l': 0., 'r': 1.}[anchor]
    A = np.array([[s, 0, cx - ax * w * s], [0, s, cy - h * s / 2]], 'f4'); L = cv2.warpAffine(g, A, (X, Y), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    b = int((1 - e) * 90) + int((1 - o) * 60)
    if b > 2: L = cv2.blur(cv2.blur(L, (b, max(1, b // 3))), (b, max(1, b // 3)))
    np.maximum(M, L * a, out=M)

def text(t, name):
    """(máscara, detrás_del_producto)"""
    M = np.zeros((Y, X), 'f4'); beh = True
    if name == 's1b':
        for i, (w, s, tt) in enumerate((('NOTHING', 410, 2.35), ('HITS', 410, 2.6), ('LIKE', 410, 2.85), ('THIS.', 410, 3.1))): word(M, w, s, 170, 480 + i * 405, t, tt, 4.93, anchor='l', drift=.008)
    elif name in ('s2b', 's2c') and t > 7.45: word(M, '100% CRUNCH.', 560, X / 2, 1690, t, 7.5, 10.93, drift=.012, frm=2.2); beh = False
    elif name == 's3a':
        for w, x, y, tt, an in (('THE', 150, 640, 12.0, 'l'), ('TASTE', 150, 1090, 12.25, 'l'), ('YOU', X - 150, 640, 12.5, 'r'), ('KNOW.', X - 150, 1090, 12.75, 'r')): word(M, w, 465, x, y, t, tt, 14.93, anchor=an, drift=.008)
    elif name == 's4h':
        ws = (('MAKE IT', 22.62), ('A KFC', 22.95), ('MOMENT.', 23.28)); sz = 410; gap = 85; wd = [glyphs(w, sz).shape[1] for w, _ in ws]; x = (X - sum(wd) - 2 * gap) / 2
        for (w, tt), q in zip(ws, wd): word(M, w, sz, x + q / 2, 420, t, tt, 24.95, drift=.004); x += q + gap
    elif name == 's5b':
        word(M, "IT'S FINGER", 540, X / 2, 820, t, 27.05, 99, drift=.010); word(M, "LICKIN' GOOD.", 540, X / 2 - 40, 1360, t, 27.45, 99, drift=.010); beh = None
    return M, beh

def blast(t, t0, k): return math.exp(-(t - t0) * k) if t >= t0 else 0
HITS = ((5, .9), (9.5, .7), (11.25, .6), (21.62, .6), (26.0, .8), (27.0, 1.))
rng = np.random.default_rng(12); EM = rng.random((130, 7))
def embers(t, amt, hot):
    L = np.zeros((Y // 2, X // 2, 3), 'f4')
    for i, (a, b, c, d, e, f, g) in enumerate(EM[:int(130 * amt)]):
        sp = .05 + .16 * c; ph = (b - t * sp) % 1.15; x = (a + .035 * math.sin(t * (1 + d * 2) + e * 6) + t * .012 * (f - .3)) % 1; r = 1.2 + 5 * g ** 5 * 3; fl = .55 + .45 * math.sin(t * (6 + 9 * d) + 6 * e)
        cx, cy = x * X / 2, (ph - .07) * Y / 2; col = np.array([.10, .42, 1.]) * (.5 + .9 * fl) * hot * (1 if r < 5 else .22)
        cv2.circle(L, (int(cx * 16), int(cy * 16)), int(r * 16), tuple(float(q) for q in col), -1, cv2.LINE_AA, 4)
    L = cv2.GaussianBlur(L, (0, 0), 1.6) + cv2.GaussianBlur(L, (0, 0), 9) * 1.6
    return cv2.resize(L, (X, Y), interpolation=cv2.INTER_LINEAR)

GLOW = dict(s1a=.10, s1b=.55, s2a=.5, s2b=.5, s2c=.75, s3a=.75, s3b=.7, s4h=.9, s5a=.6)
STEAM = dict(s1a=.10, s1b=.20, s2a=.20, s2b=.20, s2c=.06, s3a=.24, s3b=.16, s4d=.25, s4g=.14, s4h=.18, s5a=.20)
def frame(f):
    t = f / FPS; name = next(n for n, (a, b) in SH.items() if a <= t + 1e-6 < b); a0, b0 = SH[name]; k = f - round(a0 * FPS)
    im = cv2.imread(f'{W}/fr/{name}_{k:03d}.png', -1).astype('f4') / 255; al = im[..., 3:]; fg = np.dstack([im[..., :3] * al, al])
    # el alfa sale sin limpiar del render: se suaviza sólo en bordes desenfocados o movidos
    A = al[..., 0]; w = cv2.blur(((A > .03) & (A < .97)).astype('f4'), (7, 7)); w = np.clip(cv2.GaussianBlur(w, (0, 0), 2) * 3 - .75, 0, 1)[..., None]
    if w.max() > 0: fg = fg * (1 - w) + cv2.GaussianBlur(fg, (0, 0), 2.6) * w
    if name == 's1b': fg = cv2.warpAffine(fg, np.float32([[1, 0, fg.shape[1] * .185], [0, 1, 0]]), (fg.shape[1], fg.shape[0]))
    fg = cv2.resize(fg, (X, Y), interpolation=cv2.INTER_CUBIC); fg += (fg - cv2.GaussianBlur(fg, (0, 0), 2.6)) * .75; np.clip(fg, 0, 1, out=fg)
    al = fg[..., 3:]; fg = fg[..., :3]
    # fondo
    if name == 's5b':
        d = np.hypot((U - .5) * 1.5, V - .5); n = fog(t, .02, .03, .8); q = np.clip(1.12 - d * 1.05, 0, 1) * (.86 + .28 * n)
        bg = up(np.dstack([.030 * q, .018 * q, .80 * q]).astype('f4'))
    else:
        g = GLOW.get(name, .8) * (.9 + .1 * math.sin(t * 2)); d = np.exp(-(((U - .52) / .40) ** 2 + ((V - .46) / .44) ** 2)); n = fog(t, .03, .05, .9)
        q = g * d * (.30 + .9 * n); bg = up(np.dstack([.035 * q, .022 * q, .50 * q]).astype('f4'))
    M, beh = text(t, name); has = M.max() > 0
    if has:
        m = M[..., None]; sh = cv2.resize(cv2.GaussianBlur(cv2.resize(M, (X // 8, Y // 8), interpolation=cv2.INTER_AREA), (0, 0), 7), (X, Y))[..., None]
        gr = np.linspace(1.12, .98, Y, dtype='f4')[:, None, None]; col = np.array([.93, .97, 1.], 'f4') * gr
        sw = up(np.exp(-(((U - .25 * V - ((t * .45) % 1.6 - .3)) / .05) ** 2)).astype('f4'))[..., None]; col = col * (.93 + .25 * sw)
    if beh is not False and has:
        if name != 's5b': bg = bg + sh * np.array([.02, .03, .30], 'f4') * .5
        else: bg = bg * (1 - .45 * sh)
        bg = bg * (1 - m) + col * m
        if name != 's5b': bg *= (1 - .0)
    if name == 's5b': fg = fg * .97
    if beh is not False and has and name == 's5b': pass
    sd = cv2.resize(cv2.GaussianBlur(cv2.resize(al[..., 0], (X // 8, Y // 8), interpolation=cv2.INTER_AREA), (0, 0), 9), (X, Y))[..., None] if has and beh is not False else 0
    im = fg + bg * (1 - al) * (1 - .55 * sd)
    # vapor
    s = STEAM.get(name, 0)
    if s:
        n = fog(t, .015, .17, 1.15); n = np.clip((n - .47) * 3.6, 0, 1) * np.exp(-(((U - (.68 if name == 's1b' else .5)) / .30) ** 2)) * np.clip(1.15 - V, 0, 1) * np.clip(V * 3, 0, 1); n = cv2.GaussianBlur(n, (0, 0), 3)
        im += up((n * s).astype('f4'))[..., None] * np.array([.62, .80, 1.], 'f4') * (1 - im) * (1 - (.5 * m if has and beh is not False else 0))
    im += embers(t, .45 if name != 's5b' else .3, .8 if name != 's1a' else .5) * (1 - np.clip(im, 0, 1) * .6)
    if beh is False and has:
        im *= 1 - .55 * sh; im = im * (1 - m) + col * m
    # resplandor
    sml = cv2.resize(im, (X // 8, Y // 8), interpolation=cv2.INTER_AREA); hi = np.clip(sml - .62, 0, 1); im += up(cv2.GaussianBlur(hi, (0, 0), 6) * .35 + cv2.GaussianBlur(hi, (0, 0), 30) * .45)
    # golpes: destello + sacudida
    dx = dy = 0; z = 1
    for t0, g in HITS:
        q = blast(t, t0, 9) * g
        if q > .01: dx += 34 * q * math.sin(f * 7.1); dy += 40 * q * math.cos(f * 5.3); z += .035 * q; w = blast(t, t0, 22) * g; im = im + w * np.array([.32, .58, .95], 'f4') * .75
    if abs(dx) + abs(dy) > .5: im = cv2.warpAffine(im, np.float32([[z, 0, X/2 * (1 - z) + dx], [0, z, Y/2 * (1 - z) + dy]]), (X, Y), flags=1, borderMode=cv2.BORDER_REFLECT)
    # transición tipo barrido sincronizada con cada corte
    for i, c in enumerate(CUTS):
        if c in (5, 27): continue
        d = f - round(c * FPS); e = {-2: .35, -1: 1., 0: 1., 1: .45, 2: .15}.get(d, 0)
        if c == 2: e *= .5
        if e:
            L = int(520 * e) | 1; ax = i % 3 != 1; h = cv2.resize(im, (X // 2, Y // 2), interpolation=cv2.INTER_AREA); ks = (L // 2 | 1, 1) if ax else (1, L // 3 | 1)
            h = cv2.blur(cv2.blur(h, ks), ks); sh_ = (1 if d >= 0 else -1) * e * 260 * (1 if d < 0 else 1); h = cv2.warpAffine(h, np.float32([[1, 0, sh_ if ax else 0], [0, 1, 0 if ax else sh_]]), (X // 2, Y // 2), borderMode=cv2.BORDER_REFLECT)
            im = cv2.resize(h, (X, Y)) * (1 + .25 * e)
    im *= VIG if name != 's5b' else (.35 + .65 * VIG)
    if name == 's5b':   # cierre: título y aviso
        L = np.zeros((Y, X), 'f4'); word(L, 'THE ORIGINAL CRUNCH', 118, X / 2, 350, t, 27.9, 99, drift=0, track=26, frm=1.15)
        q = sm((t - 28.0) / .4); w = glyphs('CONCEPTO INDEPENDIENTE. NO ES UNA CAMPAÑA OFICIAL NI ESTÁ AFILIADO A KFC.', 52, 5); h, ww = w.shape; L[1985:1985+h, (X-ww)//2:(X-ww)//2+ww] = np.maximum(L[1985:1985+h, (X-ww)//2:(X-ww)//2+ww], w * q * .85)
        im = im * (1 - L[..., None]) + np.array([.80, .93, 1.], 'f4') * L[..., None]
    if t < .5: im *= sm(t / .5)
    if t > 29.7: im *= sm((30 - t) / .3)
    r = np.random.default_rng(f); g = GR[f % 3]; oy, ox = r.integers(0, 64, 2); g = cv2.resize(g[oy:oy+Y//2, ox:ox+X//2], (X, Y), interpolation=1)[..., None]
    im = np.clip(im, 0, 1); im = im + (im * im * (3 - 2 * im) - im) * .22; im += g * .013 * (.35 + im * (1 - im) * 2.6)
    return (np.clip(im, 0, 1) * 255 + .5).astype('uint8')

if os.environ.get('PV'):
    for f in map(int, os.environ['FRAMES'].split(',')): cv2.imwrite(f"{os.environ['PV']}/c_{f:03d}.jpg", cv2.resize(frame(f), (960, 540), interpolation=cv2.INTER_AREA))
else:
    p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{X}x{Y}', '-r', '24', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '12', '-pix_fmt', 'yuv420p', '-threads', '1', OUT], stdin=subprocess.PIPE)
    for f in range(F0, F1): p.stdin.write(frame(f).tobytes()); print(f, flush=True)
    p.stdin.close(); sys.exit(p.wait())
