"""Mezcla: música re-editada al guion, voz por frases, efectos sincronizados. uso: audio.py <trabajo> <salida.wav>"""
import numpy as np, subprocess, sys
from scipy.signal import butter, sosfilt
W, OUT = sys.argv[1:3]; SR = 48000; N = 30 * SR
def load(n): return np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f'{W}/gen/{n}.mp3', '-ac', '2', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout, 'f4').reshape(-1, 2).astype('f8')
def filt(x, k, f): return sosfilt(butter(2, f, k, fs=SR, output='sos'), x, axis=0)
def fade(x, a=.005, b=.02):
    x = x.copy(); a, b = max(1, int(a * SR)), max(1, int(b * SR)); x[:a] *= np.linspace(0, 1, a)[:, None]; x[-b:] *= np.linspace(1, 0, b)[:, None]; return x
def put(b, x, t, g=1., pan=0):
    i = int(t * SR); s = max(0, -i); x = x[s:]; i = max(0, i); n = min(len(x), N - i)
    if n > 0: b[i:i+n] += x[:n] * g * np.array([1 - max(0, pan), 1 + min(0, pan)])
def norm(x): return x / np.abs(x).max()
def cut(x, a, b): return x[int(a * SR):int(b * SR)]
m = load('music'); mus = np.zeros((N, 2))
# el golpe de entrada (7.95 s) cae en 5.0 s; se repiten 2 compases para que el golpe final caiga en 27.0 s
A = fade(cut(m, 2.96, 17.95), .3, .012); B = fade(cut(m, 13.938, 30), .012, .3); put(mus, A, 0); put(mus, B, 17.95 - 2.96 - .012)
vo = load('vo'); v = np.zeros((N, 2))
for a, b, t in ((.0, 3.75, 1.15), (3.98, 8.95, 5.85), (9.1, 12.75, 11.95), (12.86, 16.35, 19.1), (16.52, 17.55, 26.93), (17.7, 20.0, 27.72)): put(v, fade(cut(vo, a, b), .01, .05), t)
v = filt(v, 'highpass', 70); v = v / np.abs(v).max(); v = np.tanh(v * 1.9) / np.tanh(1.9)
fx = np.zeros((N, 2)); siz, cr, wh, im = (norm(load(n)) for n in ('sizzle', 'crunch', 'whoosh', 'impact'))
s = fade(siz[:int(5.4 * SR)], .05, .5); put(fx, s, 0, .55); put(fx, fade(siz[:int(4 * SR)], .5, 1), 11.4, .12); put(fx, fade(siz[:int(4 * SR)], .5, 1), 15, .12)
e = np.sqrt(np.convolve(filt(cr, 'highpass', 800).mean(1) ** 2, np.ones(960) / 960, 'same')); on = [0]; k = 0; hits = []
while k < len(e):
    if e[k] > .16 * e.max(): hits.append(max(0, k / SR - .03)); k += int(.55 * SR)
    else: k += 240
print('crujidos', [round(h, 2) for h in hits])
C = [fade(cut(cr, h, h + .6), .002, .12) for h in hits] or [fade(cr[:SR], .002, .1)]
for i, (t, g) in enumerate(((5.0, .95), (5.95, .6), (7.02, .55), (9.5, 1.1), (18.05, .6), (20.02, .6), (20.62, .5), (21.62, .9), (26.0, 1.15), (26.33, .4))): put(fx, C[i % len(C)], t, g, (.25, -.25)[i % 2])
pk = np.argmax(np.abs(filt(wh, 'lowpass', 4000)).mean(1)) / SR; print('whoosh pico', pk)
for t, g in ((2, .45), (5, .5), (7, .5), (9, .5), (11, .6), (15, .75), (18, .7), (18.5, .4), (19, .45), (19.5, .4), (20, .45), (20.5, .4), (21, .5), (22.5, .7), (25, .6), (27, .6)): put(fx, wh, t - pk, g, .3 * (-1) ** int(t * 2))
ip = np.argmax(np.abs(im).mean(1) > .3) / SR; print('impacto', ip)
for t, g in ((2.35, .35), (5, .75), (11.25, .7), (15.05, .3), (21.62, .6), (22.55, .5), (26.0, .75), (27.0, 1.0)): put(fx, im, t - ip, g)
# tensión inicial: subgrave y subida
t = np.arange(5 * SR) / SR; sub = np.sin(2 * np.pi * (38 * t + 2.2 * t ** 2 / 5)) * (t / 5) ** 1.4 * .28 * (.7 + .3 * np.cos(2 * np.pi * 2 * t))
nz = np.random.default_rng(1).normal(size=(5 * SR, 2)); ris = np.zeros_like(nz)
for i in range(50):
    a = i * SR // 10; seg = filt(nz[max(0, a - 2000):a + SR // 10], 'bandpass', [200 + 60 * i, 600 + 130 * i])[-(SR // 10):]; ris[a:a + SR // 10] = seg * (i / 50) ** 2.5
put(fx, fade(sub[:, None] * np.ones(2) + ris * .10, .3, .01), 0)
env = np.sqrt(np.convolve(v.mean(1) ** 2, np.ones(4800) / 4800, 'same')); env = np.convolve(np.clip(env / .12, 0, 1), np.ones(9600) / 9600, 'same')[:, None]
mix = mus / np.abs(mus).max() * .78 * (1 - .58 * env) + fx * .62 * (1 - .40 * env) + v * .92
end = np.ones(N); q = int(.35 * SR); end[-q:] = np.linspace(1, 0, q); mix = np.tanh(mix * 1.05 * end[:, None])
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'f64le', '-ar', str(SR), '-ac', '2', '-i', '-', '-af', 'loudnorm=I=-14:TP=-1.2:LRA=11', '-ar', str(SR), '-c:a', 'pcm_s16le', OUT], input=mix.tobytes(), check=True)
