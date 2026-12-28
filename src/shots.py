"""Tomas del comercial en Cycles.  uso: KW=<trabajo> python3 shots.py <toma> [fotograma|inicio:fin] [salida]"""
import sys, os, time, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy; bpy.ops.wm.read_factory_settings(use_empty=True)
from assets import *
import assets
FPS = 24
SHOTS = dict(s1a=(0, 2), s1b=(2, 5), s2a=(5, 7), s2b=(7, 9), s2c=(9, 11), s3a=(11, 15), s3b=(15, 18), s4a=(18, 18.5), s4b=(18.5, 19), s4c=(19, 19.5),
             s4d=(19.5, 20), s4e=(20, 20.5), s4f=(20.5, 21), s4g=(21, 22.5), s4h=(22.5, 25), s5a=(25, 27), s5b=(27, 30))
sc = bpy.context.scene
def lerp(a, b, t): return a + (b - a) * t
def sm(t): t = min(1, max(0, t)); return t * t * (3 - 2 * t)
def out(t, p=3): t = min(1, max(0, t)); return 1 - (1 - t) ** p
def V(*a): return Vector(a)

def setup(name):
    a, b = SHOTS[name]; n = round((b - a) * FPS)
    sc.render.engine = 'CYCLES'; c = sc.cycles; c.samples = int(os.environ.get('SPP', 14)); c.use_adaptive_sampling = True; c.adaptive_threshold = float(os.environ.get('AT', .1)); c.adaptive_min_samples = 4
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_quality = 'FAST'; c.denoising_prefilter = 'FAST'; c.max_bounces = 1; c.diffuse_bounces = 1; c.glossy_bounces = 1; c.use_light_tree = False; c.light_sampling_threshold = .04; c.transmission_bounces = 1
    c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 3; c.debug_use_spatial_splits = False; c.debug_use_compact_bvh = False
    sc.render.resolution_x, sc.render.resolution_y = map(int, os.environ.get('RES', '1920x1080').split('x')); sc.render.fps = FPS; sc.frame_start = 0; sc.frame_end = n - 1
    sc.render.film_transparent = True; sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = .5; sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'; sc.render.image_settings.compression = 20
    sc.view_settings.view_transform = 'Khronos PBR Neutral'
    w = bpy.data.worlds.new('w'); sc.world = w; nt = w.node_tree
    if nt is None or not nt.nodes: w.use_nodes = True; nt = w.node_tree
    bg = nt.nodes['Background']; e = nt.nodes.new('ShaderNodeTexEnvironment'); e.image = bpy.data.images.load(f'{W}/ph/studio.hdr'); nt.links.new(e.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = .07
    return n

def key(o, f, loc=None, rot=None, s=None):
    if loc is not None: o.location = loc; o.keyframe_insert('location', frame=f)
    if rot is not None: o.rotation_euler = rot; o.keyframe_insert('rotation_euler', frame=f)
    if s is not None: o.scale = (s,) * 3; o.keyframe_insert('scale', frame=f)

def area(loc, tgt, e, col, size=2, vis=False):
    l = bpy.data.lights.new('a', 'AREA'); l.energy = e; l.color = col; l.size = size
    o = link(bpy.data.objects.new('a', l)); o.location = loc; o.rotation_euler = (V(*tgt) - V(*loc)).to_track_quat('-Z', 'Y').to_euler(); o.visible_camera = False; return o

GOLD, RED, WARM = (1, .74, .42), (1, .03, .015), (1, .88, .72)
def rig(tgt=(0, 0, 0), k=1, g=1, r=1, sc_=1):
    t = V(*tgt); f = lambda x, y, z: tuple(t + V(x, y, z) * sc_); q = sc_ ** 2
    return (area(f(-3.2, -3.4, 4.2), tgt, 420 * k * q, WARM, 1.6 * sc_), area(f(3.6, 2.6, 2.2), tgt, 620 * r * q, RED, 1.6 * sc_), area(f(-3.4, 3.4, 1.4), tgt, 380 * g * q, GOLD, 1.4 * sc_))

class Cam:
    def __init__(s, lens=60, fstop=2.8, unit=1.0):
        s.c = bpy.data.cameras.new('c'); s.o = link(bpy.data.objects.new('c', s.c)); s.c.lens = lens; s.c.dof.use_dof = True; s.c.dof.aperture_fstop = fstop * .1; sc.camera = s.o; s.c.clip_start = .01
    def __call__(s, f, pos, tgt, focus=None, roll=0, shake=.003, lens=None):
        pos, tgt = V(*pos), V(*tgt); t = f / FPS
        h = V(noise.noise(V(t * 1.7, 1, 0)), noise.noise(V(t * 1.7, 9, 0)), noise.noise(V(t * 1.7, 17, 0))) * shake * (pos - tgt).length * 2
        q = (tgt + h - pos).to_track_quat('-Z', 'Y'); from mathutils import Quaternion
        q = q @ Quaternion((0, 0, 1), roll); e = q.to_euler('XYZ', s.o.rotation_euler) if f else q.to_euler(); key(s.o, f, pos, e)
        s.c.dof.focus_distance = (pos - (V(*focus) if focus else tgt)).length; s.c.dof.keyframe_insert('focus_distance', frame=f)
        if lens: s.c.lens = lens; s.c.keyframe_insert('lens', frame=f)

def table(z=0, rough=.16):
    me = bpy.data.meshes.new('table'); me.from_pydata([(-40, -30, z), (40, -30, z), (40, 14, z), (-40, 14, z)], [], [(0, 1, 2, 3)])
    m, nt, b = mat('table', (.004, .0035, .0035), rough, .5); bp, n = bump(nt, b, 1.6, .02, .01, 10); N, L = nt.nodes, nt.links
    r = N.new('ShaderNodeMapRange'); r.inputs[1].default_value = .35; r.inputs[2].default_value = .7; r.inputs[3].default_value = rough * .7; r.inputs[4].default_value = rough * 1.9; L.new(n.outputs[0], r.inputs[0]); L.new(r.outputs[0], b.inputs['Roughness'])
    me.materials.append(m); return inst(me)

def burst(C, n, t0, org, dirf, speed, size, g=-1.2, seed=0, N=48, drag=.9, floor=None, pre=False):
    """Migas balísticas en cámara lenta; org=vec o f(rng), dirf(rng)->vec."""
    rng = random.Random(seed)
    for i in range(n):
        o = inst(rng.choice(C)); p0 = V(*(org(rng) if callable(org) else org)); v = V(*dirf(rng)) * speed * rng.uniform(.35, 1.25); sz = size * min(1.9, rng.lognormvariate(-.5, .6))
        r0 = rot_rand(rng); w = [rng.uniform(-5, 5) for _ in range(3)]; life = rng.uniform(.8, 1.1); rest = None
        for f in range(-1, N + 1):
            t = f / FPS - t0
            if t < 0 and not pre: key(o, f, p0, r0, .0001 if t < -1 / FPS else sz * .3); continue
            k = (1 - math.exp(-drag * t)) / drag; p = p0 + v * k + V(0, 0, .5 * g * t * t); rr = tuple(a + b * t for a, b in zip(r0, w))
            if floor is not None and p.z < floor + sz * .3:
                if rest is None: rest = (p.copy(), rr, t)
                q, rr, tt = rest; d = t - tt; p = V(q.x + v.x * .25 * (1 - math.exp(-3 * d)), q.y + v.y * .25 * (1 - math.exp(-3 * d)), floor + sz * .3 + abs(math.sin(d * 5)) * .16 * math.exp(-3.5 * d))
                rr = tuple(a + b * .3 * (1 - math.exp(-4 * d)) for a, b in zip(rr, w))
            key(o, f, p, rr, sz * min(1, .3 + t * 12 if not pre else 1))

def sph(rng):
    while 1:
        v = V(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
        if .1 < v.length < 1: return v.normalized()

def build(name):
    N = setup(name); T = N / FPS; U = lambda f: f / (N - 1); R = range(-1, N + 1)
    P = lambda *n: {k: piece(k, 4 if name in ('s1a', 's2a', 's2b') else 6) for k in n}
    if name == 's1a':
        p = P('drum'); o = inst(p['drum']); cam = Cam(85, 2.0); r = area((3, .6, 1.5), (0, 0, 0), 0, RED, .8); g = area((-3, -.8, 2.2), (0, 0, 0), 0, GOLD, .7); k = area((-2, -3, 2.5), (-.2, 0, .2), 0, WARM, 1.2)
        for G in assets.GLOW: G.default_value = 0
        for f in R:
            u = U(f); key(o, f, (0, 0, 0), (0, 0, lerp(-.35, .1, u)))
            for l, e in ((r, 420 * sm(u * 2.2)), (g, 330 * sm((u - .3) * 2)), (k, 60 * sm((u - .5) * 2))): l.data.energy = e; l.data.keyframe_insert('energy', frame=f)
            r.location = (lerp(3.4, 2.2, u), lerp(1.6, -.6, u), 1.4); r.rotation_euler = (-r.location).to_track_quat('-Z', 'Y').to_euler(); key(r, f, r.location, r.rotation_euler)
            cam(f, (lerp(.9, -.5, u), -3.7, lerp(-.55, .45, u)), (lerp(.55, -.38, u), 0, lerp(-.45, .35, u)), (lerp(.55, -.38, u), -.42, lerp(-.45, .35, u)))
    elif name == 's1b':
        p = P('drum'); o = inst(p['drum']); C = crumbs('drum'); cam = Cam(70, 4); rig(k=1, r=1.3)
        for f in R:
            u = U(f); key(o, f, (0, 0, .02 * math.sin(u * 3)), (.05 * math.sin(u * 4), lerp(-.12, .1, u), lerp(-.62, .42, sm(u) * .5 + u * .5)))
            cam(f, (lerp(.5, -.3, u), lerp(-6.2, -5.0, out(u, 2)), lerp(.35, .05, u)), (0, 0, 0), (0, -.4, 0))
        burst(C, 46, -1.2, lambda r: (r.uniform(-3, 3), r.uniform(-1.8, 1.5), r.uniform(-1.2, 2.2)), lambda r: (r.uniform(-.2, .2), 0, r.uniform(-.3, .1)), .5, .035, -.12, 3, N, pre=True)
    elif name in ('s2a', 's2b'):
        n = 'thigh' if name == 's2a' else 'drum'; p = P(n); o = inst(p[n]); C = crumbs(n); cam = Cam(75, 8); rig(k=.8, g=.9, r=.8); sg = 1 if name == 's2a' else -1
        for f in R:
            u = U(f); a = sg * lerp(-.62, .5, u * .6 + sm(u) * .4); d = lerp(4.3, 3.3, out(u, 2)); c0 = V(-.1, 0, .05) if n == 'thigh' else V(-.3, 0, .32)
            key(o, f, (0, 0, 0), (.1 * math.sin(u * 2), sg * lerp(-.05, .12, u), 0))
            cam(f, c0 + V(math.sin(a) * d, -math.cos(a) * d, lerp(.75, -.15, u) * sg), c0, c0 + V(math.sin(a), -math.cos(a), 0) * .5, roll=sg * lerp(.14, -.05, u))
        for k, (t0, m) in enumerate(((.0, 70), (.95, 40))):
            burst(C, m, t0, lambda r: tuple(V(r.uniform(-.75, .75), -.42, r.uniform(-.5, .6))), lambda r: tuple((sph(r) + V(0, -.75, .35))), 1.9, .042, -1.3, 5 + k, N, 1.5)
    elif name == 's2c':
        p = P('tender', 'thigh'); a = inst(p['tender']); b = inst(p['tender']); C = crumbs('tender'); cam = Cam(60, 3.2); rig(k=1.1, g=1.4, r=1.1); hit = .5
        for f in R:
            t = f / FPS; s = t - hit
            x = .62 + (-s * 5.2 if s < 0 else .34 * out(s * 1.3)); z = .18 * out(max(0, s)) - .10 * max(0, s) ** 2
            key(a, f, (-x, 0, z), (0, .5 + (.0 if s < 0 else -.45 * out(s)), .3 + .35 * t), .82); key(b, f, (x, .15, -z * .4), (0, 3.6 + (0 if s < 0 else .5 * out(s)), -.3 - .3 * t), .82)
            sh = .06 * math.exp(-max(0, s) * 7) * (s >= 0); u = U(f); cam(f, (lerp(-.7, .5, u) + sh * math.sin(f * 9), lerp(-5.4, -4.5, u), .5 + sh * math.cos(f * 7)), (0, 0, .05), (0, -.35, 0), roll=lerp(-.06, .05, u))
        burst(C, 150, hit, lambda r: (r.uniform(-.12, .12), r.uniform(-.35, .3), r.uniform(-.45, .45)), lambda r: tuple(sph(r) * 1.0 + V(0, -.35, .25)), 3.0, .05, -1.5, 9, N, 1.7)
    elif name == 's3a':
        p = P('drum', 'thigh', 'tender'); b = bucket(p); table(); cam = Cam(50, 5); rig((0, 0, 1.6), 1.05, 1.1, 1.3, 1.5); C = crumbs(); rng = random.Random(4); ring = []
        for i in range(7): ring.append((inst(p[('drum', 'thigh', 'tender')[i % 3]]), i / 7 * 6.283, rng.uniform(1.0, 2.6), rng.uniform(.42, .56), rot_face(rng), rng.uniform(.5, 1)))
        for f in R:
            t = f / FPS; u = U(f); h = max(0, .25 - t) ** 1 * 9; key(b, f, (0, 0, h + (.05 * abs(math.sin((t - .25) * 14)) * math.exp(-(t - .25) * 9) if t > .25 else 0)), (0, 0, lerp(-.25, .35, u)))
            for o, a0, z, s, r0, w in ring:
                a = a0 - t * .62; e = out((t - .1) * .9); rr = lerp(.6, 2.55, e); key(o, f, (rr * math.cos(a), rr * math.sin(a), lerp(2.6, z, e) + .12 * math.sin(t * 1.3 + a0) + .5 * math.sin(math.pi * min(1, e))), (r0[0] + .15 * math.sin(t + a0), r0[1] + w * t * .9, r0[2] + .3 * math.sin(t * .8 + a0)), s * max(.001, min(1, (t - .1) * 6)))
            sh = .05 * math.exp(-max(0, t - .25) * 7) * (t >= .25)
            cam(f, (lerp(-1.6, 1.2, u), lerp(-12.9, -11.0, out(u, 2)), lerp(.75, 1.35, u) + sh * math.cos(f * 8)), (0, 0, 1.9), (0, -1.1, 1.8), roll=lerp(-.03, .02, u))
        burst(C, 60, .25, lambda r: (r.uniform(-1.2, 1.2), r.uniform(-1.2, .8), .05), lambda r: (r.uniform(-1, 1), r.uniform(-1, .3), r.uniform(.3, 1.2)), 2.2, .05, -2.0, 2, N, 1.2, floor=0)
    elif name == 's3b':
        p = P('drum', 'thigh', 'tender'); bg = burger(p); bg.location = (-1.15, -.2, 0); fr = fries(); fr.location = (1.35, .35, 0); fr.rotation_euler = (0, 0, -.12); fr.scale = (.96,) * 3; table(); cam = Cam(55, 4.5); rig((0, 0, 1), 1.0, 1.2, 1.2, 1.25); C = crumbs()
        for f in R:
            u = U(f); t = f / FPS; e = out(t * 2.2, 4); key(bg, f, bg.location, (0, 0, lerp(-.2, .35, u)))
            cam(f, (lerp(-6.5, lerp(-1.7, .9, u), e), lerp(-5.2, lerp(-10.2, -8.9, u), e), lerp(1.8, 1.2, u)), (lerp(-3.5, .1, e), 0, 1.55), (-.6, -1.1, 1.1), roll=lerp(.12, 0, e))
        burst(C, 40, -.6, lambda r: (r.uniform(-3, 3), r.uniform(-2, 1), r.uniform(1, 4)), lambda r: (r.uniform(-.3, .3), 0, -.3), .6, .035, -.5, 3, N, floor=0, pre=True)
    elif name in ('s4a', 's4e'):
        n = 'drum' if name == 's4a' else 'thigh'; p = P(n); o = inst(p[n]); C = crumbs(n); cam = Cam(45, 3.5); rig(k=1.15, r=1.2); sg = 1 if n == 'drum' else -1
        for f in R:
            u = U(f); key(o, f, (sg * lerp(-.5, .1, out(u)), lerp(2.6, -1.4, out(u, 2)), lerp(.5, -.02, u)), (lerp(.5, 0, u), sg * lerp(-1.3, .1, out(u, 2)), sg * lerp(-.7, .15, u)))
            cam(f, (0, -5, 0), (0, 0, 0), (0, lerp(2.2, -1.8, out(u, 2)), 0), roll=sg * lerp(.1, -.03, u))
        burst(C, 60, -.1, lambda r: (r.uniform(-1, 1), 0, r.uniform(-1, 1)), lambda r: tuple(sph(r) + V(0, -1, 0)), 3.5, .05, -.5, 4, N, .8)
    elif name == 's4b':
        p = P('drum', 'thigh', 'tender'); b = burger(p); table(); cam = Cam(60, 7); rig((0, 0, 1), 1.05, 1.1, 1.0, 1.1)
        for f in R: u = U(f); key(b, f, (0, 0, 0), (0, 0, lerp(-.5, .25, u))); cam(f, (lerp(1.2, -.4, u), lerp(-6.2, -4.6, out(u)), 1.35), (0, 0, 1.05), (0, -1.1, 1.1), roll=lerp(.1, -.03, u))
    elif name == 's4c':
        b = fries(); table(); cam = Cam(55, 3); rig((0, 0, 1.2), 1.05, 1.2, .9, 1.1)
        for f in R: u = U(f); key(b, f, (0, 0, 0), (0, 0, lerp(.5, -.2, u))); cam(f, (lerp(-1.4, .5, u), lerp(-6.0, -4.9, out(u)), lerp(3.1, 2.1, u)), (0, 0, 1.75), (0, -.3, 1.9), roll=lerp(-.12, .04, u))
    elif name == 's4d':
        p = P('drum', 'thigh', 'tender'); b = bucket(p); table(); cam = Cam(50, 4); rig((0, 0, 2.6), 1.0, 1.1, 1.2, 1.2)
        for f in R: u = U(f); key(b, f, (0, 0, 0), (0, 0, lerp(-.5, .2, u))); cam(f, (lerp(1.6, .2, u), lerp(-5.4, -4.4, out(u)), lerp(5.6, 3.9, u)), (0, 0, 2.45), (0, -.6, 2.7), roll=lerp(.12, -.02, u))
    elif name == 's4f':
        p = P('tender'); C = crumbs('tender'); cam = Cam(50, 4); rig(k=1.1, r=1.2); os_ = [(inst(p['tender']), x, r) for x, r in ((-1.15, -.45), (0, -.62), (1.15, -.8))]
        for f in R:
            u = U(f)
            for i, (o, x, r) in enumerate(os_): key(o, f, (x, 0, lerp(-3.4 if i % 2 else 3.4, 0, out(u * 1.5 - i * .08, 4))), (0, r - .2 + lerp(1.2, 0, out(u * 1.3)), lerp(-.4, .3, u)), .95)
            cam(f, (0, lerp(-6.2, -5.2, u), 0), (0, 0, 0), (0, -.35, 0), roll=lerp(-.08, .05, u))
        burst(C, 50, .12, lambda r: (r.uniform(-1.6, 1.6), -.2, r.uniform(-.6, .6)), lambda r: tuple(sph(r) + V(0, -.5, .2)), 2.4, .045, -1, 4, N, 1)
    elif name == 's4g':
        p = P('drum', 'thigh', 'tender'); b = burger(p, True); table(); cam = Cam(55, 4.5); rig((0, 0, 1.3), 1.0, 1.1, 1.1, 1.25); C = crumbs(); ch = list(b.children); zs = [c.get('h', c.location.z) for c in ch]; base = [c.location.copy() for c in ch]; hit = .62
        for f in R:
            t = f / FPS; u = U(f); key(b, f, (0, 0, 0), (0, 0, lerp(-.6, .3, u)))
            for c, p0, z in zip(ch, base, zs):
                k = max(0, 1 - (t / hit)) if t < hit else 0; k = k ** .8 if k else 0; sq = -.05 * math.sin(min(1, max(0, (t - hit) * 7)) * math.pi) * z / 1.6
                key(c, f, p0 + V(0, 0, (z * 1.35) * k + sq))
            sh = .04 * math.exp(-max(0, t - hit) * 8) * (t >= hit); cam(f, (lerp(-1.6, .7, u), lerp(-7.6, -4.9, sm(u * 1.4)), lerp(1.9, 1.25, u) + sh * math.cos(f * 8)), (0, 0, lerp(1.7, 1.1, sm(u * 1.8))), (0, -1.0, 1.1))
        burst(C, 90, hit, lambda r: tuple(V(math.cos(q := r.uniform(0, 6.28)), math.sin(q), .75 + r.uniform(0, .3))), lambda r: (r.uniform(-1, 1), r.uniform(-1, .5), r.uniform(.1, .9)), 2.2, .042, -2, 2, N, 1.2, floor=0)
    elif name == 's4h':
        p = P('drum', 'thigh', 'tender'); bk = bucket(p); bk.location = (0, .7, 0); bg = burger(p); bg.location = (-2.6, -.5, 0); bg.scale = (.86,) * 3; fr = fries(); fr.location = (2.45, -.3, 0); fr.scale = (.95,) * 3
        inst(p['drum'], (1.25, -1.45, .36), (-.5, -.7, .15), .66); inst(p['thigh'], (-.8, -1.55, .38), (-.35, 0, -.2), .6); table(); cam = Cam(50, 6); rig((0, 0, 1.3), 1.05, 1.1, 1.3, 1.6); C = crumbs()
        for f in R: u = U(f); e = out(f / FPS * 1.6, 4); cam(f, (lerp(-1.5, 1.3, u), lerp(-17, lerp(-13.4, -12.0, u), e), lerp(1.0, 1.5, u)), (0, 0, 2.45), (0, -1.0, 1.4), roll=lerp(.05, 0, e))
        burst(C, 60, -.8, lambda r: (r.uniform(-4, 4), r.uniform(-3, 1), r.uniform(1, 6)), lambda r: (r.uniform(-.3, .3), 0, -.3), .6, .04, -.5, 3, N, floor=0, pre=True)
    elif name == 's5a':
        p = P('drum'); o = inst(p['drum']); table(); cam = Cam(60, 6); rig((0, 0, .5), 1.0, 1.4, 1.4, 1.1); C = crumbs('drum'); hit = 1.0
        for f in R:
            t = f / FPS; u = U(f); s = t - hit
            if s < 0: q = -s; z = .5 + 1.5 * q + .7 * q * q; rot = (-.25 - .3 * q, -.62 - 2.6 * q, .12 + .3 * q)
            else: h = .17 * abs(math.sin(min(s, .62) / .62 * math.pi)); z = .5 + h * (s < .62) - .03 * out(s * 3); rot = (-.25 - .1 * out(s * 2), -.62 - .16 * math.sin(min(s, .62) / .62 * math.pi) - .08 * out(s * 1.5), .12 + .12 * out(s * 1.4))
            key(o, f, (0, 0, z), rot); sh = .05 * math.exp(-max(0, s) * 6) * (s >= 0)
            cam(f, (lerp(-.7, .4, u), lerp(-6.0, -5.1, u), lerp(.55, .8, u) + sh * math.cos(f * 8)), (0, 0, lerp(1.75, .62, sm(u * 1.7))), (0, -.7, .5), roll=lerp(.04, -.01, u))
        burst(C, 150, hit, lambda r: (r.uniform(-.8, .8), r.uniform(-.7, .5), .12), lambda r: (r.uniform(-1, 1), r.uniform(-1, .7), r.uniform(.3, 1.5)), 1.9, .048, -2.2, 2, N, 1.0, floor=0)
    elif name == 's5b':
        p = P('drum', 'thigh', 'tender'); C = crumbs(); cam = Cam(50, 5); rig(k=1.35, r=.5, g=1.2, sc_=1.3); L_ = [('thigh', -2.45, 1.12, .62, .3), ('drum', 2.4, -1.0, .78, .1), ('tender', -2.4, -1.15, .6, .2), ('thigh', 2.5, 1.2, .5, 2.4)]
        for n, x, z, s, r in L_:
            o = inst(p[n])
            for f in R: t = f / FPS; e = out(t * 2.4, 4); key(o, f, (x * lerp(.1, 1, e) * (1 + .012 * t), lerp(1.5, 0, e), z * lerp(.1, 1, e) + .05 * math.sin(t * 1.4 + x)), (.12 * t, r + lerp(2.2, 0, e) + .07 * t, .25 * math.sin(t * .8 + x)), s)
        for f in R: cam(f, (0, lerp(-8.1, -7.7, U(f)), 0), (0, 0, 0), (0, -.3, 0))
        burst(C, 110, 0, lambda r: (r.uniform(-.8, .8), .5, r.uniform(-.6, .6)), lambda r: tuple(sph(r) * 1.0 + V(0, -.3, .1)), 5.5, .06, -.35, 2, N, 1.9)
    for a in bpy.data.actions:   # interpolación lineal entre fotogramas para un desenfoque correcto
        for lay in a.layers:
            for st in lay.strips:
                for cb in st.channelbags:
                    for fc in cb.fcurves: fc.keyframe_points.foreach_set('interpolation', [1] * len(fc.keyframe_points))
    return N

if __name__ == '__main__':
    name = sys.argv[1]; t0 = time.time(); N = build(name); rng_ = sys.argv[2] if len(sys.argv) > 2 else f'0:{N}'; od = sys.argv[3] if len(sys.argv) > 3 else f'{W}/fr'
    os.makedirs(od, exist_ok=True); a, b = map(int, rng_.split(':')) if ':' in rng_ else (int(rng_), int(rng_) + 1)
    if os.environ.get('PV'): sc.render.resolution_percentage = int(os.environ['PV'])
    if os.environ.get('TH'): sc.render.threads_mode = 'FIXED'; sc.render.threads = int(os.environ['TH'])
    print('BUILD', time.time() - t0, flush=True)
    for f in range(a, min(b, N)):
        q = f'{od}/{name}_{f:03d}.png'
        if os.path.exists(q) and not os.environ.get('PV'): continue
        sc.frame_set(f); sc.render.filepath = q + '.tmp.png'; t = time.time(); bpy.ops.render.render(write_still=True); os.replace(q + '.tmp.png', q); print('DONE', name, f, round(time.time() - t, 1), flush=True)
