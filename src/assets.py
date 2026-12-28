"""Modelos 3D: pollo (relieve desde foto), hamburguesa, papas, cubeta y migas."""
import bpy, numpy as np, math, os, random
from mathutils import Vector, Matrix, noise
W = os.environ['KW']

def img(p, data=False):
    im = bpy.data.images.load(p, check_existing=True)
    if data: im.colorspace_settings.name = 'Non-Color'
    return im

def mat(name, color=(.8, .8, .8), rough=.5, spec=.5, sss=0, sssr=(1, .4, .1), coat=0, emit=None, metallic=0, trans=0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']; I = b.inputs
    I['Base Color'].default_value = (*color, 1); I['Roughness'].default_value = rough
    I['Specular IOR Level'].default_value = spec; I['Coat Weight'].default_value = coat; I['Coat Roughness'].default_value = .12
    I['Subsurface Weight'].default_value = 0; I['Subsurface Radius'].default_value = sssr; I['Subsurface Scale'].default_value = .05
    I['Metallic'].default_value = metallic; I['Transmission Weight'].default_value = trans
    return m, m.node_tree, b

def bump(nt, b, scale, strength, dist=.01, detail=6, prev=None, coords='Object'):
    N = nt.nodes; L = nt.links
    tc = N.new('ShaderNodeTexCoord'); n = N.new('ShaderNodeTexImage'); n.image = img(f'{W}/gen/noise.png', True)   # ruido precalculado: mucho más rápido que el procedural
    mp = N.new('ShaderNodeVectorMath'); mp.operation = 'SCALE'; mp.inputs['Scale'].default_value = scale / 24
    L.new(tc.outputs[coords], mp.inputs[0]); L.new(mp.outputs[0], n.inputs['Vector'])
    bp = N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = strength; bp.inputs['Distance'].default_value = dist
    L.new(n.outputs[0], bp.inputs['Height'])
    if prev: L.new(prev.outputs[0], bp.inputs['Normal'])
    L.new(bp.outputs[0], b.inputs['Normal']); return bp, n

def link(o): bpy.context.scene.collection.objects.link(o); return o

GLOW = []
def crust_mat(name, tex, gain=1.38, sat=1.0):
    m, nt, b = mat(name, rough=.38, spec=.6, sss=.0)
    N, L = nt.nodes, nt.links
    t = N.new('ShaderNodeTexImage'); t.image = img(tex); t.interpolation = 'Cubic'
    h = N.new('ShaderNodeHueSaturation'); h.inputs['Value'].default_value = gain; h.inputs['Saturation'].default_value = sat; h.inputs['Hue'].default_value = .497
    L.new(t.outputs[0], h.inputs['Color'])
    # grano de empanizado: variación fina de color + relieve
    bp, n = bump(nt, b, 44, .42, .012, 9, coords='UV')
    r = N.new('ShaderNodeMapRange'); r.inputs[1].default_value = .3; r.inputs[2].default_value = .7; r.inputs[3].default_value = .78; r.inputs[4].default_value = 1.14
    L.new(n.outputs[0], r.inputs[0])
    mx = N.new('ShaderNodeVectorMath'); mx.operation = 'SCALE'; L.new(h.outputs[0], mx.inputs[0]); L.new(r.outputs[0], mx.inputs['Scale'])
    L.new(mx.outputs[0], b.inputs['Base Color'])
    L.new(mx.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = .12; GLOW.append(b.inputs['Emission Strength'])
    rr = N.new('ShaderNodeMapRange'); rr.inputs[1].default_value = .35; rr.inputs[2].default_value = .65; rr.inputs[3].default_value = .22; rr.inputs[4].default_value = .6
    L.new(n.outputs[0], rr.inputs[0]); L.new(rr.outputs[0], b.inputs['Roughness'])
    return m

def piece(n, step=5, thick=.62, relief=.36):
    """Malla cerrada a partir de silueta + profundidad. Tamaño ~2 unidades, plano XZ, frente hacia -Y."""
    import cv2
    a = cv2.imread(f'{W}/gen/{n}.png', -1)[..., 3]; d = np.load(f'{W}/gen/{n}_d.npy')
    m = (cv2.GaussianBlur(a, (0, 0), 3) > 128).astype('uint8')
    k, lab, st, _ = cv2.connectedComponentsWithStats(m); m = (lab == 1 + np.argmax(st[1:, 4])).astype('uint8')
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5); R = dt.max()
    infl = np.sqrt(np.clip(1 - (1 - np.clip(cv2.GaussianBlur(dt, (0, 0), 14) / R, 0, 1)) ** 2, 0, 1)) * R / 1024
    edge = np.clip(dt / 90, 0, 1); edge = np.sqrt(1 - (1 - edge) ** 2)
    dl = cv2.GaussianBlur(d, (0, 0), 45); dd = cv2.GaussianBlur(d, (0, 0), 2.5) - dl; e2 = np.clip(dt / 110, 0, 1); dd = dd * e2 * e2 * (3 - 2 * e2)
    front = (infl * thick * 1.15 + dl * .12 + dd * relief) * edge
    back = (infl * thick * .95 + cv2.flip(dd, 1) * m * relief * .5) * edge
    H = 2048; ys = np.arange(0, H, step); g = m[::step, ::step] > 0
    idx = -np.ones(g.shape, int); q = np.nonzero(g); idx[q] = np.arange(len(q[0])); nv = len(q[0])
    X = q[1] * step / 1024 - 1; Z = 1 - q[0] * step / 1024
    F = front[::step, ::step][q]; B = back[::step, ::step][q]
    inner = g & np.roll(g, 1, 0) & np.roll(g, -1, 0) & np.roll(g, 1, 1) & np.roll(g, -1, 1)
    bi = idx.copy(); iq = np.nonzero(inner); bi[iq] = nv + np.arange(len(iq[0]))
    V = np.r_[np.c_[X, -np.where(inner[q], F, 0), Z], np.c_[iq[1] * step / 1024 - 1, back[::step, ::step][iq], 1 - iq[0] * step / 1024]]
    c = g[:-1, :-1] & g[1:, :-1] & g[:-1, 1:] & g[1:, 1:]; y, x = np.nonzero(c)
    ff = np.c_[idx[y, x], idx[y+1, x], idx[y+1, x+1], idx[y, x+1]]; fb = np.c_[bi[y, x], bi[y, x+1], bi[y+1, x+1], bi[y+1, x]]
    ok = (fb >= nv).any(1); fb = fb[ok]
    used = np.zeros(len(V), bool); used[ff.ravel()] = 1; used[fb.ravel()] = 1; re = np.cumsum(used) - 1
    V = V[used]; Fc = re[np.r_[ff, fb]]
    c0 = np.array([X.mean(), 0, Z.mean()])
    me = bpy.data.meshes.new(n); me.from_pydata((V - c0).tolist(), [], Fc.tolist())
    uv = me.uv_layers.new().data; lv = np.empty(len(me.loops), 'i4'); me.loops.foreach_get('vertex_index', lv)
    uv.foreach_set('uv', np.c_[(V[lv, 0] + 1) / 2, (V[lv, 2] + 1) / 2].astype('f4').ravel())
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons)); me.update()
    p = f'{W}/gen/{n}_tex.png'
    if not os.path.exists(p):
        i = cv2.imread(f'{W}/gen/{n}_col.png'); i = cv2.resize(cv2.resize(i, (660, 660), interpolation=cv2.INTER_AREA), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        i = cv2.GaussianBlur(i, (0, 0), 3.2); i = cv2.addWeighted(i, 1.8, cv2.GaussianBlur(i, (0, 0), 9), -.8, 0); cv2.imwrite(p, i)
    me.materials.append(crust_mat(n, p)); return me

def inst(me, loc=(0, 0, 0), rot=(0, 0, 0), s=1):
    o = bpy.data.objects.new(me.name, me); o.location = loc; o.rotation_euler = rot
    o.scale = (s,) * 3 if not isinstance(s, tuple) else s; return link(o)

def lathe(name, prof, seg=128):
    V = [(r * math.cos(t), r * math.sin(t), z) for r, z in prof for t in [2 * math.pi * k / seg for k in range(seg)]]
    F = [(i*seg+k, i*seg+(k+1) % seg, (i+1)*seg+(k+1) % seg, (i+1)*seg+k) for i in range(len(prof)-1) for k in range(seg)]
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.polygons.foreach_set('use_smooth', [True] * len(F))
    uv = me.uv_layers.new().data
    for l in me.loops:
        i, k = divmod(l.vertex_index, seg); uv[l.index].uv = (k / seg, i / (len(prof) - 1))
    return me

def parent(children, name='grp'):
    e = link(bpy.data.objects.new(name, None))
    for c in children: c.parent = e
    return e

def fuse(objs):
    """Une un grupo rígido en una sola malla: un único BVH sin instancias solapadas (render mucho más rápido)."""
    import bmesh
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); tmp = []
    for o in objs:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); me.transform(o.matrix_world)
        for u in list(me.uv_layers)[1:]: me.uv_layers.remove(u)
        if me.uv_layers: me.uv_layers[0].name = 'UVMap'
        else: me.uv_layers.new(name='UVMap')
        tmp.append(link(bpy.data.objects.new('f', me)))
    with bpy.context.temp_override(active_object=tmp[0], object=tmp[0], selected_objects=tmp, selected_editable_objects=tmp): bpy.ops.object.join()
    for o in objs: bpy.data.objects.remove(o)
    return tmp[0]

def rot_rand(rng): return tuple(rng.uniform(0, 6.283) for _ in range(3))
def rot_face(rng): return (rng.uniform(-.45, .3), rng.uniform(0, 6.283), rng.uniform(-.5, .5))

def bucket(P):
    """Cubeta roja lisa sin marca, llena de pollo. Base en z=0, alto ~2.6."""
    r0, r1, h = .95, 1.32, 2.2
    pr = [(0, .04), (r0 - .02, .04), (r0, 0)] + [(r0 + (r1 - r0) * t, h * t) for t in np.linspace(.01, 1, 14)]
    for t in np.linspace(0, math.pi, 9): pr.append((r1 + .035 - .045 * math.cos(t), h + .045 * math.sin(t)))
    pr += [(r1 - .05 - (r1 - r0) * t, h - h * t) for t in np.linspace(0, .5, 5)]
    me = lathe('bucket', pr, 160)
    m, nt, b = mat('paper', (.50, .004, .008), .33, .5, coat=.35); bump(nt, b, 60, .05, .004); me.materials.append(m)
    o = [inst(me)]
    f = lathe('fill', [(0, h - .3), (r1 - .1, h - .35)], 48); fm, _, _ = mat('fill', (.10, .03, .008), .9); f.materials.append(fm); o.append(inst(f))
    rng = random.Random(8)
    lay = [('thigh', -.55, -.72, 2.32, .62), ('drum', .48, -.72, 2.42, .66), ('thigh', .85, .1, 2.35, .62), ('tender', -.9, .05, 2.45, .62), ('thigh', 0, .2, 2.62, .74),
           ('drum', -.35, .62, 2.6, .7), ('tender', .45, .7, 2.6, .7), ('thigh', -.02, -.55, 2.72, .52), ('drum', .3, .05, 3.02, .62), ('thigh', -.45, -.1, 2.95, .55)]
    rots = [(-.35, .2, .25), (-.3, -.5, -.2), (-.2, 1.9, .9), (-.1, .9, -.7), (-.7, .4, 0), (-.2, 2.6, .2), (.0, .2, .3), (-.25, 2.8, -.15), (-.2, -1.9, .25), (-.4, 1.2, -.3)]
    for (n, x, y, z, s), r in zip(lay, rots): o.append(inst(P[n], (x, y, z), r, s))
    return parent([fuse(o)], 'bucket')

def fries(seed=3):
    rng = random.Random(seed); o = []
    m, nt, b = mat('fry', (.86, .50, .10), .4, .5, sss=.12, sssr=(1, .5, .1))
    N, L = nt.nodes, nt.links; bp, n = bump(nt, b, 14, .35, .02, 8)
    cr = N.new('ShaderNodeValToRGB'); e = cr.color_ramp.elements; e[0].position = .2; e[0].color = (.62, .24, .025, 1); e[1].position = .62; e[1].color = (.93, .55, .11, 1)
    L.new(n.outputs[0], cr.inputs[0]); L.new(cr.outputs[0], b.inputs['Base Color'])
    salt, _, _ = mat('salt', (.95, .95, .92), .15, .8)
    for v in range(7):
        Vv, Fv = [], []; S = 14; ln = 2.0; w = .082; bend = rng.uniform(-.07, .07); tw = rng.uniform(-.3, .3)
        for i in range(S + 1):
            t = i / S; z = t * ln; tap = 1 - .25 * max(0, abs(t - .5) * 2 - .85) / .15
            for k in range(12):
                a = 2 * math.pi * k / 12 + math.pi / 4; c, s_ = math.cos(a), math.sin(a)
                q = max(abs(c), abs(s_)); rr = w * tap / (q ** .82) * (1 + .09 * noise.noise(Vector((v * 9 + c * 1.3, s_ * 1.3, z * 3))))
                x, y = rr * math.cos(a + tw * t), rr * math.sin(a + tw * t); Vv.append((x + bend * math.sin(t * math.pi), y, z))
        for i in range(S):
            for k in range(12): Fv.append((i*12+k, i*12+(k+1) % 12, (i+1)*12+(k+1) % 12, (i+1)*12+k))
        Fv += [tuple(range(11, -1, -1)), tuple(S * 12 + k for k in range(12))]
        me = bpy.data.meshes.new(f'fry{v}'); me.from_pydata(Vv, [], Fv); me.polygons.foreach_set('use_smooth', [True] * len(Fv)); me.materials.append(m); o.append(me)
    sm = bpy.data.meshes.new('salt'); q = .011
    sm.from_pydata([(x*q, y*q, z*q) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]); sm.materials.append(salt)
    objs = []
    for i in range(64):
        x = rng.uniform(-.74, .74); y = rng.uniform(-.24, .26); hh = .35 + .55 * (1 - (x / .85) ** 2) + rng.uniform(-.25, .3) + .15 * (y > 0)
        f = inst(rng.choice(o), (x * .62, y * .75, hh), (rng.uniform(-.13, .1) - y * .3, x * .24 + rng.uniform(-.08, .08), rng.uniform(0, 6.28)), rng.uniform(.9, 1.08)); objs.append(f)
        for _ in range(7):
            a = rng.choice([-math.pi/2 + rng.uniform(-.6, .6)]); mw = f.rotation_euler.to_matrix(); p = Vector((0, 0, rng.uniform(.8, 1.95))); off = Vector((math.cos(a), math.sin(a), 0)) * .083
            objs.append(inst(sm, tuple(Vector(f.location) + mw @ p + off), rot_rand(rng), rng.uniform(.7, 1.5)))
    # cartón rojo liso
    def shell(back):
        V, F = [], []; nu, nv = 40, 14
        for j in range(nv + 1):
            v = j / nv
            for i in range(nu + 1):
                u = i / nu * 2 - 1; hw = .62 + .22 * v; top = (1.18 + .10 * u * u - .22 * (1 - u * u)) if not back else (1.55 + .38 * (1 - u * u) - .3 * u * u)
                yy = .34 * (1 - abs(u) ** 2.6) * (1 + .25 * v) ; V.append((u * hw, yy if back else -yy, v * top))
        for j in range(nv):
            for i in range(nu):
                a = j * (nu + 1) + i; F.append((a, a + 1, a + nu + 2, a + nu + 1))
        me = bpy.data.meshes.new('carton'); me.from_pydata(V, [], F); me.polygons.foreach_set('use_smooth', [True] * len(F)); return me
    pm, nt, b = mat('carton', (.50, .004, .008), .35, .5, coat=.3)
    for bk in (0, 1):
        me = shell(bk); me.materials.append(pm); c = inst(me); s = c.modifiers.new('s', 'SOLIDIFY'); s.thickness = .02; objs.append(c)
    return parent([fuse(objs)], 'fries')

def ruffle(name, r0, r1, amp, seed, m, nr=20, seg=320, droop=.12):
    V, F = [], []
    for i in range(nr + 1):
        t = i / nr
        for k in range(seg):
            a = 2 * math.pi * k / seg; c, s = math.cos(a), math.sin(a)
            w = noise.noise(Vector((c * 2.4 + seed, s * 2.4, t * .6))) + .55 * noise.noise(Vector((c * 7 + seed, s * 7, t * 1.4))) + .3 * noise.noise(Vector((c * 17, s * 17 + seed, t * 2)))
            r = r0 + (r1 - r0) * t * (1 + .22 * noise.noise(Vector((c * 3, s * 3 + seed, 5))))
            V.append((r * c, r * s, amp * w * t ** 1.6 - droop * t ** 3))
    for i in range(nr):
        for k in range(seg): F.append((i*seg+k, i*seg+(k+1) % seg, (i+1)*seg+(k+1) % seg, (i+1)*seg+k))
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.polygons.foreach_set('use_smooth', [True] * len(F)); me.materials.append(m); return me

def burger(P, layers=False):
    """Pan escaneado (Poly Haven, CC0) cortado en dos + filete crujiente, lechuga, queso, pepinillos y salsa. Base z=0, radio ~1.15."""
    import bmesh
    if 'bunT' not in bpy.data.meshes:
        before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=f'{W}/ph/bun.gltf')
        new = [o for o in bpy.data.objects if o not in before]
        o = [o for o in new if o.name.endswith('02')][0]; me = o.data.copy(); me.transform(o.matrix_world)
        co = np.array([v.co for v in me.vertices]); lo, hi = co.min(0).tolist(), co.max(0).tolist(); k = 2.36 / (hi[0] - lo[0])
        me.transform(Matrix.Scale(k, 4) @ Matrix.Translation((-(lo[0]+hi[0])/2, -(lo[1]+hi[1])/2, -lo[2]))); H = float((hi[2] - lo[2]) * k); cut = H * .52
        for nm, top in (('bunT', True), ('bunB', False)):
            bm = bmesh.new(); bm.from_mesh(me); g = bm.verts[:] + bm.edges[:] + bm.faces[:]
            r = bmesh.ops.bisect_plane(bm, geom=g, plane_co=(0, 0, cut), plane_no=(0, 0, 1), clear_inner=top, clear_outer=not top)
            bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
            m2 = bpy.data.meshes.new(nm); bm.to_mesh(m2); bm.free()
            for mm in me.materials: m2.materials.append(mm)
            m2.polygons.foreach_set('use_smooth', [True] * len(m2.polygons))
            m2.transform(Matrix.Translation((0, 0, -cut if top else 0))); m2['h'] = H - cut if top else cut
        for mm in me.materials:
            b = mm.node_tree.nodes.get('Principled BSDF')
            nt = mm.node_tree; N, L = nt.nodes, nt.links; b.inputs['Coat Weight'].default_value = .55; b.inputs['Coat Roughness'].default_value = .2
            src = b.inputs['Base Color'].links[0].from_socket; ge = N.new('ShaderNodeNewGeometry'); sp = N.new('ShaderNodeSeparateXYZ'); L.new(ge.outputs['Normal'], sp.inputs[0])
            tc = N.new('ShaderNodeTexCoord'); nz = N.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 2.2; nz.inputs['Detail'].default_value = 6; L.new(tc.outputs['Object'], nz.inputs[0])
            ad = N.new('ShaderNodeMath'); ad.operation = 'MULTIPLY_ADD'; L.new(nz.outputs[0], ad.inputs[0]); ad.inputs[1].default_value = .8; L.new(sp.outputs[2], ad.inputs[2])
            cr = N.new('ShaderNodeValToRGB'); e = cr.color_ramp.elements; e[0].position = .30; e[0].color = (1.5, 1.05, .55, 1); e[1].position = .85; e[1].color = (1.05, .40, .10, 1); L.new(ad.outputs[0], cr.inputs[0])
            mu = N.new('ShaderNodeVectorMath'); mu.operation = 'MULTIPLY'; L.new(src, mu.inputs[0]); L.new(cr.outputs[0], mu.inputs[1]); L.new(mu.outputs[0], b.inputs['Base Color'])
        for o in new: bpy.data.objects.remove(o)
    T, B = bpy.data.meshes['bunT'], bpy.data.meshes['bunB']; o = [inst(B, s=(1, 1, .72))]; z = B['h'] * .72
    let, nt, b = mat('lettuce', (.16, .42, .03), .35, .5, sss=.25, sssr=(.5, 1, .1)); bp, n = bump(nt, b, 7, .5, .03, 5)
    N, L = nt.nodes, nt.links; cr = N.new('ShaderNodeValToRGB'); e = cr.color_ramp.elements; e[0].position = .35; e[0].color = (.09, .30, .015, 1); e[1].position = .68; e[1].color = (.45, .66, .16, 1)
    L.new(n.outputs[0], cr.inputs[0]); L.new(cr.outputs[0], b.inputs['Base Color'])
    chz, _, _ = mat('cheese', (.95, .42, .03), .28, .5, sss=.2, sssr=(1, .4, .05)); sau, _, _ = mat('sauce', (.90, .72, .48), .18, .6, sss=.15, coat=.4)
    pk, nt, b = mat('pickle', (.28, .36, .04), .2, .6, sss=.2, sssr=(.6, 1, .1), coat=.5); bump(nt, b, 9, .4, .02)
    o.append(inst(ruffle('let1', .3, 1.34, .26, 1, let), (0, 0, z + .10))); o.append(inst(ruffle('let2', .3, 1.26, .24, 6, let), (0, 0, z + .17), (0, 0, 1)))
    # filetes: muslo acostado, frente hacia arriba
    rg = random.Random(5)
    for k in range(9):
        a = k / 9 * 2 * math.pi + .1; n = ('thigh', 'thigh', 'tender')[k % 3]; sc = .50 if n == 'thigh' else .47
        o.append(inst(P[n], (.86 * math.cos(a), .86 * math.sin(a), z + .47 + rg.uniform(-.05, .05)), (rg.uniform(-.15, .15), rg.uniform(-.3, .3) + (.65 if n == 'tender' else 0), a + math.pi / 2), (sc * 1.1, sc * 1.05, sc)))
    o.append(inst(P['thigh'], (0, 0, z + .47), (-math.pi/2, 0, .25), (.95, .6, .95)))
    # queso: lámina que cae sobre el filete
    V, F = [], []; n_ = 48; q = 1.02
    for i in range(n_ + 1):
        for j in range(n_ + 1):
            x, y = (i / n_ * 2 - 1) * q, (j / n_ * 2 - 1) * q; r = math.hypot(x, y); d = max(0, r - .86)
            V.append((x * (1 - .16 * d), y * (1 - .16 * d), -.95 * d ** 1.15 + .03 * noise.noise(Vector((x * 2, y * 2, 3)))))
    for i in range(n_):
        for j in range(n_): a = i * (n_ + 1) + j; F.append((a, a + n_ + 1, a + n_ + 2, a + 1))
    me = bpy.data.meshes.new('cheese'); me.from_pydata(V, [], F); me.polygons.foreach_set('use_smooth', [True] * len(F)); me.materials.append(chz)
    c = inst(me, (0, 0, z + .86), (0, 0, .62)); s = c.modifiers.new('s', 'SOLIDIFY'); s.thickness = .045; bv = c.modifiers.new('b', 'BEVEL'); bv.width = .015; bv.segments = 3; o.append(c)
    pm = lathe('pickle', [(0, .05), (.30, .05), (.345, .035), (.36, 0), (.345, -.035), (.30, -.05), (0, -.05)], 48); pm.materials.append(pk)
    for a in (-2.25, -1.45, -.6, .5, 1.7, 2.9): o.append(inst(pm, (.78 * math.cos(a), .78 * math.sin(a), z + .91), (.12 * math.sin(a), -.12 * math.cos(a), a)))
    # salsa con goteos
    V, F = [], []; seg, nr = 260, 26; DR = [(rg.uniform(0, 6.28), rg.uniform(.15, .42), rg.uniform(.05, .11)) for _ in range(15)]
    for i in range(nr + 1):
        t = i / nr
        for k in range(seg):
            a = 2 * math.pi * k / seg; dr = sum(h_ * math.exp(-(((a - c_ + math.pi) % (2 * math.pi) - math.pi) / w_) ** 2) for c_, h_, w_ in DR)
            R = 1.06 + .05 * math.sin(a * 5); s_ = min(1, t / .7); f = max(0, (t - .7) / .3)
            V.append(((R * s_ + .05 * math.sin(f * math.pi / 2)) * math.cos(a), (R * s_ + .05 * math.sin(f * math.pi / 2)) * math.sin(a), -f ** 1.3 * (.07 + dr * .8)))
    for i in range(nr):
        for k in range(seg): F.append((i*seg+k, i*seg+(k+1) % seg, (i+1)*seg+(k+1) % seg, (i+1)*seg+k))
    me = bpy.data.meshes.new('sauce'); me.from_pydata(V, [], F); me.polygons.foreach_set('use_smooth', [True] * len(F)); me.materials.append(sau)
    c = inst(me, (0, 0, z + 1.02)); s = c.modifiers.new('s', 'SOLIDIFY'); s.thickness = .055; s.offset = 1; sb = c.modifiers.new('b', 'SUBSURF'); sb.levels = 1; sb.render_levels = 1; o.append(c)
    top = inst(T, (0, 0, z + 1.01), (.03, -.02, .4)); sb = top.modifiers.new('s', 'SUBSURF'); sb.levels = sb.render_levels = 1; o.append(top)
    ses, _, _ = mat('sesame', (.88, .70, .42), .35, .5, sss=.1); sm = lathe('sesame', [(.026 * math.sin(t) * (1 + .35 * math.cos(t)), -.045 * math.cos(t)) for t in np.linspace(0, math.pi, 9)], 12); sm.materials.append(ses)
    from mathutils.bvhtree import BVHTree
    bv = BVHTree.FromPolygons([v.co[:] for v in T.vertices], [p_.vertices[:] for p_ in T.polygons]); M = Matrix.Translation(top.location) @ top.rotation_euler.to_matrix().to_4x4()
    for _ in range(110):
        a, q_ = rg.uniform(0, 6.28), 1.0 * math.sqrt(rg.random()); h_ = bv.ray_cast(Vector((q_ * math.cos(a), q_ * math.sin(a), 5)), Vector((0, 0, -1)))
        if h_[0] is None or h_[1].z < .3: continue
        ax = h_[1].cross(Vector((rg.uniform(-1, 1), rg.uniform(-1, 1), .1))).normalized(); e_ = (M.to_3x3() @ ax).to_track_quat('Z', 'Y').to_euler()
        o.append(inst(sm, tuple(M @ (h_[0] + h_[1] * .008)), tuple(e_), rg.uniform(.85, 1.15)))
    if not layers: return parent([fuse(o)], 'burger')
    nl = [c_ for c_ in o if c_.data.name in ('thigh', 'tender')]; tp = [c_ for c_ in o if c_.data.name in ('sesame', 'bunT')]; pk_ = [c_ for c_ in o if c_.data.name == 'pickle']
    rest = [c_ for c_ in o if c_ not in nl + tp + pk_]; g = [(fuse(nl), z + .47), (fuse(tp), z + 1.01), (fuse(pk_), z + .91)]
    for q_, h_ in g: q_['h'] = float(h_)
    return parent(rest + [q_ for q_, _ in g], 'burger')

def crumbs(tex='thigh', n=14, seed=1):
    out = []; rng = random.Random(seed)
    m = crust_mat('crumb', f'{W}/gen/{tex}_tex.png', 1.05)
    for i in range(n):
        import bmesh
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1); sx, sy, sz = rng.uniform(.7, 1.3), rng.uniform(.5, 1), rng.uniform(.18, .5)
        for v in bm.verts:
            p = v.co.copy(); k = 1 + .55 * noise.noise(p * 1.3 + Vector((i * 7, 0, 0))) + .3 * noise.noise(p * 3.1 + Vector((0, i * 5, 0))) + .1 * noise.noise(p * 8)
            bend = .4 * p.x * p.x; v.co = Vector((p.x * sx * k, p.y * sy * k, p.z * sz * k + bend * .5))
        me = bpy.data.meshes.new(f'crumb{i}'); bm.to_mesh(me); bm.free(); u0, v0 = rng.uniform(.35, .6), rng.uniform(.4, .6)
        uv = me.uv_layers.new().data
        for l in me.loops: c = me.vertices[l.vertex_index].co; uv[l.index].uv = (u0 + c.x * .035, v0 + (c.y + c.z) * .035)
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons)); me.materials.append(m); out.append(me)
    return out
