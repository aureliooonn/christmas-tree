"""
Christmas tree made of text characters, drawn as a spinning 3D point cloud
in a Tkinter window.   v2: Santa Claus, a casting magic circle and sound.

    py -m pip install numpy pygame
    py christmas_tree.py

Controls:  SPACE = pause   R = replay   C = cast a spell   M = mute   L = loop on/off   ESC = quit
The show loops forever by default (music box music too).

All sounds (music box "Jingle Bells", sleigh bells, "Ho ho ho", spell magic ...)
are synthesised with numpy at start-up, so no audio files are needed.
If pygame is missing the animation simply runs silently.
"""
import math
import os
import time
import numpy as np

W = H = 805
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- geometry --
TREE_H, TREE_R, BASE_Y, TIERS = 2.5, 1.15, -1.2, 5
CAM_DIST, FOCAL, TILT = 9.0, 2250.0 * 805 / 900 * 0.85, 0.36

GOLD = (255, 205, 70)
RED = (230, 45, 50)
BAUBLES = [RED, GOLD, (70, 130, 255), (255, 125, 190), (255, 150, 40), (170, 90, 230)]

# timeline (seconds of scene time)
T_SANTA = 7.7          # Santa pops in
T_VOICE = 8.35         # first "Ho ho ho!"
CHARGE = 1.3           # spell charge-up before the impact
T_FIRST_CAST = 11.4    # first spell impact (the circle ignites CHARGE seconds before)
T_CIRCLE = T_FIRST_CAST - CHARGE
CAST_EVERY = 9.0
LOOP_AT = T_FIRST_CAST + 3 * CAST_EVERY + 3.0   # the whole show restarts by itself after this many seconds
FADE = 1.6

# angle(deg), distance from trunk, (sx, sy, sz), yaw(deg), box color, ribbon color, delay
GIFTS = [
    (200, 1.20, (.55, .42, .50), 25, (150, 100, 210), GOLD, 0.00),
    (250, 1.05, (.42, .55, .42), -15, (60, 170, 90), RED, 0.25),
    (320, 1.30, (.60, .40, .50), 40, RED, GOLD, 0.50),
    (10, 1.20, (.45, .35, .45), 10, (60, 100, 230), RED, 0.75),
    (80, 1.25, (.50, .45, .50), -30, (235, 120, 40), GOLD, 1.00),
    (140, 1.10, (.38, .30, .38), 20, RED, GOLD, 1.25),
]


def rot_y(p, a):
    c, s = math.cos(a), math.sin(a)
    return p @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T


def tree_radius(h):
    """Radius of the tree at relative height h (0 bottom .. 1 top), with drooping tiers."""
    frac = (h * TIERS) % 1.0
    return TREE_R * (1 - h) * (0.62 + 0.38 * (1 - frac))


def unit_sphere(n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def sphere(center, radius, n):
    return np.asarray(center) + unit_sphere(n) * radius


def ellipsoid(center, radii, n):
    return np.asarray(center) + unit_sphere(n) * np.asarray(radii)


def ycyl(cx, y0, y1, cz, r, n):
    """Side surface of a vertical cylinder."""
    a = rng.random(n) * 2 * np.pi
    return np.stack([cx + r * np.cos(a), rng.uniform(y0, y1, n), cz + r * np.sin(a)], 1)


def box_surface(size, n):
    """Random points on the surface of a box centered at the origin, plus face normals."""
    sx, sy, sz = size
    areas = np.array([sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy])
    face = rng.choice(6, n, p=areas / areas.sum())
    pts = rng.uniform(-.5, .5, (n, 3)) * np.array(size)
    nrm = np.zeros((n, 3))
    for f in range(6):
        m = face == f
        axis, sign = f // 2, (1 if f % 2 else -1)
        pts[m, axis] = sign * size[axis] / 2
        nrm[m, axis] = sign
    return pts, nrm


class Cloud:
    """Collects points (position, color, time-it-appears)."""

    def __init__(self):
        self._p, self._c, self._t = [], [], []

    def add(self, pts, color, t0):
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        self._p.append(pts)
        self._c.append(np.broadcast_to(np.asarray(color, float), (n, 3)).copy())
        self._t.append(np.broadcast_to(np.asarray(t0, float), (n,)).copy())

    def finish(self):
        self.pos = np.concatenate(self._p)
        self.col = np.clip(np.concatenate(self._c), 0, 255)
        self.t0 = np.concatenate(self._t)
        return self


# ------------------------------------------------------------- tree scene ---
def build_scene():
    cloud = Cloud()

    # ground disc (snowy white)
    n = 38000
    r = 1.95 * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    pts = np.stack([r * np.cos(a), np.full(n, BASE_Y - 0.02), r * np.sin(a)], 1)
    shade = 190 + rng.random((n, 1)) * 60
    cloud.add(pts, np.hstack([shade * .85, shade * .93, shade]), r * 0.35)

    # trunk
    n = 120
    a = rng.random(n) * 2 * np.pi
    pts = np.stack([.13 * np.cos(a), BASE_Y + rng.random(n) * .3, .13 * np.sin(a)], 1)
    cloud.add(pts, (110, 70, 40), 0.2)

    # tree body: mostly on the surface, grows from the bottom up
    n = 22000
    h = rng.random(n) ** 0.85
    a = rng.random(n) * 2 * np.pi
    r = tree_radius(h) * (1 - rng.random(n) ** 3 * 0.85)
    pts = np.stack([r * np.cos(a), BASE_Y + h * TREE_H, r * np.sin(a)], 1)
    k = rng.random((n, 1))
    col = np.hstack([15 + 35 * k, 105 + 125 * k, 25 + 40 * k])
    cloud.add(pts, col, 0.4 + h * 2.8 + rng.random(n) * .25)

    # red garland spiral
    n = 3500
    h = np.sort(rng.uniform(0.07, 0.90, n))
    ang = h * 5.5 * 2 * np.pi
    r = tree_radius(h) * 1.04
    pts = np.stack([r * np.cos(ang), BASE_Y + h * TREE_H + rng.uniform(-.02, .02, n), r * np.sin(ang)], 1)
    cloud.add(pts, np.array(RED) * rng.uniform(.8, 1.1, (n, 1)), 3.4 + (h - .07) * 2.2)

    # gold garland, spiralling the other way
    n = 2600
    h = np.sort(rng.uniform(0.10, 0.88, n))
    ang = -h * 4.2 * 2 * np.pi + 1.0
    r = tree_radius(h) * 1.05
    pts = np.stack([r * np.cos(ang), BASE_Y + h * TREE_H + rng.uniform(-.015, .015, n), r * np.sin(ang)], 1)
    cloud.add(pts, np.array(GOLD) * rng.uniform(.8, 1.1, (n, 1)), 3.8 + (h - .1) * 2.0)

    # baubles
    for i in range(20):
        h, a = rng.uniform(0.08, 0.85), rng.uniform(0, 2 * np.pi)
        r = tree_radius(h) * 0.97
        c = (r * math.cos(a), BASE_Y + h * TREE_H - .03, r * math.sin(a))
        cloud.add(sphere(c, .1, 260), BAUBLES[i % len(BAUBLES)], 4.6 + i * .12)

    # star on top
    n, cy = 800, BASE_Y + TREE_H + 0.13
    star = []
    while len(star) < n:
        x, y = rng.uniform(-1, 1, 2)
        ang, rad = math.atan2(y, x), math.hypot(x, y)
        d = abs((ang - math.pi / 2 + math.pi / 5) % (2 * math.pi / 5) - math.pi / 5)
        if rad <= 1.0 + (0.42 - 1.0) * d / (math.pi / 5):
            star.append((x * .19, cy + y * .19, rng.uniform(-.04, .04)))
    cloud.add(star, (255, 215, 80), 4.2)

    # gifts: boxes, crossed ribbons and a bow
    for deg, dist, size, yaw, color, rib, delay in GIFTS:
        a, y = math.radians(deg), math.radians(yaw)
        sx, sy, sz = size
        base = np.array([dist * math.cos(a), BASE_Y + sy / 2, dist * math.sin(a)])
        pts, nrm = box_surface(size, 3200)
        w = .06 * (sx + sz) / 1.0
        is_rib = ((np.abs(pts[:, 0]) < w) & (nrm[:, 0] == 0)) | ((np.abs(pts[:, 2]) < w) & (nrm[:, 2] == 0))
        col = np.where(is_rib[:, None], np.array(rib, float), np.array(color, float))
        col = col * rng.uniform(.85, 1.1, (len(pts), 1))
        t0 = 5.4 + delay + (pts[:, 1] / sy + .5) * .4 + is_rib * .35
        cloud.add(rot_y(pts, y) + base, col, t0)
        for sgn in (-1, 1):
            bow = sphere((sgn * .07, sy / 2 + .03, 0), .055, 40)
            cloud.add(rot_y(bow, y) + base, rib, 6.6 + delay)

    return cloud.finish()


# ------------------------------------------------------------------ santa ---
RED_S = np.array((214, 32, 42.))
WHITE = np.array((246, 246, 252.))
BLACK = np.array((28, 28, 34.))
SKIN = np.array((255, 206, 172.))
ROSY = np.array((255, 140, 135.))
SACK = np.array((176, 122, 70.))

# Santa stands in front-left, always facing the viewer (he does not spin with the tree)
SANTA_POS = np.array([-1.10, BASE_Y, 0.95])
SANTA_S, SANTA_YAW = 1.25, 0.5
SHOULDER = np.array([.20, .70, 0.0])        # pivot of the waving arm (+x = towards the tree)


def santa_world(p):
    return rot_y(np.asarray(p, float) * SANTA_S, SANTA_YAW) + SANTA_POS


def rot_z(p, a):
    c, s = math.cos(a), math.sin(a)
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c, p[:, 2]], 1)


def arm_parts():
    """Arm hanging straight down from the shoulder: red sleeve, white cuff, black glove."""
    parts = [(ycyl(0, -.27, -.03, 0, .052, 380), RED_S),
             (ycyl(0, -.31, -.27, 0, .06, 130), WHITE),
             (ellipsoid((0, -.345, 0), (.064, .064, .064), 170), BLACK)]
    pts = np.concatenate([p for p, _ in parts])
    col = np.concatenate([np.tile(c, (len(p), 1)) for p, c in parts])
    return pts, col * rng.uniform(.9, 1.08, (len(pts), 1))


ARM_PTS, ARM_COL = arm_parts()


def build_santa():
    c = Cloud()

    def add(pts, col):
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        col = np.broadcast_to(np.asarray(col, float), (n, 3)) * rng.uniform(.88, 1.08, (n, 1))
        c.add(pts, col, T_SANTA + np.clip(pts[:, 1] / 1.1, 0, 1) * .8)

    for sx in (-1, 1):
        add(ellipsoid((sx * .075, .045, .03), (.068, .05, .095), 280), BLACK)        # boots
        add(ycyl(sx * .075, .07, .34, 0, .064, 280), RED_S)                           # trousers

    # coat: red, white hem, white front strip, black belt
    n = 3400
    p = ellipsoid((0, .52, 0), (.215, .26, .2), n)
    col = np.tile(RED_S, (n, 1))
    col[(p[:, 2] > 0) & (np.abs(p[:, 0]) < .03)] = WHITE
    col[p[:, 1] < .31] = WHITE
    col[np.abs(p[:, 1] - .46) < .028] = BLACK
    add(p, col)
    bk, _ = box_surface((.07, .06, .025), 170)
    add(bk + (0, .46, .197), GOLD)                                                    # belt buckle
    for by in (.56, .63, .70):
        bz = .2 * math.sqrt(1 - ((by - .52) / .26) ** 2) + .004
        add(sphere((0, by, bz), .016, 40), BLACK)                                     # buttons

    # head, cheeks, eyes, nose
    p = ellipsoid((0, .89, 0), (.13, .13, .12), 1000)
    col = np.tile(SKIN, (len(p), 1))
    cheeks = (p[:, 2] > .06) & (np.abs(p[:, 0]) > .05) & (p[:, 1] < .91) & (p[:, 1] > .83)
    col[cheeks] = ROSY
    add(p, col)
    for sx in (-1, 1):
        add(sphere((sx * .045, .925, .108), .013, 40), BLACK)
        add(ellipsoid((sx * .05, .866, .113), (.056, .026, .03), 120), WHITE)          # moustache
        add(sphere((sx * .128, .90, -.01), .04, 90), WHITE)                            # side hair
    add(sphere((0, .895, .122), .026, 90), (255, 120, 120))
    add(ellipsoid((0, .80, .03), (.125, .105, .095), 900), WHITE)                      # beard

    # hat: white brim, red cone drooping to the side, pompom
    add(ycyl(0, .955, .995, -.005, .138, 420), WHITE)
    u = rng.random(1500) ** 0.8
    a = rng.random(1500) * 2 * np.pi
    rad = .13 * (1 - u) ** .85 + .012
    hat = np.stack([.17 * u ** 2 + rad * np.cos(a), .99 + .25 * u - .07 * u ** 2, -.04 * u ** 2 + rad * np.sin(a)], 1)
    add(hat, RED_S)
    add(sphere((.17, .99 + .18, -.04), .042, 170), WHITE)

    # arm hanging at his side
    add(rot_z(ARM_PTS, -.22) + (-.2, .70, 0), ARM_COL)

    # sack of presents standing next to him
    add(ellipsoid((-.40, .17, .06), (.15, .17, .13), 900), SACK)
    add(ycyl(-.40, .30, .36, .06, .055, 150), (205, 175, 95))
    for dx, dz, colr in ((-.43, .04, (60, 100, 230)), (-.37, .08, RED), (-.40, .02, (60, 170, 90))):
        bp, _ = box_surface((.09, .09, .09), 200)
        add(bp + (dx, .42, dz), colr)

    s = c.finish()
    s.pos = santa_world(s.pos)
    return s


# ----------------------------------------------------------- magic circle ---
R_OUT, R_IN = 1.64, 1.26
GROUND_BIAS = 0.25     # decal bias: magic drawn on the snow wins its character cell

RUNES = [
    [(0, -1, 0, 1), (0, .4, .7, 1), (0, -.2, .7, .4)],
    [(-.6, -1, -.6, 1), (-.6, 1, .5, .5), (.5, .5, .5, -1)],
    [(-.5, -1, -.5, 1), (-.5, .5, .5, 0), (.5, 0, -.5, -.5)],
    [(-.5, -1, -.5, 1), (-.5, 1, .5, .5), (-.5, .2, .5, -.3)],
    [(.5, .9, -.4, 0), (-.4, 0, .5, -.9)],
    [(-.6, 1, .6, -1), (-.6, -1, .6, 1)],
    [(-.5, -1, -.5, 1), (-.5, 1, .5, .4), (.5, .4, -.5, -.2)],
    [(.4, 1, -.4, .3), (-.4, .3, .4, -.3), (.4, -.3, -.4, -1)],
    [(0, -1, 0, 1), (0, .1, -.6, 1), (0, .1, .6, 1)],
    [(-.5, -1, -.5, 1), (-.5, 1, .5, .5), (.5, .5, -.5, 0), (-.5, 0, .5, -.5), (.5, -.5, -.5, -1)],
    [(-.6, 1, .6, -1), (.6, 1, -.6, -1), (-.6, 1, -.6, -1), (.6, 1, .6, -1)],
]

CYAN = np.array((90, 225, 255.))
VIOLET = np.array((185, 110, 255.))
PINK = np.array((255, 120, 200.))
GOLDV = np.array((255, 215, 100.))
PALETTE = np.array([CYAN, VIOLET, GOLDV, WHITE, PINK])
# colour pairs per "kind": 0 outer rings, 1 runes, 2 inner ring, 3 pentagram
KIND_C0 = np.array([CYAN, GOLDV, VIOLET, GOLDV])
KIND_C1 = np.array([VIOLET, PINK, CYAN, WHITE])
KIND_FREQ = np.array([2.0, 3.0, 1.0, 2.0])
KIND_SPD = np.array([.40, .50, -.35, .60])


def rot2(xz, a):
    c, s = math.cos(a), math.sin(a)
    return np.stack([xz[:, 0] * c - xz[:, 1] * s, xz[:, 0] * s + xz[:, 1] * c], 1)


def _ring(r, n, kind):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, .002, n)
    return np.stack([r * np.cos(th), r * np.sin(th)], 1), th / (2 * np.pi), np.full(n, kind)


def _line(p0, p1, n, kind, u0, u1):
    s = np.sort(rng.random(n))[:, None]
    return p0 + (p1 - p0) * s, u0 + (u1 - u0) * s[:, 0], np.full(n, kind)


class Magic:
    def __init__(self):
        A = [_ring(R_OUT, 2800, 0), _ring(R_OUT - .055, 2600, 0), _ring(1.33, 2200, 0)]
        for i in range(16):                                              # runes on the band
            phi = 2 * np.pi * i / 16
            d = np.array([math.cos(phi), math.sin(phi)])
            tg = np.array([-math.sin(phi), math.cos(phi)])
            for sx0, sy0, sx1, sy1 in RUNES[i % len(RUNES)]:
                s = rng.random(30)[:, None]
                a = sx0 + (sx1 - sx0) * s
                b = sy0 + (sy1 - sy0) * s
                xz = (1.455 + b * .082) * d + a * .082 * tg
                A.append((xz, np.full(30, i / 16), np.full(30, 1)))
        self.A_xz = np.concatenate([a[0] for a in A])
        self.A_u = np.concatenate([a[1] for a in A])
        self.A_k = np.concatenate([a[2] for a in A]).astype(int)

        B = [_ring(R_IN, 1300, 2)]
        v = [np.array([R_IN * math.cos(-np.pi / 2 + 2 * np.pi * k / 5),
                       R_IN * math.sin(-np.pi / 2 + 2 * np.pi * k / 5)]) for k in range(5)]
        order = [0, 2, 4, 1, 3, 0]
        for j in range(5):                                               # pentagram
            B.append(_line(v[order[j]], v[order[j + 1]], 420, 3, j / 5, (j + 1) / 5))
        self.B_xz = np.concatenate([b[0] for b in B])
        self.B_u = np.concatenate([b[1] for b in B])
        self.B_k = np.concatenate([b[2] for b in B]).astype(int)
        self.A_ph, self.B_ph = rng.random(len(self.A_u)), rng.random(len(self.B_u))

        # glowing floor dots
        n = 2600
        self.G_r = np.sqrt(rng.uniform(1.0, R_OUT ** 2, n))
        self.G_th = rng.uniform(0, 2 * np.pi, n)
        self.G_xz = np.stack([self.G_r * np.cos(self.G_th), self.G_r * np.sin(self.G_th)], 1)
        n = 4800
        self.V_r = np.sqrt(rng.uniform(.9, (R_OUT + .05) ** 2, n))
        a = rng.uniform(0, 2 * np.pi, n)
        self.V_xz = np.stack([self.V_r * np.cos(a), self.V_r * np.sin(a)], 1)

    @staticmethod
    def _colour(kind, u, ph, t, f, pulse, charge):
        m = .5 + .5 * np.sin(2 * np.pi * (u * KIND_FREQ[kind] + t * KIND_SPD[kind] + ph))
        col = KIND_C0[kind] * (1 - m[:, None]) + KIND_C1[kind] * m[:, None]
        bright = .78 + .22 * np.sin(2 * np.pi * (t * .7 + u * 5))
        head = (t * .2) % 1                                              # a comet running round
        d = ((u - head + .5) % 1) - .5
        boost = np.exp(-(d / .025) ** 2)
        if f < 1:                                                        # bright drawing tip
            boost = boost + 2.2 * np.exp(-((u - f) / .02) ** 2)
        k = 1 + .3 * pulse + .15 * charge
        return col * (bright * k)[:, None] + (boost * 110 + pulse * 20)[:, None]

    def points(self, t, f, pulse, charge):
        out = []
        mv = self.V_r <= f * (R_OUT + .05)                              # dark floor spreads outwards
        v = (.7 + .3 * np.sin(self.V_r[mv] * 5 - t * 2))[:, None] * (1 + .8 * pulse)
        xz = self.V_xz[mv]
        out.append((np.stack([xz[:, 0], np.full(len(xz), BASE_Y + .001), xz[:, 1]], 1),
                    np.array((48, 22, 105.)) * v, GROUND_BIAS - .13))
        for xz0, u, kind, ph, spin in ((self.A_xz, self.A_u, self.A_k, self.A_ph, .35),
                                        (self.B_xz, self.B_u, self.B_k, self.B_ph, -.5)):
            m = u <= f
            xz = rot2(xz0[m], spin * t)
            pos = np.stack([xz[:, 0], np.full(len(xz), BASE_Y + .006), xz[:, 1]], 1)
            out.append((pos, np.clip(self._colour(kind[m], u[m], ph[m], t, f, pulse, charge), 0, 255), GROUND_BIAS))

        # glowing floor: ripples travelling outwards
        wave = .5 + .5 * np.sin(self.G_r * 7 - t * 2.4 + self.G_th * 2)
        m = (wave > .45) & (self.G_r <= f * R_OUT)
        mix = np.clip((self.G_r[m] - 1.05) / .6, 0, 1)[:, None]
        col = (VIOLET * (1 - mix) + CYAN * mix) * ((.25 + .6 * wave[m]) * (1 + pulse * 1.3 + charge * .6))[:, None]
        xz = self.G_xz[m]
        out.append((np.stack([xz[:, 0], np.full(len(xz), BASE_Y + .002), xz[:, 1]], 1), np.clip(col, 0, 255), GROUND_BIAS))
        return out


class Wisps:
    """Glowing sparks that spiral up around the tree."""
    N, TRAIL = 240, 3

    def __init__(self):
        n = self.N
        self.s0, self.spd = rng.random(n), rng.uniform(.06, .11, n)
        self.a0, self.rot = rng.uniform(0, 2 * np.pi, n), rng.uniform(.8, 1.6, n)
        self.off, self.hue = rng.random(n), rng.integers(0, 5, n)

    def points(self, t, intensity):
        k = int(self.N * np.clip(intensity, 0, 1))
        if k < 2:
            return []
        P, C = [], []
        for j in range(self.TRAIL):
            s = (self.s0[:k] + self.spd[:k] * t - j * .012) % 1
            r = tree_radius(s * .97) + .10 + .38 * (1 - s) * self.off[:k]
            ang = self.a0[:k] + self.rot[:k] * t + s * 7
            P.append(np.stack([r * np.cos(ang), BASE_Y + s * TREE_H * 1.02, r * np.sin(ang)], 1))
            C.append(PALETTE[self.hue[:k]] * ((np.sin(np.pi * s) ** .8) * (1 - j * .28))[:, None])
        return [(np.concatenate(P), np.clip(np.concatenate(C), 0, 255))]


def build_lights(n=64):
    h = np.sort(rng.uniform(.07, .86, n))
    a = rng.uniform(0, 2 * np.pi, n)
    r = tree_radius(h) + .012
    c = np.stack([r * np.cos(a), BASE_Y + h * TREE_H - .02, r * np.sin(a)], 1)
    pts = (c[:, None, :] + unit_sphere(n * 12).reshape(n, 12, 3) * .032).reshape(-1, 3)
    cols = np.array([(255, 70, 70), (255, 225, 90), (90, 200, 255), (110, 255, 140), (255, 120, 220)], float)
    return {"pos": pts, "owner": np.repeat(np.arange(n), 12), "col": cols[np.arange(n) % 5],
            "t0": 4.6 + h * 2.0, "spd": rng.uniform(1.6, 4.2, n), "ph": rng.uniform(0, 6.28, n)}


# ----------------------------------------------------------- the whole show --
STAR_C = np.array([0, BASE_Y + TREE_H + .13, 0.])


class Show:
    def __init__(self):
        self.scene = build_scene()
        self.santa = build_santa()
        self.magic = Magic()
        self.wisps = Wisps()
        self.lights = build_lights()
        self.poof_dir = unit_sphere(140)
        self.poof_spd = rng.uniform(.4, 1.3, 140)
        self.spark_ph = rng.random(70)
        self.spark_j = rng.normal(size=(70, 3)) * .08
        self.spark_c = rng.integers(0, 5, 70)
        self.halo = unit_sphere(40) * rng.uniform(.12, .3, (40, 1))

    @staticmethod
    def _dyn(pos, col, frame, floor=.85, fixed=False, bias=0.0):
        n = len(pos)
        return pos, col, (np.arange(n) * 7 + frame // 3) % 10, fixed, floor, bias

    def hand(self, alpha):
        return santa_world(rot_z(np.array([[0, -.37, 0.]]), alpha) + SHOULDER)[0]

    def sets(self, t, ctl, frame):
        """List of (positions, colours, glyph ids, fixed-to-camera?, shade floor)."""
        out = []
        sc = self.scene
        vis = np.nonzero(sc.t0 <= t)[0]
        out.append((sc.pos[vis], sc.col[vis], vis % 10, False, 0.0, 0.0))

        # fairy lights (blinking) and star glow
        L = self.lights
        on = (L["t0"] <= t)[L["owner"]]
        blink = (.3 + .7 * (.5 + .5 * np.sin(t * L["spd"] + L["ph"]))) ** 1.5
        col = L["col"][L["owner"]] * blink[L["owner"], None] * 1.15
        out.append(self._dyn(L["pos"][on], np.clip(col[on], 0, 255), frame))
        if t >= 4.3:
            fl = .35 + .65 * rng.random(len(self.halo))
            out.append(self._dyn(STAR_C + self.halo, np.array(GOLD) * fl[:, None] * 1.1 + 20, frame))

        # magic circle
        f, pulse, charge = ctl["reveal"], ctl["pulse"], ctl["charge"]
        if f > 0:
            for pos, col, bias in self.magic.points(t, f, pulse, charge):
                out.append(self._dyn(pos, col, frame, .8, False, bias))
        w = np.clip((t - T_CIRCLE - .6) / 1.0, 0, 1) * (.35 + .65 * pulse)
        for pos, col in self.wisps.points(t, w):
            out.append(self._dyn(pos, col, frame, .9))

        # spell impact: ground shockwave, two rings climbing the tree, star burst
        tau = t - ctl["impact"]
        if 0 <= tau < 1.7:
            fade = 1 - tau / 1.7
            n = 700
            th = rng.uniform(0, 2 * np.pi, n)
            r = .25 + 1.75 * (tau / 1.7) ** .8 + rng.uniform(-.03, .03, n)
            pos = np.stack([r * np.cos(th), np.full(n, BASE_Y + .012), r * np.sin(th)], 1)
            out.append(self._dyn(pos, np.tile(WHITE * .6 + GOLDV * .4, (n, 1)) * fade * 1.2, frame, .95, False, GROUND_BIAS))
        for lag, colr in ((.05, CYAN * .5 + WHITE * .5), (.28, VIOLET)):
            tr = (tau - lag) / 1.5
            if 0 <= tr < 1:
                n = 420
                th = rng.uniform(0, 2 * np.pi, n)
                r = tree_radius(min(tr, .97)) + .14
                pos = np.stack([r * np.cos(th), np.full(n, BASE_Y + tr * TREE_H), r * np.sin(th)], 1)
                out.append(self._dyn(pos, np.tile(colr, (n, 1)) * (1 - tr) ** .5 * 1.1, frame, .95))
        if .9 <= tau < 2.0:
            u = (tau - .9) / 1.1
            pos = STAR_C + unit_sphere(70) * (.12 + .55 * u)
            col = np.tile(GOLDV * .6 + WHITE * .4, (70, 1)) * (1 - u)
            out.append(self._dyn(pos, col, frame, .95))

        # ---- Santa (fixed to the camera, does not spin) ----
        sa = self.santa
        vis = np.nonzero(sa.t0 <= t)[0]
        out.append((sa.pos[vis], sa.col[vis], vis % 10, True, 0.0, 0.0))

        pose = ctl["pose"]
        if t >= T_SANTA + .7:
            alpha = (1 - pose) * (2.35 + .28 * math.sin(7.5 * t)) + pose * (1.72 + .05 * math.sin(26 * t))
            arm = santa_world(rot_z(ARM_PTS, alpha) + SHOULDER)
            out.append((arm, ARM_COL, np.arange(len(arm)) % 10, True, 0.0, 0.0))
            if pose > .05:                                   # sparks flying from his hand to the circle
                hand = self.hand(alpha)
                target = np.array([0, BASE_Y + .05, 0.])
                u = (self.spark_ph + t * 1.6) % 1
                pos = hand + (target - hand) * u[:, None] + self.spark_j * (1 - u)[:, None]
                pos[:, 1] += .8 * np.sin(np.pi * u)
                col = PALETTE[self.spark_c] * (pose * np.sin(np.pi * u) ** .6)[:, None] * 1.2
                out.append(self._dyn(pos, np.clip(col, 0, 255), frame, .95, True))

        tp = t - T_SANTA                                      # magical "poof" when he appears
        if 0 <= tp < 1.4:
            pos = SANTA_POS + (0, .6 * SANTA_S, 0) + self.poof_dir * (self.poof_spd * tp * (1 - .25 * tp))[:, None]
            col = PALETTE[rng.integers(0, 5, 140)] * (1 - tp / 1.4)
            out.append(self._dyn(pos, col, frame, .95, True))
        return out


# ----------------------------------------------------------- rendering ------
def project(pos, angle):
    """Rotate around the vertical axis, tilt the camera, apply perspective."""
    p = rot_y(pos, angle)
    c, s = math.cos(TILT), math.sin(TILT)
    y = p[:, 1] * c - p[:, 2] * s
    z = p[:, 1] * s + p[:, 2] * c
    k = FOCAL / (CAM_DIST - z)
    return W / 2 + p[:, 0] * k, H / 2 - y * k, z


# The screen is a grid of 5x7-pixel character cells. Points are depth-sorted
# into that grid (nearest point wins a cell), then every cell is drawn as an
# opaque character: bright strokes on a darker background of the same color.
CW, CH = 5, 7
COLS, ROWS = W // CW, H // CH            # 161 x 115 cells for 805 x 805 px
GLYPH_ROWS = {
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "#": [".#.#.", ".#.#.", "#####", ".#.#.", "#####", ".#.#.", ".#.#."],
    "$": ["..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."],
    "%": ["##..#", "##..#", "...#.", "..#..", ".#...", "#..##", "#..##"],
    "&": [".##..", "#..#.", "#.#..", ".#...", "#.#.#", "#..#.", ".##.#"],
    "*": [".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."],
    "+": [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
    "=": [".....", ".....", "#####", ".....", "#####", ".....", "....."],
    "@": [".###.", "#...#", "#.###", "#.#.#", "#.###", "#....", ".###."],
}
GL = np.array([[[c == "#" for c in row] for row in GLYPH_ROWS[ch]] for ch in "01#$%&*+=@"])
GL = np.concatenate([GL, np.zeros((1, CH, CW), bool)])      # last entry = empty cell (index -1)
NSNOW = 380
NSTARS = 150


def make_sky():
    return {"x": rng.integers(0, W, NSTARS), "y": rng.integers(0, H, NSTARS),
            "ph": rng.uniform(0, 6.28, NSTARS), "rate": rng.uniform(.8, 3.0, NSTARS),
            "big": rng.random(NSTARS) < .25}


def render(sets, snow, sky, t, angle):
    """Return an H x W x 3 uint8 image of the scene at time t."""
    X, Y, Z, C, G, F, B = [], [], [], [], [], [], []
    for pos, col, gid, fixed, floor, bias in sets:
        x, y, z = project(np.asarray(pos, float).reshape(-1, 3), 0.0 if fixed else angle)
        X.append(x); Y.append(y); Z.append(z); C.append(col); G.append(gid)
        F.append(np.full(len(pos), floor, np.float32)); B.append(np.full(len(pos), bias, np.float32))
    if not X:                                                # nothing visible yet
        X, Y, Z, C, G, F, B = [np.zeros(0)], [np.zeros(0)], [np.zeros(0)], [np.zeros((0, 3))], \
            [np.zeros(0, np.int64)], [np.zeros(0, np.float32)], [np.zeros(0, np.float32)]
    x, y, z = np.concatenate(X), np.concatenate(Y), np.concatenate(Z)
    col, gid_p, floor = np.concatenate(C), np.concatenate(G), np.concatenate(F)

    order = np.argsort((z + np.concatenate(B)).astype(np.float32))     # far -> near
    x, y, z, col, gid_p, floor = x[order], y[order], z[order], col[order], gid_p[order], floor[order]
    cx, cy = (x // CW).astype(np.int32), (y // CH).astype(np.int32)
    ok = (cx >= 0) & (cx < COLS) & (cy >= 0) & (cy < ROWS)
    z, col, gid_p, floor, cell = z[ok], col[ok], gid_p[ok], floor[ok], (cy * COLS + cx)[ok]

    shade = np.maximum(np.clip(0.45 + 0.55 * (z + 2.2) / 4.4, 0.45, 1.0), floor)
    gid = np.full(ROWS * COLS, -1, np.int8)
    pix = np.zeros((ROWS * COLS, 3), np.uint8)
    gid[cell] = gid_p.astype(np.int8)                        # nearest (last) point wins the cell
    pix[cell] = np.clip(col * shade[:, None], 0, 255).astype(np.uint8)

    # expand cells -> pixels: strokes at full brightness, background darker
    mask = GL[gid.reshape(ROWS, COLS)].transpose(0, 2, 1, 3).reshape(H, W)
    px = np.repeat(np.repeat(pix.reshape(ROWS, COLS, 3), CH, 0), CW, 1)
    mul = np.where(mask, 256, 97).astype(np.uint16)
    img = ((px.astype(np.uint16) * mul[..., None]) >> 8).astype(np.uint8)

    # twinkling night sky, only on empty (black) pixels
    tw = .5 + .5 * np.sin(t * sky["rate"] + sky["ph"])
    for dx, dy, sel in ((0, 0, slice(None)), (1, 0, sky["big"]), (0, 1, sky["big"])):
        sx, sy = sky["x"][sel] + dx, sky["y"][sel] + dy
        b = (55 + 150 * tw[sel]).astype(np.uint8)
        m = (sx < W) & (sy < H)
        m &= img[sy.clip(0, H - 1), sx.clip(0, W - 1)].sum(axis=1) == 0
        img[sy[m], sx[m]] = np.stack([b[m] * .85, b[m] * .92, b[m]], 1).astype(np.uint8)

    # snow: small white dots drawn on top
    sx, sy, sz = project(snow, angle)
    sx, sy = sx.astype(np.int32), sy.astype(np.int32)
    v = (255 * np.clip(0.5 + 0.5 * (sz + 2.2) / 4.4, 0.5, 1.0)).astype(np.uint8)
    for dx in (0, 1):
        for dy in (0, 1):
            m = (sx + dx >= 0) & (sx + dx < W) & (sy + dy >= 0) & (sy + dy < H)
            img[(sy + dy)[m], (sx + dx)[m]] = v[m, None]
    return img


# ------------------------------------------------------------------ audio ---
SR = 44100


def _t(d):
    return np.arange(int(d * SR)) / SR


def hz(name, octave):
    semis = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[name]
    return 440.0 * 2 ** ((semis - 9 + 12 * (octave - 4)) / 12)


CELESTA = [(1, 1, .5), (2, .38, .28), (3, .14, .14), (4.01, .1, .09), (5.97, .04, .05)]
BELL = [(1, 1, 1.3), (2.0, .45, .8), (2.756, .35, .7), (5.404, .22, .35), (8.933, .12, .2)]
PLUCK = [(1, 1, .3), (2, .45, .14), (3, .12, .07)]


def tone(f, dur, parts, attack=.003, tau_scale=1.0):
    t = _t(dur)
    out = np.zeros_like(t)
    for ratio, amp, tau in parts:
        if f * ratio < SR * .45:
            out += amp * np.sin(2 * np.pi * f * ratio * t) * np.exp(-t / (tau * tau_scale))
    return out * np.minimum(1.0, t / attack)


def add_to(buf, x, at, gain=1.0, wrap=False):
    i = int(at * SR)
    if i >= len(buf):
        return
    end = min(len(buf), i + len(x))
    buf[i:end] += x[:end - i] * gain
    if wrap and i + len(x) > len(buf):
        rest = x[end - i:]
        buf[:len(rest)] += rest * gain


def sleigh(seed, dur=.16):
    r = np.random.default_rng(seed)
    t = _t(dur)
    n = np.diff(np.diff(r.normal(size=len(t)), prepend=0), prepend=0)         # crude high-pass
    out = n * np.exp(-t / .035) * .3
    for f in (2490, 3130, 4310, 5620, 6890):
        out += .22 * np.sin(2 * np.pi * f * t + r.uniform(0, 6.28)) * np.exp(-t / .05)
    return out * np.minimum(1, t / .002)


def make_music():
    """Music-box 'Jingle Bells' (public domain) with a gentle bass and sleigh bells; loops seamlessly."""
    beat = 60 / 126
    A = [("E", 1), ("E", 1), ("E", 2), ("E", 1), ("E", 1), ("E", 2), ("E", 1), ("G", 1), ("C", 1.5), ("D", .5), ("E", 4)]
    B = [("F", 1), ("F", 1), ("F", 1.5), ("F", .5), ("F", 1), ("E", 1), ("E", 1), ("E", .5), ("E", .5),
         ("E", 1), ("D", 1), ("D", 1), ("E", 1), ("D", 2), ("G", 2)]
    C = [("F", 1), ("F", 1), ("F", 1.5), ("F", .5), ("F", 1), ("E", 1), ("E", 1), ("E", .5), ("E", .5),
         ("G", 1), ("G", 1), ("F", 1), ("D", 1), ("C", 4)]
    melody = A + B + A + C
    total = 64 * beat
    buf = np.zeros(int(total * SR))
    pos = 0.0
    for name, beats in melody:
        add_to(buf, tone(hz(name, 5), min(beats * beat + 1.0, 1.8), CELESTA), pos, .85, wrap=True)
        pos += beats * beat
    chords = {"C": ("C", "E", "G"), "F": ("F", "A", "C"), "G": ("G", "B", "D")}
    prog = "CCCCFFCG" + "CCCCFFGC"
    for bar, ch in enumerate(prog):
        root, third, fifth = chords[ch]
        for b in range(4):
            at = (bar * 4 + b) * beat
            if b % 2 == 0:
                add_to(buf, tone(hz(root if b == 0 else fifth, 3), .6, PLUCK), at, .5, wrap=True)
            else:
                for nm in (third, fifth):
                    add_to(buf, tone(hz(nm, 4), .5, PLUCK), at, .13, wrap=True)
    for i in range(128):
        g = .11 * (1.0 if i % 2 == 0 else .5) * (1.3 if i % 4 == 0 else 1.0)
        add_to(buf, sleigh(i % 4), i * beat / 2, g, wrap=True)
    return buf


def _syllable(fa, fb, d, with_h=True):
    """One 'Ho' - additive vowel synthesis with an /o/ formant envelope."""
    n = int(d * SR)
    t = np.arange(n) / SR
    u = t / d
    f0 = (fa + (fb - fa) * u ** 1.2) * (1 + .012 * np.sin(2 * np.pi * 5.5 * t)) * (1 + .10 * np.exp(-t / .035))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    sh = 1 - .15 * u
    formants = [(500, 90, 1.0), (850, 110, .8), (2400, 250, .25), (3300, 300, .12)]
    out = np.zeros(n)
    for h in range(1, int(4500 / f0.min()) + 1):
        fh = h * f0
        amp = .04 + sum(g * np.exp(-.5 * ((fh - fc * sh) / bw) ** 2) for fc, bw, g in formants)
        out += amp / h ** .35 * np.sin(h * phase)
    env = np.minimum(1, t / .025) * np.minimum(1, (d - t) / .09) * (1 + .4 * np.exp(-t / .08))
    out *= env
    out /= np.abs(out).max()
    if with_h:                                                  # breathy "h"
        noise = np.diff(np.random.default_rng(3).normal(size=n), prepend=0)
        out += noise * np.exp(-t / .03) * .12
    return out


def sfx_ho():
    parts = []
    for fa, fb, d, g in ((124, 100, .30, .8), (120, 93, .30, .85), (112, 68, .55, 1.0)):
        parts += [_syllable(fa, fb, d) * g, np.zeros(int(.09 * SR))]
    return np.concatenate(parts)


def sfx_poof():
    t = _t(1.1)
    noise = np.convolve(np.random.default_rng(5).normal(size=len(t)), np.ones(30) / 30, "same")
    out = noise * np.exp(-t / .12) * np.minimum(1, t / .004) * 2.0
    ph = 2 * np.pi * np.cumsum(500 * 4 ** np.clip(t / .5, 0, 1)) / SR
    out += .25 * np.sin(ph) * np.exp(-t / .35)
    for i, f in enumerate((1568, 2093, 2637, 3136)):
        add_to(out, tone(f, .8, BELL), .12 + .07 * i, .22)
    return out


def sfx_pop(f):
    t = _t(.9)
    ph = 2 * np.pi * np.cumsum(180 + 600 * np.exp(-t / .02)) / SR
    out = np.sin(ph) * np.exp(-t / .05) * .7
    out += np.diff(np.random.default_rng(1).normal(size=len(t)), prepend=0) * np.exp(-t / .008) * .15
    out += tone(f, .9, BELL) * .35
    return out


def sfx_grow():
    d = 3.6
    t = _t(d)
    out = .13 * np.sin(2 * np.pi * np.cumsum(200 * 9 ** (t / d)) / SR) * (t / d) ** 1.5
    semis = [s + 12 * o for o in (0, 1, 2) for s in (0, 2, 4, 7, 9)]
    for i, s in enumerate(semis):
        add_to(out, tone(261.63 * 2 ** (s / 12), 1.0, BELL, tau_scale=.55), .1 + i * .2, .16 + .1 * i / len(semis))
    return out


def sfx_star():
    out = np.zeros(int(2.4 * SR))
    for f, g in ((2093, .6), (3136, .4), (2637, .3), (1046.5, .35)):
        add_to(out, tone(f, 2.4, BELL), 0, g)
    return out


def sfx_twinkle():
    r = np.random.default_rng(11)
    out = np.zeros(int(2.6 * SR))
    scale = [1046.5, 1174.7, 1318.5, 1568, 1760, 2093, 2349, 2637, 3136]
    for at in np.sort(r.uniform(0, 1.9, 18)):
        add_to(out, tone(r.choice(scale), .7, BELL, tau_scale=.45), at, r.uniform(.12, .24))
    return out


def sfx_cast(root=523.25):
    """Charge-up whoosh (CHARGE seconds) that ends in a bright magical impact."""
    n = int((CHARGE + 2.2) * SR)
    t = np.arange(n) / SR
    r = np.clip(t / CHARGE, 0, 1)
    out = np.zeros(n)
    amp = np.where(t < CHARGE, r ** 2, np.exp(-(t - CHARGE) * 3.5))
    ph = 2 * np.pi * np.cumsum(70 * (1 + 2.2 * r ** 2)) / SR
    out += (.5 * np.sin(ph) + .2 * np.sin(2 * ph)) * amp                      # sub swell
    ph = 2 * np.pi * np.cumsum(500 * 6 ** r) / SR
    amp = np.where(t < CHARGE, r ** 1.5, np.exp(-(t - CHARGE) * 9)) * .22
    out += amp * (np.sin(ph) + .5 * np.sin(1.5 * ph)) * (.7 + .3 * np.sin(2 * np.pi * 14 * t))   # shimmer
    noise = np.random.default_rng(9).normal(size=n)
    dark, light = np.convolve(noise, np.ones(200) / 200, "same"), np.convolve(noise, np.ones(6) / 6, "same")
    amp = np.where(t < CHARGE, r ** 2, np.exp(-(t - CHARGE) * 8)) * .55
    out += (dark * 6 * (1 - r ** 1.5) + light * r ** 1.5) * amp                     # whoosh
    for k in (1, 1.25, 1.5, 2):                                                   # impact chord
        add_to(out, tone(root * k, 2.2, BELL), CHARGE, .26)
    for i in range(10):                                                           # falling sparkles
        f = root * 2 * 2 ** (([0, 2, 4, 7, 9][i % 5] - 12 * (i // 5)) / 12)
        add_to(out, tone(f, .9, BELL, tau_scale=.6), CHARGE + .05 + i * .07, .2 * (1 - i / 14))
    dt = np.clip(t - CHARGE, 0, 9)
    ph = 2 * np.pi * np.cumsum(90 * np.exp(-dt / .12) + 40) / SR
    out += .5 * np.sin(ph) * np.exp(-dt / .15) * (t >= CHARGE)                     # thump
    return out


def _to_sound(pg, x, peak):
    x = np.asarray(x, float)
    x = x / max(np.abs(x).max(), 1e-9) * peak
    fade = int(.02 * SR)
    x[-fade:] *= np.linspace(1, 0, fade)
    right = np.roll(x, 17) * .97                      # tiny delay = a little stereo width
    st = (np.stack([x, right], 1) * 32767).astype(np.int16)
    return pg.mixer.Sound(buffer=st.tobytes())


class Audio:
    VOL = {"music": .32, "ho": .9, "cast_a": .8, "cast_b": .8, "grow": .6, "star": .6,
           "twinkle": .55, "poof": .75, **{f"pop{i}": .7 for i in range(6)}}

    def __init__(self):
        self.ok, self.muted, self.snd = False, False, {}
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            try:
                pygame.mixer.init(SR, -16, 2, 512, allowedchanges=0)
            except TypeError:
                pygame.mixer.init(SR, -16, 2, 512)
            if pygame.mixer.get_init() != (SR, -16, 2):
                raise RuntimeError("mixer format %s not supported" % (pygame.mixer.get_init(),))
            pygame.mixer.set_num_channels(24)
            self.pg, self.ok = pygame, True
        except Exception as e:                       # no pygame / no sound device -> silent mode
            print("[audio] disabled:", e)

    def build(self):
        if not self.ok:
            return
        print("Preparing sound ...")
        pg = self.pg
        mk = {"music": (make_music, .85), "ho": (sfx_ho, .95), "cast_a": (lambda: sfx_cast(523.25), .95),
              "cast_b": (lambda: sfx_cast(392.0), .95), "grow": (sfx_grow, .9), "star": (sfx_star, .9),
              "twinkle": (sfx_twinkle, .8), "poof": (sfx_poof, .9)}
        for i, f in enumerate((523.25, 659.25, 783.99, 1046.5, 1318.5, 1568)):
            mk[f"pop{i}"] = ((lambda f=f: sfx_pop(f)), .85)
        for name, (fn, peak) in mk.items():
            s = _to_sound(pg, fn(), peak)
            s.set_volume(self.VOL[name])
            self.snd[name] = s

    def play(self, name):
        if self.ok and name in self.snd:
            if name == "music":
                self.snd[name].play(loops=-1, fade_ms=3000)
            else:
                self.snd[name].play()

    def stop_all(self):
        if self.ok:
            self.pg.mixer.stop()

    def pause(self, flag):
        if self.ok:
            (self.pg.mixer.pause if flag else self.pg.mixer.unpause)()

    def toggle_mute(self):
        self.muted = not self.muted
        for name, s in self.snd.items():
            s.set_volume(0 if self.muted else self.VOL[name])
        return self.muted

    def fadeout(self, ms):
        if self.ok:
            self.pg.mixer.fadeout(ms)

    def quit(self):
        if self.ok:
            self.pg.mixer.quit()


# ------------------------------------------------------------------- main ---
EVENTS = [(0.35, "grow"), (4.15, "star"), (4.55, "twinkle")] + \
         [(5.4 + d, f"pop{i}") for i, d in enumerate((0, .25, .5, .75, 1.0, 1.25))] + \
         [(T_SANTA, "poof"), (T_VOICE, "ho")]


def hexcol(rgb, a):
    return "#%02x%02x%02x" % tuple(int(c * a) for c in rgb)


def main():
    import tkinter as tk

    audio = Audio()
    audio.build()
    show = Show()
    sky = make_sky()
    snow = np.stack([rng.uniform(-3, 3, NSNOW), rng.uniform(BASE_Y, 2.4, NSNOW),
                     rng.uniform(-3, 3, NSNOW)], 1)
    fall, phase = rng.uniform(.25, .7, NSNOW), rng.uniform(0, 6.28, NSNOW)

    root = tk.Tk()
    root.title("Christmas Tree")
    root.resizable(False, False)
    canvas = tk.Canvas(root, width=W, height=H, bg="black", highlightthickness=0)
    canvas.pack()
    photo = tk.PhotoImage(width=W, height=H)
    canvas.create_image(0, 0, image=photo, anchor="nw")

    # Santa's speech bubble, placed above his hat
    hx, hy, _ = project(santa_world(np.array([[0, 1.25, 0.]])), 0.0)
    bx, by = max(int(hx[0]), 95), int(hy[0]) - 62
    bub = [canvas.create_polygon(bx - 6, by + 20, bx + 12, by + 20, bx + 14, by + 48, fill="#fff3dc", outline="", state="hidden"),
           canvas.create_rectangle(bx - 85, by - 22, bx + 85, by + 22, fill="#fff3dc", outline="#ffd24a", width=3, state="hidden"),
           canvas.create_text(bx, by, text="HO HO HO!", fill="#c4151c", font=("Arial", 19, "bold"), state="hidden")]
    title = canvas.create_text(W // 2, 38, text="* MERRY CHRISTMAS *", fill="#000000",
                               font=("Georgia", 27, "bold italic"))
    canvas.create_text(W // 2, H - 12, fill="#5a5a5a", font=("Arial", 9),
                       text="SPACE pause    R replay    C cast spell    M mute    L loop on/off    ESC quit")

    st = {"loop": True}

    def reset():
        audio.stop_all()
        st.update(t=0.0, angle=0.0, paused=False, last=time.time(), ev=0, frame=0,
                  next_impact=T_FIRST_CAST, started=False, impact=-99.0, voice_at=None, bubble_until=-1.0,
                  music=False, fading=False,
                  ctl={"reveal": 0.0, "charge": 0.0, "pulse": 0.0, "impact": -99.0, "pose": 0.0})
        for b in bub:
            canvas.itemconfigure(b, state="hidden")
    reset()

    def quit_():
        audio.quit()
        root.destroy()

    def key(e):
        k = e.keysym.lower()
        if k == "escape":
            quit_()
        elif k == "space":
            st["paused"] = not st["paused"]
            audio.pause(st["paused"])
        elif k == "r":
            reset()
        elif k == "m":
            audio.toggle_mute()
        elif k == "l":
            st["loop"] = not st["loop"]
        elif k == "c" and st["t"] > T_FIRST_CAST + .5 and st["next_impact"] - st["t"] > CHARGE + .3:
            st["next_impact"], st["started"] = st["t"] + CHARGE, False

    root.bind("<Key>", key)
    root.protocol("WM_DELETE_WINDOW", quit_)

    def director(t):
        """Fire sound events and spell casts; return what the renderer needs."""
        while st["ev"] < len(EVENTS) and EVENTS[st["ev"]][0] <= t:
            name = EVENTS[st["ev"]][1]
            audio.play(name)
            if name == "ho":
                st["bubble_until"] = t + 1.7
            st["ev"] += 1
        ni = st["next_impact"]
        if not st["started"] and t >= ni - CHARGE:
            audio.play("cast_a" if int(round((ni - T_FIRST_CAST) / CAST_EVERY)) % 2 == 0 else "cast_b")
            st["started"] = True
        if t >= ni:                                         # impact!
            st["impact"], st["voice_at"] = ni, ni + .45
            st["next_impact"], st["started"] = ni + CAST_EVERY, False
            if not st["music"]:
                audio.play("music")
                st["music"] = True
        if st["voice_at"] is not None and t >= st["voice_at"]:
            audio.play("ho")
            st["bubble_until"] = t + 1.7
            st["voice_at"] = None
        ni = st["next_impact"]
        charge = (t - (ni - CHARGE)) / CHARGE if ni - CHARGE <= t < ni else 0.0
        pulse = float(np.clip(1 - (t - st["impact"]) / 1.6, 0, 1))
        hold = float(np.clip(1 - (t - st["impact"]) / 1.0, 0, 1))
        return {"reveal": float(np.clip((t - T_CIRCLE) / CHARGE, 0, 1)), "charge": charge, "pulse": pulse,
                "impact": st["impact"], "pose": max(charge, hold)}

    def frame():
        start = time.time()
        dt, st["last"] = min(start - st["last"], .1), start
        if st["paused"]:
            dt = 0.0
        st["t"] += dt
        st["angle"] += dt * 0.5
        if st["loop"] and st["t"] >= LOOP_AT:                 # end of the cycle -> start over
            loop_angle = st["angle"]
            reset()
            st["angle"] = loop_angle
            st["last"] = time.time()
        st["frame"] += 1
        t = st["t"]

        snow[:, 1] -= fall * dt
        snow[:, 0] += np.sin(t * 1.3 + phase) * .15 * dt
        gone = snow[:, 1] < BASE_Y
        snow[gone, 1] = 2.4
        snow[gone, 0] = rng.uniform(-3, 3, gone.sum())

        if not st["paused"]:
            st["ctl"] = director(t)
        img = render(show.sets(t, st["ctl"], st["frame"]), snow, sky, t, st["angle"])
        fade = 1.0
        if st["loop"] and t > LOOP_AT - FADE:                  # fade to black before restarting
            fade = max(0.0, (LOOP_AT - t) / FADE)
            if not st["fading"]:
                audio.fadeout(int(FADE * 1000))
                st["fading"] = True
        elif t < .6:
            fade = t / .6                                      # and fade in at the start
        if fade < 1.0:
            img = (img * fade).astype(np.uint8)
        photo.configure(data=b"P6 %d %d 255\n" % (W, H) + img.tobytes())

        vis = "normal" if t < st["bubble_until"] else "hidden"
        for b in bub:
            canvas.itemconfigure(b, state=vis)
        a = min(float(np.clip((t - T_FIRST_CAST) / 2.5, 0, 1)), fade)
        if a < 1 or st["frame"] % 10 == 0:
            canvas.itemconfigure(title, fill=hexcol(GOLD, a))

        root.after(max(1, int(1000 / 30 - (time.time() - start) * 1000)), frame)   # aim for 30 fps

    st["last"] = time.time()
    frame()
    root.mainloop()


if __name__ == "__main__":
    main()
