#!/usr/bin/env python3
"""
INFINITE RACER  -  realistic edition      (OpenGL via PyOpenGL + pygame)

What's inside
  * GLSL per-pixel lighting: sun + sky light, Fresnel reflections of the sky on
    paint/glass/chrome, ACES tone mapping, gamma-correct colour, atmospheric fog
  * Procedural sky: gradient, sun, drifting clouds, layered mountains
  * Procedural asphalt (wheel tracks, cracks, patches, painted lines), grass, gravel
  * High-detail lofted car bodies (sport / sedan / hatchback / SUV), spoked
    wheels with tyres, brake discs and calipers, tail lights that glow when
    braking, a detailed semi truck, concrete barriers, cones, trees, rocks,
    guard rails and street lamps
  * Car physics: engine torque curve, automatic gearbox, traction limit,
    drag, braking, steering inertia, body roll / pitch, tyre smoke, sparks
  * Synthesised race-engine audio: V8 firing pulses + exhaust resonances, intake roar,
    gear whine, rev limiter, fuel-cut upshifts, blip downshifts, backfire pops, tyre
    squeal, road/gravel rumble, wind, pass-by whoosh, crash
  * Optional: drop a real car model at  models/player_car.obj  (see README)

Controls
  Menu     Up/Down (W/S) + Enter/Space, or mouse
  Driving  A/D or Left/Right steer      W/Up throttle      S/Down brake
           P pause      M mute      ESC pause -> menu      R restart after crash

Install:  pip install pygame PyOpenGL
Run:      python car_racer.py
"""

import array
import cmath
import ctypes
import math
import os
import random
import sys
import threading
import time

import OpenGL
OpenGL.ERROR_CHECKING = False      # much faster display-list building
OpenGL.ERROR_LOGGING = False
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
WIDTH, HEIGHT = 1280, 720
ASPECT = WIDTH / HEIGHT
LANES = [-3.0, 0.0, 3.0]
ROAD_HALF = 4.5
DRAW_DIST = 270.0
SPAWN_DIST = 240.0
ZMOD = 65536.0

_s = (0.45, 0.62, 0.64)
_l = math.sqrt(sum(c * c for c in _s))
SUN_DIR = tuple(c / _l for c in _s)

# drivetrain
GEARS = [3.9, 2.6, 1.9, 1.45, 1.15, 0.95]
FINAL = 4.2
WR = 0.33
MASS = 1400.0
TMAX = 420.0

# material ids are stored in the vertex colour alpha channel
PAINT = (0.80, 0.80, 0.80, 0.00)     # body paint (colour comes from a uniform)
GLASS = (0.02, 0.025, 0.03, 0.20)
MATTE = 1.00
TIRE = (0.035, 0.035, 0.037, 0.45)
DARK = (0.02, 0.02, 0.022, 1.00)
CHROME = (0.82, 0.83, 0.86, 0.70)
GUN = (0.07, 0.07, 0.08, 0.70)
DISC = (0.30, 0.30, 0.32, 0.70)
TAIL = (1.00, 0.03, 0.02, 0.85)
HEAD = (1.00, 0.95, 0.85, 0.95)
AMBER = (1.00, 0.60, 0.08, 0.95)
PLATE = (0.90, 0.90, 0.85, 1.00)

TRAFFIC_PAINTS = [
    (0.90, 0.90, 0.92), (0.07, 0.07, 0.08), (0.55, 0.57, 0.60), (0.12, 0.25, 0.55),
    (0.50, 0.05, 0.07), (0.10, 0.32, 0.22), (0.72, 0.55, 0.15), (0.30, 0.31, 0.34),
]
PLAYER_PAINT = (0.78, 0.04, 0.05)

ASSETS = {}


# ----------------------------------------------------------------------------
# Small math helpers
# ----------------------------------------------------------------------------
def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def v_len(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_norm(a, fb=(0.0, 1.0, 0.0)):
    l = v_len(a)
    if l < 1e-12:
        return fb
    return (a[0] / l, a[1] / l, a[2] / l)


def clamp(x, a, b):
    return a if x < a else (b if x > b else x)


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def spow(x, e):
    return math.copysign(abs(x) ** e, x)


def cosspace(a, b, n):
    return [a + (b - a) * (1.0 - math.cos(math.pi * i / n)) / 2.0 for i in range(n + 1)]


def hash01(i, salt=0):
    n = (i * 374761393 + salt * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def pchip(pts):
    """Monotone cubic interpolation through (x, y) control points."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(pts)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def f(x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        lo = 0
        for i in range(n - 1):
            if xs[i] <= x <= xs[i + 1]:
                lo = i
                break
        t = (x - xs[lo]) / h[lo]
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * ys[lo] + (t3 - 2 * t2 + t) * h[lo] * m[lo] +
                (-2 * t3 + 3 * t2) * ys[lo + 1] + (t3 - t2) * h[lo] * m[lo + 1])
    return f


def plan(t, ef, er, p=2.6):
    """Plan-view width factor (1 in the middle, rounds off to 0 at both ends)."""
    if t < ef:
        s = t / ef
    elif t > 1.0 - er:
        s = (1.0 - t) / er
    else:
        return 1.0
    s = max(s, 0.0)
    base = max(0.0, 1.0 - (1.0 - s) ** p)
    return base ** (1.0 / p)


# ----------------------------------------------------------------------------
# GLSL
# ----------------------------------------------------------------------------
GLSL_COMMON = """
uniform vec3 uSunDir;
uniform float uTime;
const vec3 HORIZON = vec3(0.51, 0.64, 0.83);
const vec3 ZENITH  = vec3(0.033, 0.15, 0.60);
const vec3 SUNCOL  = vec3(1.0, 0.90, 0.75);

float hash(vec2 p) {
    p = mod(p, 512.0);
    vec3 p3 = fract(vec3(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, vec3(p3.y, p3.z, p3.x) + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
vec3 skyc(vec3 d) {
    float h = clamp(d.y, 0.0, 1.0);
    vec3 c = mix(HORIZON, ZENITH, pow(h, 0.5));
    float s = max(dot(d, uSunDir), 0.0);
    c += SUNCOL * (pow(s, 800.0) * 30.0 + pow(s, 30.0) * 0.30 + pow(s, 4.0) * 0.06);
    return c;
}
vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}
vec3 finalize(vec3 c) {
    return pow(aces(c), vec3(1.0 / 2.2));
}
"""

MAIN_VERT = """#version 120
varying vec3 vViewPos;
varying vec3 vNormalV;
varying vec4 vColor;
void main() {
    vec4 vp = gl_ModelViewMatrix * gl_Vertex;
    vViewPos = vp.xyz;
    vNormalV = gl_NormalMatrix * gl_Normal;
    vColor = gl_Color;
    gl_Position = gl_ProjectionMatrix * vp;
}
"""

MAIN_FRAG = "#version 120\n" + GLSL_COMMON + """
uniform mat3 uInvView;
uniform vec3 uCamPos;
uniform vec3 uPaint;
uniform float uSurf;
uniform float uBrake;
uniform float uZOff;
uniform vec2 uFog;
varying vec3 vViewPos;
varying vec3 vNormalV;
varying vec4 vColor;

void main() {
    vec3 n = normalize(uInvView * normalize(vNormalV));
    vec3 v = normalize(uInvView * normalize(-vViewPos));
    if (dot(n, v) < 0.0) n = -n;
    vec3 wp = uInvView * vViewPos + uCamPos;
    vec2 gp = vec2(wp.x, wp.z + uZOff);
    float dist = length(vViewPos);

    vec3 albedo = vColor.rgb;
    float m = vColor.a;
    float spec = 0.15;
    float shin = 24.0;
    float refl = 0.0;
    float f0 = 0.04;
    vec3 emit = vec3(0.0);

    if (uSurf > 0.5 && uSurf < 1.5) {
        // ---------------- asphalt ----------------
        float fade = 1.0 - smoothstep(25.0, 110.0, dist);
        float blot = vnoise(gp * vec2(0.8, 0.18));
        float blot2 = vnoise(gp * vec2(3.0, 0.7) + 17.0);
        float grain = hash(floor(gp * 60.0));
        float tracks = 0.0;
        for (int i = -1; i <= 1; i++) {
            float c = float(i) * 3.0;
            float dd = abs(abs(gp.x - c) - 0.85);
            tracks += exp(-dd * dd * 9.0);
        }
        float g = 0.20 * (0.82 + 0.35 * blot) * (0.92 + 0.16 * blot2);
        g *= 1.0 - 0.22 * tracks;
        g *= 1.0 + (grain - 0.5) * 0.45 * fade;
        float patchm = smoothstep(0.66, 0.70, vnoise(gp * vec2(0.22, 0.06) + 31.0));
        g = mix(g, g * 0.72, patchm);
        float cr = abs(vnoise(gp * vec2(1.7, 0.45) + 5.0) - 0.5);
        float crack = (1.0 - smoothstep(0.0, 0.015, cr)) * step(0.62, vnoise(gp * 0.07 + 9.0)) * fade;
        g *= 1.0 - 0.45 * crack;
        albedo = vec3(g * 1.02, g, g * 1.05);
        // painted lines (anti-aliased)
        float fw = fwidth(gp.x) + 0.0005;
        float fwz = fwidth(gp.y) + 0.0005;
        float edge = 1.0 - smoothstep(0.07, 0.07 + fw, abs(abs(gp.x) - 4.2));
        float mz = mod(gp.y, 8.0);
        float dashv = clamp((3.6 - mz) / fwz + 0.5, 0.0, 1.0) * clamp(mz / fwz + 0.5, 0.0, 1.0);
        float midl = (1.0 - smoothstep(0.075, 0.075 + fw, abs(abs(gp.x) - 1.5))) * dashv;
        float linev = max(edge, midl) * (0.80 + 0.20 * hash(floor(gp * 25.0)));
        linev *= step(abs(gp.x), 4.45);
        albedo = mix(albedo, vec3(0.80, 0.80, 0.76), linev * 0.92);
        spec = 0.35; shin = 60.0; refl = 0.45; f0 = 0.03;
    } else if (uSurf > 1.5 && uSurf < 2.5) {
        // ---------------- grass ----------------
        float fade = 1.0 - smoothstep(20.0, 90.0, dist);
        float n1 = vnoise(gp * 0.12);
        float n2 = vnoise(gp * 1.1 + 3.0);
        float n3 = hash(floor(gp * 14.0));
        vec3 gc = mix(vec3(0.13, 0.26, 0.07), vec3(0.28, 0.40, 0.12), n1);
        gc *= 0.80 + 0.40 * n2;
        gc *= 1.0 + (n3 - 0.5) * 0.35 * fade;
        albedo = gc; spec = 0.03; shin = 8.0;
    } else if (uSurf > 2.5) {
        // ---------------- gravel shoulder ----------------
        float fade = 1.0 - smoothstep(20.0, 80.0, dist);
        float gr = hash(floor(gp * 40.0));
        albedo = vec3(0.42, 0.39, 0.33) * (0.80 + 0.35 * vnoise(gp * 2.0)) * (1.0 + (gr - 0.5) * 0.5 * fade);
        spec = 0.05; shin = 10.0;
    } else {
        if (m < 0.1) {            // car paint (clear coat)
            albedo = uPaint; spec = 1.0; shin = 140.0; refl = 1.0; f0 = 0.045;
        } else if (m < 0.35) {    // glass
            albedo = vec3(0.01, 0.012, 0.015); spec = 1.0; shin = 220.0; refl = 1.0; f0 = 0.07;
        } else if (m < 0.6) {     // rubber / plastic
            spec = 0.12; shin = 14.0;
        } else if (m < 0.8) {     // metal / chrome
            spec = 1.0; shin = 70.0; refl = 0.85; f0 = 0.55;
        } else if (m < 0.9) {     // tail light
            emit = vColor.rgb * (0.9 + 3.5 * uBrake);
            albedo = vColor.rgb * 0.3; spec = 0.6; shin = 60.0; refl = 0.3;
        } else if (m < 0.99) {    // head / marker light
            emit = vColor.rgb * 1.8;
            albedo = vColor.rgb * 0.5; spec = 0.6; shin = 80.0; refl = 0.5;
        } else {
            spec = 0.12; shin = 14.0;
        }
    }

    albedo = pow(albedo, vec3(2.2));
    float ndl = max(dot(n, uSunDir), 0.0);
    vec3 hemi = mix(vec3(0.05, 0.045, 0.035), vec3(0.20, 0.30, 0.45), n.y * 0.5 + 0.5);
    vec3 col = albedo * (hemi + SUNCOL * 2.3 * ndl);
    vec3 hv = normalize(uSunDir + v);
    float sp = pow(max(dot(n, hv), 0.0), shin) * (shin + 8.0) / 25.0 * spec * ndl;
    col += SUNCOL * sp * 0.6;

    float ndv = max(dot(n, v), 0.0);
    float fres = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
    vec3 r = reflect(-v, n);
    vec3 env;
    if (r.y > 0.0) env = skyc(r);
    else env = mix(HORIZON * 0.55, vec3(0.04, 0.05, 0.03), clamp(-r.y * 2.5, 0.0, 1.0));
    col = col * (1.0 - refl * fres) + env * refl * fres;
    col += emit;
    if (uSurf < 0.5) col *= 0.6 + 0.4 * smoothstep(0.0, 0.6, wp.y);

    vec3 outc = finalize(col);
    float fg = clamp((dist - uFog.x) / (uFog.y - uFog.x), 0.0, 1.0);
    fg = fg * fg * (3.0 - 2.0 * fg);
    outc = mix(outc, finalize(HORIZON), fg);
    gl_FragColor = vec4(outc, 1.0);
}
"""

SKY_VERT = """#version 120
varying vec3 vDir;
void main() {
    vDir = gl_Vertex.xyz;
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
}
"""

SKY_FRAG = "#version 120\n" + GLSL_COMMON + """
varying vec3 vDir;
float fbm(vec2 p) {
    float a = 0.5;
    float s = 0.0;
    for (int i = 0; i < 4; i++) {
        s += a * vnoise(p);
        p = p * 2.03 + vec2(1.7, 9.2);
        a *= 0.5;
    }
    return s;
}
void main() {
    vec3 d = normalize(vDir);
    vec3 c = skyc(d);
    if (d.y > 0.0) {
        vec2 cp = d.xz / (d.y + 0.12) * 0.9 + vec2(uTime * 0.012, 0.0);
        float cn = fbm(cp * 1.3);
        float cm = smoothstep(0.52, 0.78, cn) * smoothstep(0.0, 0.18, d.y);
        float light = clamp(0.55 + 0.9 * (cn - 0.5) + 0.3 * max(dot(d, uSunDir), 0.0), 0.0, 1.0);
        vec3 cc = mix(vec3(0.42, 0.47, 0.58), vec3(1.0, 0.97, 0.92), light);
        c = mix(c, cc, cm * 0.85);
        float ang = atan(d.x, -d.z);
        float r1 = 0.035 + 0.075 * vnoise(vec2(ang * 3.0, 1.0)) + 0.03 * vnoise(vec2(ang * 9.0, 5.0));
        float r2 = 0.015 + 0.05 * vnoise(vec2(ang * 4.5 + 20.0, 3.0)) + 0.02 * vnoise(vec2(ang * 14.0, 8.0));
        vec3 mc1 = mix(vec3(0.06, 0.10, 0.15), HORIZON, 0.55);
        vec3 mc2 = mix(vec3(0.05, 0.08, 0.10), HORIZON, 0.30);
        mc1 = mix(mc1, HORIZON, (1.0 - smoothstep(0.0, r1, d.y)) * 0.7);
        mc2 = mix(mc2, HORIZON, (1.0 - smoothstep(0.0, r2, d.y)) * 0.6);
        float m1 = 1.0 - smoothstep(r1 - 0.004, r1 + 0.004, d.y);
        float m2 = 1.0 - smoothstep(r2 - 0.004, r2 + 0.004, d.y);
        c = mix(c, mc1, m1);
        c = mix(c, mc2, m2);
    } else {
        c = HORIZON;
    }
    gl_FragColor = vec4(finalize(c), 1.0);
}
"""


def compile_program(vs_src, fs_src):
    prog = glCreateProgram()
    for typ, src in ((GL_VERTEX_SHADER, vs_src), (GL_FRAGMENT_SHADER, fs_src)):
        sh = glCreateShader(typ)
        glShaderSource(sh, src)
        glCompileShader(sh)
        if not glGetShaderiv(sh, GL_COMPILE_STATUS):
            log = glGetShaderInfoLog(sh)
            if isinstance(log, bytes):
                log = log.decode(errors="replace")
            raise RuntimeError(log)
        glAttachShader(prog, sh)
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        log = glGetProgramInfoLog(prog)
        if isinstance(log, bytes):
            log = log.decode(errors="replace")
        raise RuntimeError(log)
    return prog


class Shaders:
    def __init__(self):
        self.ok = False
        self.main = 0
        self.sky = 0
        self.cur = 0
        self._loc = {}
        try:
            self.main = compile_program(MAIN_VERT, MAIN_FRAG)
            self.sky = compile_program(SKY_VERT, SKY_FRAG)
            self.ok = True
        except Exception as e:                       # pragma: no cover
            print("Shader compile failed - falling back to fixed pipeline:")
            print(e)

    def use(self, prog):
        if self.ok:
            self.cur = prog
            glUseProgram(prog)

    def off(self):
        if self.ok:
            glUseProgram(0)

    def restore(self):
        if self.ok:
            glUseProgram(self.cur)

    def _l(self, name):
        key = (self.cur, name)
        if key not in self._loc:
            self._loc[key] = glGetUniformLocation(self.cur, name)
        return self._loc[key]

    def f1(self, name, a):
        if self.ok:
            glUniform1f(self._l(name), a)

    def f2(self, name, a, b):
        if self.ok:
            glUniform2f(self._l(name), a, b)

    def f3(self, name, a, b, c):
        if self.ok:
            glUniform3f(self._l(name), a, b, c)

    def m3(self, name, vals):
        if self.ok:
            glUniformMatrix3fv(self._l(name), 1, GL_FALSE, (ctypes.c_float * 9)(*vals))

    def surf(self, s):
        self.f1("uSurf", float(s))

    def paint(self, c):
        self.f3("uPaint", c[0], c[1], c[2])

    def brake(self, b):
        self.f1("uBrake", b)


SH = None


# ----------------------------------------------------------------------------
# Mesh building (everything ends up in display lists)
# ----------------------------------------------------------------------------
class Mesh:
    def __init__(self):
        self.tris = []

    def add_grid(self, P, N, color, wrap=False, colfn=None):
        nu, nv = len(P), len(P[0])
        vend = nv if wrap else nv - 1
        for i in range(nu - 1):
            for j in range(vend):
                j2 = (j + 1) % nv
                v = []
                for a, b in ((i, j), (i + 1, j), (i + 1, j2), (i, j2)):
                    c = colfn(P[a][b], N[a][b]) if colfn else color
                    v.append((P[a][b], N[a][b], c))
                self.tris.append((v[0], v[1], v[2]))
                self.tris.append((v[0], v[2], v[3]))

    def add_poly(self, pts, normal, color):
        """Convex polygon (fan)."""
        v = [(p, normal, color) for p in pts]
        for i in range(1, len(v) - 1):
            self.tris.append((v[0], v[i], v[i + 1]))

    def compile(self):
        lid = glGenLists(1)
        glNewList(lid, GL_COMPILE)
        glBegin(GL_TRIANGLES)
        for tri in self.tris:
            for (p, n, c) in tri:
                glColor4f(c[0], c[1], c[2], c[3])
                glNormal3f(n[0], n[1], n[2])
                glVertex3f(p[0], p[1], p[2])
        glEnd()
        glEndList()
        return lid


def grid_normals(P, wrap_v, center):
    nu, nv = len(P), len(P[0])
    N = [[None] * nv for _ in range(nu)]
    total = 0.0
    for i in range(nu):
        i0, i1 = max(i - 1, 0), min(i + 1, nu - 1)
        for j in range(nv):
            if wrap_v:
                j0, j1 = (j - 1) % nv, (j + 1) % nv
            else:
                j0, j1 = max(j - 1, 0), min(j + 1, nv - 1)
            n = v_cross(v_sub(P[i1][j], P[i0][j]), v_sub(P[i][j1], P[i][j0]))
            l = v_len(n)
            if l > 1e-12:
                n = (n[0] / l, n[1] / l, n[2] / l)
                N[i][j] = n
                p = P[i][j]
                total += n[0] * (p[0] - center[0]) + n[1] * (p[1] - center[1]) + n[2] * (p[2] - center[2])
    for i in range(nu):
        for j in range(nv):
            if N[i][j] is None:
                found = None
                for d in range(1, nu):
                    for ii in (i - d, i + d):
                        if 0 <= ii < nu and N[ii][j] is not None:
                            found = N[ii][j]
                            break
                    if found is not None:
                        break
                N[i][j] = found if found is not None else v_norm(v_sub(P[i][j], center))
    if total < 0:
        N = [[(-n[0], -n[1], -n[2]) for n in row] for row in N]
    return N


def lathe(mesh, prof, seg, origin, axis, color, colfn=None, rjit=None):
    """Surface of revolution. prof = [(axial, radius), ...]."""
    P = []
    for (a, r) in prof:
        row = []
        for k in range(seg):
            ang = 2 * math.pi * k / seg
            rr = r * (rjit(ang) if rjit else 1.0)
            c, s = math.cos(ang), math.sin(ang)
            if axis == 'x':
                p = (a, rr * c, rr * s)
            elif axis == 'y':
                p = (rr * c, a, rr * s)
            else:
                p = (rr * c, rr * s, a)
            row.append((origin[0] + p[0], origin[1] + p[1], origin[2] + p[2]))
        P.append(row)
    amid = sum(a for a, _ in prof) / len(prof)
    off = {'x': (amid, 0, 0), 'y': (0, amid, 0), 'z': (0, 0, amid)}[axis]
    center = (origin[0] + off[0], origin[1] + off[1], origin[2] + off[2])
    N = grid_normals(P, True, center)
    mesh.add_grid(P, N, color, wrap=True, colfn=colfn)


def ellipsoid(mesh, c, rad, color, nlat=9, nlon=14, colfn=None, jitter=None):
    P = []
    for i in range(nlat + 1):
        th = math.pi * i / nlat
        row = []
        for j in range(nlon):
            ph = 2 * math.pi * j / nlon
            sx, sy, sz = math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)
            k = jitter(sx, sy, sz) if jitter else 1.0
            row.append((c[0] + rad[0] * sx * k, c[1] + rad[1] * sy * k, c[2] + rad[2] * sz * k))
        P.append(row)
    N = grid_normals(P, True, c)
    mesh.add_grid(P, N, color, wrap=True, colfn=colfn)


def box(mesh, c, s, color, xf=None):
    hx, hy, hz = s[0] / 2, s[1] / 2, s[2] / 2
    faces = []
    for sg in (-1, 1):
        faces.append(((sg, 0, 0), [(sg, -1, -1), (sg, 1, -1), (sg, 1, 1), (sg, -1, 1)]))
        faces.append(((0, sg, 0), [(-1, sg, -1), (1, sg, -1), (1, sg, 1), (-1, sg, 1)]))
        faces.append(((0, 0, sg), [(-1, -1, sg), (1, -1, sg), (1, 1, sg), (-1, 1, sg)]))
    for n, cs in faces:
        pts = []
        for (a, b, d) in cs:
            p = (a * hx, b * hy, d * hz)
            if xf:
                p = xf(p)
            pts.append((c[0] + p[0], c[1] + p[1], c[2] + p[2]))
        nn = xf(n) if xf else n
        mesh.add_poly(pts, nn, color)


def extrude(mesh, poly, z0, z1, color, axis='z', caps=True):
    """Extrude a 2D polygon (p, q) along an axis (flat shaded)."""
    area = 0.0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        area += a[0] * b[1] - b[0] * a[1]
    sgn = 1.0 if area > 0 else -1.0

    def P3(p, q, w):
        return (p, q, w) if axis == 'z' else (w, q, p)

    def N3(np_, nq):
        return (np_, nq, 0.0) if axis == 'z' else (0.0, nq, np_)

    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        l = math.hypot(dx, dy)
        if l < 1e-9:
            continue
        n = N3(sgn * dy / l, -sgn * dx / l)
        mesh.add_poly([P3(a[0], a[1], z0), P3(b[0], b[1], z0), P3(b[0], b[1], z1), P3(a[0], a[1], z1)], n, color)
    if caps:
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        for w, sg in ((z0, -1.0), (z1, 1.0)):
            nrm = (0.0, 0.0, sg) if axis == 'z' else (sg, 0.0, 0.0)
            for i in range(len(poly)):
                a, b = poly[i], poly[(i + 1) % len(poly)]
                mesh.add_poly([P3(cx, cy, w), P3(a[0], a[1], w), P3(b[0], b[1], w)], nrm, color)


class Loft:
    """Body surface: cross-section superellipse swept along the car's length."""

    def __init__(self, L, hw, yc, hh, n, zc=0.0):
        self.L, self.hw, self.yc, self.hh, self.e, self.zc = L, hw, yc, hh, 2.0 / n, zc
        pu = v_sub(self.pos(0.55, math.pi / 2), self.pos(0.45, math.pi / 2))
        pv = v_sub(self.pos(0.5, math.pi / 2 + 0.01), self.pos(0.5, math.pi / 2 - 0.01))
        self.sgn = 1.0 if v_cross(pu, pv)[1] > 0 else -1.0

    def pos(self, t, v):
        c, s = math.cos(v), math.sin(v)
        return (self.hw(t) * spow(c, self.e),
                self.yc(t) + self.hh(t) * spow(s, self.e),
                self.zc + (t - 0.5) * self.L)

    def normal(self, t, v, tr=(0.0, 1.0)):
        e = 2e-4
        t0, t1 = max(t - e, tr[0]), min(t + e, tr[1])
        dv = 2e-3
        pu = v_sub(self.pos(t1, v), self.pos(t0, v))
        pv = v_sub(self.pos(t, v + dv), self.pos(t, v - dv))
        n = v_cross(pu, pv)
        l = v_len(n)
        if l < 1e-14:
            p = self.pos(t, v)
            return v_norm((p[0], p[1] - self.yc(t), 0.0))
        s = self.sgn / l
        return (n[0] * s, n[1] * s, n[2] * s)


def loft_surface(mesh, loft, ts, vs, color, wrap=False, colfn=None, tr=(0.0, 1.0)):
    P, N = [], []
    for t in ts:
        rp, rn = [], []
        for v in vs:
            rp.append(loft.pos(t, v))
            rn.append(loft.normal(t, v, tr))
        P.append(rp)
        N.append(rn)
    mesh.add_grid(P, N, color, wrap=wrap, colfn=colfn)


def loft_patch(mesh, loft, t0, t1, nt, v0, v1, nv, color, pred=None, offset=0.004,
               mirror=True, tr=(0.0, 1.0)):
    """A decal that follows the body surface (lights, trim, pillars, seams...)."""
    ts = [t0 + (t1 - t0) * i / nt for i in range(nt + 1)]
    vs = [v0 + (v1 - v0) * j / nv for j in range(nv + 1)]
    P = [[loft.pos(t, v) for v in vs] for t in ts]
    cache = {}

    def vert(i, j, mir):
        key = (i, j)
        if key not in cache:
            n = loft.normal(ts[i], vs[j], tr)
            p = P[i][j]
            cache[key] = ((p[0] + n[0] * offset, p[1] + n[1] * offset, p[2] + n[2] * offset), n)
        (p, n) = cache[key]
        if mir:
            return ((-p[0], p[1], p[2]), (-n[0], n[1], n[2]), color)
        return (p, n, color)

    for i in range(nt):
        for j in range(nv):
            a, b, c, d = P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]
            cx = (a[0] + b[0] + c[0] + d[0]) * 0.25
            cy = (a[1] + b[1] + c[1] + d[1]) * 0.25
            if pred is not None:
                if not pred((ts[i] + ts[i + 1]) * 0.5, (vs[j] + vs[j + 1]) * 0.5, abs(cx), cy):
                    continue
            for mir in ((False, True) if mirror else (False,)):
                q = [vert(i, j, mir), vert(i + 1, j, mir), vert(i + 1, j + 1, mir), vert(i, j + 1, mir)]
                mesh.tris.append((q[0], q[1], q[2]))
                mesh.tris.append((q[0], q[2], q[3]))


# ----------------------------------------------------------------------------
# Wheels
# ----------------------------------------------------------------------------
def rot_x(a):
    ca, sa = math.cos(a), math.sin(a)
    return lambda p: (p[0], p[1] * ca - p[2] * sa, p[1] * sa + p[2] * ca)


def build_wheel(rw, ww=1.0):
    s = rw / 0.34
    sa = s * ww                      # axial scale
    spin, static = Mesh(), Mesh()
    tire = [(-0.105, 0.205), (-0.114, 0.245), (-0.110, 0.290), (-0.092, 0.320), (-0.060, 0.336),
            (-0.035, 0.340), (-0.028, 0.334), (-0.021, 0.340), (0.021, 0.340), (0.028, 0.334),
            (0.035, 0.340), (0.060, 0.336), (0.092, 0.320), (0.110, 0.290), (0.114, 0.245), (0.105, 0.205)]
    lathe(spin, [(a * sa, r * s) for a, r in tire], 40, (0, 0, 0), 'x', TIRE)
    face = [(0.108, 0.206), (0.100, 0.200), (0.090, 0.190), (0.072, 0.150), (0.060, 0.090),
            (0.066, 0.045), (0.072, 0.0)]
    lathe(spin, [(a * sa, r * s) for a, r in face], 32, (0, 0, 0), 'x', GUN)
    lip = [(0.102, 0.2095), (0.108, 0.2085), (0.112, 0.201), (0.108, 0.194), (0.098, 0.197)]
    lathe(spin, [(a * sa, r * s) for a, r in lip], 32, (0, 0, 0), 'x', CHROME)
    disc = [(0.020, 0.070), (0.020, 0.185), (0.032, 0.185), (0.032, 0.070)]
    lathe(spin, [(a * sa, r * s) for a, r in disc], 32, (0, 0, 0), 'x', DISC)
    cap = [(0.100, 0.0), (0.104, 0.020), (0.100, 0.044)]
    lathe(spin, [(a * sa, r * s) for a, r in cap], 16, (0, 0, 0), 'x', CHROME)
    for k in range(5):
        phi = 2 * math.pi * k / 5
        for off in (-0.10, 0.10):
            ph = phi + off
            xf = rot_x(ph)
            c = (0.092 * sa, 0.125 * s * math.cos(ph), 0.125 * s * math.sin(ph))
            box(spin, c, (0.016 * sa, 0.160 * s, 0.026 * s), CHROME, xf)
    box(static, (0.042 * sa, 0.135 * s * math.cos(0.7), 0.135 * s * math.sin(0.7)),
        (0.05 * sa, 0.10 * s, 0.075 * s), (0.75, 0.05, 0.05, 0.45), rot_x(0.7))
    return spin.compile(), static.compile()


# ----------------------------------------------------------------------------
# Cars
# ----------------------------------------------------------------------------
CAR_SPECS = {
    "sport": dict(
        L=4.50, W=0.93, rw=0.34, ww=1.05, ef=0.10, er=0.07, axle=(0.205, 0.775), cabw=0.84,
        bottom=[(0, 0.30), (0.07, 0.20), (0.2, 0.15), (0.8, 0.15), (0.93, 0.20), (1, 0.30)],
        lower=[(0, 0.54), (0.04, 0.62), (0.14, 0.69), (0.30, 0.75), (0.42, 0.79), (0.60, 0.81),
               (0.80, 0.83), (0.92, 0.85), (0.97, 0.81), (1, 0.72)],
        roof=[(0.30, 0.62), (0.38, 0.70), (0.43, 0.80), (0.52, 1.00), (0.60, 1.14), (0.66, 1.18),
              (0.74, 1.17), (0.82, 1.08), (0.90, 0.92), (0.96, 0.72)],
        cabin=(0.30, 0.96), roof_p=(0.60, 0.76), a_p=(0.44, 0.61), c_p=(0.74, 0.95), b_p=None,
        doors=[0.40, 0.62], hood_t=0.40, trunk_t=0.90, mirror_t=0.46,
        tail=(0.60, 0.72, 0.28), head=(0.60, 0.64, 0.24, 0.045), plate_y=0.46, exhaust=2,
        trims=[(0.0, 0.08, 0.30), (0.94, 1.0, 0.42), (0.28, 0.72, 0.24)],
        spoiler=True, rails=False),
    "sedan": dict(
        L=4.80, W=0.90, rw=0.33, ww=1.0, ef=0.11, er=0.06, axle=(0.20, 0.79), cabw=0.84,
        bottom=[(0, 0.34), (0.07, 0.24), (0.2, 0.20), (0.8, 0.20), (0.93, 0.24), (1, 0.34)],
        lower=[(0, 0.60), (0.04, 0.70), (0.14, 0.80), (0.30, 0.86), (0.42, 0.90), (0.60, 0.92),
               (0.82, 0.94), (0.93, 0.97), (0.975, 0.95), (1, 0.86)],
        roof=[(0.30, 0.76), (0.38, 0.82), (0.43, 0.91), (0.52, 1.18), (0.61, 1.40), (0.66, 1.45),
              (0.75, 1.45), (0.81, 1.40), (0.87, 1.18), (0.91, 1.01), (0.95, 0.90)],
        cabin=(0.30, 0.95), roof_p=(0.62, 0.78), a_p=(0.43, 0.62), c_p=(0.80, 0.91), b_p=0.56,
        doors=[0.40, 0.55, 0.71], hood_t=0.40, trunk_t=0.915, mirror_t=0.45,
        tail=(0.72, 0.86, 0.35), head=(0.60, 0.74, 0.24, 0.05), plate_y=0.52, exhaust=1,
        trims=[(0.0, 0.08, 0.36), (0.94, 1.0, 0.40)], spoiler=False, rails=False),
    "hatch": dict(
        L=4.00, W=0.86, rw=0.31, ww=0.95, ef=0.10, er=0.04, axle=(0.21, 0.78), cabw=0.86,
        bottom=[(0, 0.36), (0.07, 0.26), (0.2, 0.22), (0.8, 0.22), (0.93, 0.26), (1, 0.36)],
        lower=[(0, 0.58), (0.05, 0.70), (0.15, 0.79), (0.30, 0.84), (0.42, 0.88), (0.60, 0.90),
               (0.85, 0.92), (0.96, 0.92), (1.0, 0.80)],
        roof=[(0.28, 0.74), (0.36, 0.80), (0.41, 0.89), (0.50, 1.16), (0.58, 1.40), (0.64, 1.46),
              (0.82, 1.46), (0.90, 1.38), (0.955, 1.15), (0.985, 0.96), (1.0, 0.88)],
        cabin=(0.28, 1.0), roof_p=(0.62, 0.84), a_p=(0.42, 0.62), c_p=(0.86, 0.99), b_p=0.60,
        doors=[0.40, 0.58, 0.76], hood_t=0.40, trunk_t=None, mirror_t=0.44,
        tail=(0.62, 0.78, 0.30), head=(0.58, 0.68, 0.22, 0.05), plate_y=0.58, exhaust=1,
        trims=[(0.0, 0.08, 0.38), (0.94, 1.0, 0.42)], spoiler=False, rails=False),
    "suv": dict(
        L=4.70, W=0.96, rw=0.40, ww=1.1, ef=0.09, er=0.05, axle=(0.20, 0.79), cabw=0.88,
        bottom=[(0, 0.46), (0.07, 0.36), (0.2, 0.32), (0.8, 0.32), (0.93, 0.36), (1, 0.46)],
        lower=[(0, 0.86), (0.04, 0.96), (0.14, 1.04), (0.30, 1.08), (0.42, 1.10), (0.60, 1.12),
               (0.85, 1.15), (0.96, 1.16), (1.0, 1.02)],
        roof=[(0.30, 0.96), (0.38, 1.02), (0.44, 1.10), (0.51, 1.40), (0.60, 1.70), (0.65, 1.76),
              (0.90, 1.76), (0.95, 1.62), (0.985, 1.38), (1.0, 1.20)],
        cabin=(0.30, 1.0), roof_p=(0.62, 0.90), a_p=(0.44, 0.62), c_p=(0.92, 0.99), b_p=0.58,
        doors=[0.40, 0.57, 0.75], hood_t=0.42, trunk_t=None, mirror_t=0.46,
        tail=(0.80, 0.98, 0.30), head=(0.62, 0.92, 0.25, 0.06), plate_y=0.72, exhaust=0,
        trims=[(0.0, 1.0, 0.60)], spoiler=False, rails=True),
}


def _nt(t0, t1, L, cell):
    return max(2, int((t1 - t0) * L / cell) + 2)


def build_car_model(name):
    sp = CAR_SPECS[name]
    L, W, rw = sp['L'], sp['W'], sp['rw']
    bottom, lower, roof = pchip(sp['bottom']), pchip(sp['lower']), pchip(sp['roof'])
    ef, er = sp['ef'], sp['er']
    mesh = Mesh()

    LB = Loft(L, lambda t: W * plan(t, ef, er),
              lambda t: 0.5 * (bottom(t) + lower(t)),
              lambda t: 0.5 * (lower(t) - bottom(t)), 4.5)
    ta, tb = sp['cabin']
    cabw = sp['cabw']
    CB = Loft(L, lambda t: cabw * W * plan(t, ef, er) * (1.0 - 0.10 * smoothstep(0.78, 0.95, t)),
              lambda t: lower(t) - 0.12,
              lambda t: max(0.03, roof(t) - (lower(t) - 0.12)), 3.0)

    # --- main surfaces
    loft_surface(mesh, LB, cosspace(0, 1, 60), [2 * math.pi * j / 44 for j in range(44)], PAINT,
                 wrap=True, colfn=lambda p, n: DARK if n[1] < -0.85 else PAINT)
    loft_surface(mesh, CB, cosspace(ta, tb, 46), [math.pi * j / 30 for j in range(31)], GLASS,
                 wrap=False, tr=(ta, tb))

    # --- painted roof / pillars
    hp = math.pi / 2
    r0, r1 = sp['roof_p']
    loft_patch(mesh, CB, r0, r1, _nt(r0, r1, L, 0.05), hp - 0.95, hp + 0.95, 24, PAINT,
               offset=0.008, mirror=False, tr=(ta, tb))
    a0, a1 = sp['a_p']
    loft_patch(mesh, CB, a0, a1, _nt(a0, a1, L, 0.05), 0.55, 0.95, 5, PAINT, offset=0.008, tr=(ta, tb))
    c0, c1 = sp['c_p']
    loft_patch(mesh, CB, c0, c1, _nt(c0, c1, L, 0.05), 0.45, 0.95, 5, PAINT, offset=0.008, tr=(ta, tb))
    if sp['b_p']:
        b = sp['b_p']
        loft_patch(mesh, CB, b - 0.012, b + 0.012, 4, 0.0, 1.15, 12, PAINT, offset=0.008, tr=(ta, tb))

    # --- panel gaps
    for t in sp['doors']:
        loft_patch(mesh, LB, t - 0.0012, t + 0.0012, 2, -0.7, 0.95, 14, DARK, offset=0.003)
    for key in ('hood_t', 'trunk_t'):
        t = sp[key]
        if t:
            loft_patch(mesh, LB, t - 0.0012, t + 0.0012, 2, 0.75, math.pi - 0.75, 20, DARK,
                       offset=0.003, mirror=False)

    # --- wheel arches (dark discs that follow the body)
    for tc in sp['axle']:
        half = rw * 1.2 / L
        loft_patch(mesh, LB, tc - half, tc + half, 46, -1.0, 0.6, 26, DARK,
                   pred=lambda t, v, ax, y, tc=tc: ((t - tc) * L) ** 2 + (y - rw) ** 2 < (rw * 1.14) ** 2,
                   offset=0.004)

    # --- trims (splitter, diffuser, skirts, cladding)
    for (t0, t1, ymax) in sp['trims']:
        loft_patch(mesh, LB, t0, t1, _nt(t0, t1, L, 0.04), -1.5, 0.9, 30, DARK,
                   pred=lambda t, v, ax, y, ymax=ymax: y < ymax, offset=0.005)

    # --- tail lights (wrap-around light bar) and head lights
    ymin, ymax, xmin = sp['tail']
    loft_patch(mesh, LB, 0.90, 1.0, 36, -0.6, 1.25, 26, TAIL,
               pred=lambda t, v, ax, y: ymin < y < ymax and ax > xmin * W, offset=0.005)
    hx, hy, hrx, hry = sp['head']
    loft_patch(mesh, LB, 0.0, 0.26, 40, 0.0, 1.45, 30, HEAD,
               pred=lambda t, v, ax, y: ((ax - hx * W) / hrx) ** 2 + ((y - hy) / hry) ** 2 < 1.0,
               offset=0.005)

    # --- rear details
    box(mesh, (0, sp['plate_y'], L / 2 + 0.004), (0.52, 0.11, 0.012), PLATE)
    for k in range(sp['exhaust']):
        x = (-0.45 * W, 0.45 * W)[k] if sp['exhaust'] == 2 else 0.5 * W
        y = bottom(1.0) + 0.03
        lathe(mesh, [(0.0, 0.045), (0.16, 0.045)], 14, (x, y, L / 2 - 0.10), 'z', CHROME)
        lathe(mesh, [(0.155, 0.0), (0.155, 0.038)], 12, (x, y, L / 2 - 0.10), 'z', DARK)

    # --- mirrors
    mz = (sp['mirror_t'] - 0.5) * L
    for sx in (-1, 1):
        ellipsoid(mesh, (sx * (W * 0.90 + 0.10), lower(sp['mirror_t']) + 0.10, mz),
                  (0.07, 0.055, 0.10), PAINT, 7, 12)
        box(mesh, (sx * (W * 0.90 + 0.02), lower(sp['mirror_t']) + 0.07, mz), (0.10, 0.02, 0.03), DARK)

    if sp['spoiler']:
        zt = (0.915 - 0.5) * L
        yt = lower(0.915)
        box(mesh, (0, yt + 0.14, zt), (1.45, 0.03, 0.34), PAINT)
        for sx in (-1, 1):
            box(mesh, (sx * 0.45, yt + 0.06, zt), (0.04, 0.16, 0.12), DARK)
            box(mesh, (sx * 0.725, yt + 0.16, zt), (0.02, 0.10, 0.34), PAINT)
    if sp['rails']:
        for sx in (-1, 1):
            box(mesh, (sx * 0.52, roof(0.76) + 0.025, (0.76 - 0.5) * L), (0.045, 0.04, 1.35), CHROME)

    wheels = []
    ws = 0.114 * (rw / 0.34) * sp['ww']
    wx = W + 0.012 - ws
    for tc in sp['axle']:
        front = tc < 0.5
        for side in (1, -1):
            wheels.append((side * wx, (tc - 0.5) * L, side, front))
    spin, static = build_wheel(rw, sp['ww'])
    return dict(body=mesh.compile(), spin=spin, static=static, rw=rw, wheels=wheels, L=L, W=W)


def build_truck_model():
    mesh = Mesh()
    # ---- cab
    Lc, zc, Wc = 2.6, -3.2, 1.20
    cab_top = pchip([(0, 2.0), (0.03, 2.5), (0.09, 3.05), (0.5, 3.2), (1.0, 3.2)])
    cab_bot = 0.72
    CAB = Loft(Lc, lambda t: Wc * plan(t, 0.05, 0.03),
               lambda t: 0.5 * (cab_top(t) + cab_bot),
               lambda t: 0.5 * (cab_top(t) - cab_bot), 6.0, zc)
    loft_surface(mesh, CAB, cosspace(0, 1, 40), [2 * math.pi * j / 36 for j in range(36)], PAINT, wrap=True)
    loft_patch(mesh, CAB, 0.0, 0.13, 40, -0.3, math.pi + 0.3, 48, GLASS,
               pred=lambda t, v, ax, y: y > 2.15 and ax < 1.12, offset=0.004, mirror=False)
    loft_patch(mesh, CAB, 0.12, 0.78, 50, -0.25, 0.9, 16, GLASS,
               pred=lambda t, v, ax, y: 2.15 < y < 3.0, offset=0.004)
    loft_patch(mesh, CAB, 0.0, 0.04, 8, -0.6, 0.6, 20, DARK,
               pred=lambda t, v, ax, y: 0.95 < y < 1.7, offset=0.005)
    loft_patch(mesh, CAB, 0.0, 0.06, 20, -0.3, 0.8, 20, HEAD,
               pred=lambda t, v, ax, y: ((ax - 0.85) / 0.22) ** 2 + ((y - 1.25) / 0.14) ** 2 < 1.0,
               offset=0.005)
    box(mesh, (0, 0.62, -4.50), (2.35, 0.26, 0.20), CHROME)
    for sx in (-1, 1):
        box(mesh, (sx * 1.30, 2.55, -4.05), (0.08, 0.35, 0.25), DARK)       # mirrors
        lathe(mesh, [(0.9, 0.07), (3.7, 0.07)], 12, (sx * 1.30, 0.0, -1.80), 'y', CHROME)  # stacks
        lathe(mesh, [(-0.45, 0.33), (0.45, 0.33)], 16, (sx * 1.12, 0.95, -1.15), 'x', CHROME)  # tanks
    # ---- trailer
    Lt, zt, Wt = 6.1, 1.45, 1.22
    LT = Loft(Lt, lambda t: Wt * plan(t, 0.012, 0.012), lambda t: 2.275, lambda t: 1.275, 10.0, zt)
    loft_surface(mesh, LT, cosspace(0, 1, 30), [2 * math.pi * j / 40 for j in range(40)],
                 (0.86, 0.87, 0.90, 1.0), wrap=True)
    loft_patch(mesh, LT, 0.02, 0.98, 60, -0.5, 0.5, 10, PAINT,
               pred=lambda t, v, ax, y: 1.55 < y < 2.15, offset=0.005)
    box(mesh, (0, 0.80, 0.0), (1.5, 0.30, 8.8), DARK)                      # chassis
    box(mesh, (0, 0.70, 4.55), (2.35, 0.18, 0.15), DARK)                   # rear bumper
    for sx in (-1, 1):
        box(mesh, (sx * 1.0, 1.30, 4.51), (0.16, 0.30, 0.03), TAIL)
        box(mesh, (sx * 1.0, 1.65, 4.51), (0.16, 0.10, 0.03), AMBER)
    for k in range(10):
        c = (0.80, 0.05, 0.05, 0.70) if k % 2 == 0 else CHROME
        box(mesh, (-1.0 + k * 0.222, 1.00, 4.505), (0.22, 0.07, 0.01), c)
    box(mesh, (0, 2.25, 4.505), (0.03, 2.3, 0.01), DARK)
    box(mesh, (0, 1.2, 4.51), (0.5, 0.11, 0.012), PLATE)
    wheels = []
    for (wxp, wz, front) in ((1.02, -3.35, True),):
        for side in (1, -1):
            wheels.append((side * wxp, wz, side, front))
    for wz in (-0.2, 1.1, 3.0, 4.2):
        for wxp in (0.74, 1.06):
            for side in (1, -1):
                wheels.append((side * wxp, wz, side, False))
    spin, static = build_wheel(0.52, 1.0)
    return dict(body=mesh.compile(), spin=spin, static=static, rw=0.52, wheels=wheels, L=9.0, W=1.2)


def build_barrier():
    mesh = Mesh()
    prof = [(-0.40, 0.0), (0.40, 0.0), (0.40, 0.14), (0.17, 0.52), (0.14, 0.90),
            (-0.14, 0.90), (-0.17, 0.52), (-0.40, 0.14)]
    concrete = (0.62, 0.62, 0.60, 1.0)
    for cx in (-0.87, 0.0, 0.87):
        extrude(mesh, prof, cx - 0.42, cx + 0.42, concrete, axis='x')
        for k in range(2):
            c = (0.85, 0.08, 0.05, 0.70) if k == 0 else (0.92, 0.92, 0.90, 0.70)
            box(mesh, (cx - 0.21 + k * 0.42, 0.66, 0.165), (0.42, 0.14, 0.02), c)
    for sx in (-1, 1):
        box(mesh, (sx * 1.10, 0.95, 0.0), (0.12, 0.10, 0.12), AMBER)
    return mesh.compile()


def build_cone():
    mesh = Mesh()
    box(mesh, (0, 0.025, 0), (0.46, 0.05, 0.46), DARK)
    lathe(mesh, [(0.05, 0.17), (0.25, 0.115), (0.70, 0.02), (0.72, 0.0)], 18, (0, 0, 0), 'y',
          (1.0, 0.42, 0.04, 1.0))
    lathe(mesh, [(0.30, 0.108), (0.44, 0.080)], 18, (0, 0, 0), 'y', (0.93, 0.93, 0.90, 0.70))
    return mesh.compile()


def build_trees():
    out = {"conifer": [], "leafy": [], "bush": [], "rock": []}
    for seed in range(3):
        rng = random.Random(seed * 7 + 1)
        m = Mesh()
        h = rng.uniform(8, 12)
        lathe(m, [(0.0, 0.35), (h * 0.35, 0.16)], 10, (0, 0, 0), 'y', (0.25, 0.17, 0.10, 1.0))
        tiers = 6
        ph = rng.uniform(0, 6)
        for k in range(tiers):
            y0 = 1.6 + k * h * 0.13
            r = (1.0 - k / tiers) * 2.9 + 0.5
            ht = h * 0.25
            g = 0.30 + rng.uniform(0, 0.08)
            col = (0.05 * g / 0.3, g * 0.78, 0.07, 1.0)
            lathe(m, [(y0, r), (y0 + ht * 0.3, r * 0.82), (y0 + ht, 0.03)], 16, (0, 0, 0), 'y', col,
                  colfn=lambda p, n, y0=y0, ht=ht, col=col: (
                      col[0] * (0.55 + 0.6 * clamp((p[1] - y0) / ht, 0, 1)),
                      col[1] * (0.55 + 0.6 * clamp((p[1] - y0) / ht, 0, 1)),
                      col[2] * (0.55 + 0.6 * clamp((p[1] - y0) / ht, 0, 1)), 1.0),
                  rjit=lambda a, ph=ph: 1.0 + 0.10 * math.sin(5 * a + ph))
        out["conifer"].append(m.compile())

        m = Mesh()
        h = rng.uniform(3.5, 5.0)
        lathe(m, [(0.0, 0.40), (h, 0.22)], 10, (0, 0, 0), 'y', (0.28, 0.20, 0.12, 1.0))
        base = [(0.13, 0.30, 0.07), (0.20, 0.34, 0.08), (0.30, 0.40, 0.10)][seed]
        for k in range(7):
            c = (rng.uniform(-1.8, 1.8), h + rng.uniform(0.3, 2.8), rng.uniform(-1.8, 1.8))
            rad = rng.uniform(1.6, 2.5)
            lump = [rng.uniform(0, 6) for _ in range(3)]
            ellipsoid(m, c, (rad, rad * 0.85, rad), (0, 0, 0, 1.0), 8, 12,
                      colfn=lambda p, n, c=c, rad=rad, base=base: (
                          base[0] * (0.55 + 0.7 * clamp((p[1] - c[1]) / rad * 0.5 + 0.5, 0, 1)),
                          base[1] * (0.55 + 0.7 * clamp((p[1] - c[1]) / rad * 0.5 + 0.5, 0, 1)),
                          base[2] * (0.55 + 0.7 * clamp((p[1] - c[1]) / rad * 0.5 + 0.5, 0, 1)), 1.0),
                      jitter=lambda sx, sy, sz, lump=lump: 1.0 + 0.12 * math.sin(4 * sx + lump[0]) *
                      math.cos(4 * sy + lump[1]) + 0.08 * math.sin(6 * sz + lump[2]))
        out["leafy"].append(m.compile())

    rng = random.Random(99)
    m = Mesh()
    for k in range(4):
        c = (rng.uniform(-0.7, 0.7), 0.35, rng.uniform(-0.7, 0.7))
        ellipsoid(m, c, (0.8, 0.6, 0.8), (0, 0, 0, 1.0), 6, 10,
                  colfn=lambda p, n: (0.10 * (0.6 + 0.5 * clamp(p[1], 0, 1)), 0.26 * (0.6 + 0.5 * clamp(p[1], 0, 1)), 0.07, 1.0))
    out["bush"].append(m.compile())
    for seed in range(2):
        m = Mesh()
        ph = [rng.uniform(0, 6) for _ in range(3)]
        ellipsoid(m, (0, 0.35, 0), (0.9, 0.55, 0.7), (0.42, 0.41, 0.39, 1.0), 9, 14,
                  jitter=lambda sx, sy, sz, ph=ph: 1.0 + 0.22 * math.sin(3 * sx + ph[0]) * math.cos(3 * sz + ph[1]) +
                  0.10 * math.sin(7 * sy + ph[2]))
        out["rock"].append(m.compile())
    return out


def build_lamp():
    m = Mesh()
    lathe(m, [(0.0, 0.12), (0.4, 0.09), (7.5, 0.06)], 10, (0, 0, 0), 'y', (0.50, 0.52, 0.55, 0.7))
    box(m, (-1.1, 7.5, 0), (2.4, 0.08, 0.08), (0.50, 0.52, 0.55, 0.7))
    box(m, (-2.2, 7.42, 0), (0.9, 0.12, 0.35), (0.25, 0.26, 0.28, 1.0))
    box(m, (-2.2, 7.35, 0), (0.7, 0.02, 0.25), (0.95, 0.95, 0.85, 0.95))
    return m.compile()


def build_rail():
    m = Mesh()
    beam = [(0.03, 0.45), (0.0, 0.45), (-0.03, 0.49), (0.0, 0.53), (-0.03, 0.57), (0.0, 0.61), (0.03, 0.61)]
    extrude(m, beam, 0.0, 8.0, (0.58, 0.60, 0.63, 0.7), axis='z', caps=False)
    for k in range(5):
        box(m, (0.08, 0.375, k * 2.0), (0.10, 0.75, 0.07), (0.40, 0.42, 0.45, 0.7))
    for k in range(2):
        box(m, (-0.045, 0.53, 1.0 + k * 4.0), (0.02, 0.08, 0.12), (0.95, 0.95, 0.95, 0.7))
    return m.compile()


def build_sky():
    q = gluNewQuadric()
    lid = glGenLists(1)
    glNewList(lid, GL_COMPILE)
    gluSphere(q, 350.0, 32, 20)
    glEndList()
    return lid


def load_obj_model(path, target_len=4.5):
    """Very small OBJ loader so you can drop in a real, artist-made car."""
    verts, norms, faces, mats = [], [], [], {}
    cur = None
    folder = os.path.dirname(path)
    with open(path, "r", errors="ignore") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == 'v':
                verts.append(tuple(float(x) for x in p[1:4]))
            elif p[0] == 'vn':
                norms.append(tuple(float(x) for x in p[1:4]))
            elif p[0] == 'mtllib':
                try:
                    name = None
                    with open(os.path.join(folder, p[1]), "r", errors="ignore") as mf:
                        for ml in mf:
                            q = ml.split()
                            if not q:
                                continue
                            if q[0] == 'newmtl':
                                name = q[1]
                                mats[name] = (0.6, 0.6, 0.6)
                            elif q[0] == 'Kd' and name:
                                mats[name] = tuple(float(x) for x in q[1:4])
                except OSError:
                    pass
            elif p[0] == 'usemtl':
                cur = p[1]
            elif p[0] == 'f':
                idx = []
                for tok in p[1:]:
                    a = tok.split('/')
                    vi = int(a[0])
                    vi = vi - 1 if vi > 0 else len(verts) + vi
                    ni = None
                    if len(a) > 2 and a[2]:
                        ni = int(a[2])
                        ni = ni - 1 if ni > 0 else len(norms) + ni
                    idx.append((vi, ni))
                faces.append((cur, idx))
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    swap = (max(xs) - min(xs)) > (max(zs) - min(zs))
    length = max(max(xs) - min(xs), max(zs) - min(zs))
    sc = target_len / length
    cx, cz, y0 = (max(xs) + min(xs)) / 2, (max(zs) + min(zs)) / 2, min(ys)

    def tf(v):
        x, y, z = (v[0] - cx) * sc, (v[1] - y0) * sc, (v[2] - cz) * sc
        return (z, y, -x) if swap else (x, y, z)

    def classify(name, kd):
        n = (name or "").lower()
        if any(k in n for k in ("glass", "window", "windshield")):
            return GLASS
        if any(k in n for k in ("tire", "tyre", "rubber")):
            return TIRE
        if any(k in n for k in ("chrome", "metal", "rim", "alloy", "steel")):
            return (kd[0], kd[1], kd[2], 0.7)
        if any(k in n for k in ("tail", "brake")):
            return TAIL
        if any(k in n for k in ("head", "lamp", "light")):
            return HEAD
        if any(k in n for k in ("paint", "body", "carpaint", "exterior")):
            return PAINT
        return (kd[0], kd[1], kd[2], 1.0)

    mesh = Mesh()
    for name, idx in faces:
        col = classify(name, mats.get(name, (0.5, 0.5, 0.5)))
        pts = [tf(verts[i]) for i, _ in idx]
        fn = v_norm(v_cross(v_sub(pts[1], pts[0]), v_sub(pts[2], pts[0])))
        ns = []
        for (_, ni) in idx:
            if ni is not None and ni < len(norms):
                n = norms[ni]
                n = (n[2], n[1], -n[0]) if swap else n
                ns.append(n)
            else:
                ns.append(fn)
        for i in range(1, len(pts) - 1):
            mesh.tris.append(((pts[0], ns[0], col), (pts[i], ns[i], col), (pts[i + 1], ns[i + 1], col)))
    return dict(body=mesh.compile(), spin=None, static=None, rw=0.34, wheels=[], L=target_len, W=0.9)


def build_assets():
    A = {}
    for name in CAR_SPECS:
        A["car_" + name] = build_car_model(name)
    A["truck"] = build_truck_model()
    A["barrier"] = build_barrier()
    A["cone"] = build_cone()
    A.update(build_trees_dict())
    A["lamp"] = build_lamp()
    A["rail"] = build_rail()
    A["sky"] = build_sky()
    obj = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "player_car.obj")
    if os.path.exists(obj):
        try:
            A["player"] = load_obj_model(obj)
            print("Loaded custom player model:", obj)
        except Exception as e:
            print("Could not load", obj, "-", e)
    return A


def build_trees_dict():
    t = build_trees()
    return {"conifers": t["conifer"], "leafy": t["leafy"], "bush": t["bush"], "rock": t["rock"]}


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def draw_vehicle(model, x, z, paint, yaw=0.0, pitch=0.0, roll=0.0, wheel_ang=0.0,
                 steer_deg=0.0, brake=0.0):
    SH.paint(paint)
    SH.brake(brake)
    glPushMatrix()
    glTranslatef(x, 0.0, z)
    glRotatef(yaw, 0, 1, 0)
    glRotatef(pitch, 1, 0, 0)
    glRotatef(roll, 0, 0, 1)
    glCallList(model['body'])
    deg = math.degrees(wheel_ang)
    for (wx, wz, side, front) in model['wheels']:
        glPushMatrix()
        glTranslatef(wx, model['rw'], wz)
        if front:
            glRotatef(steer_deg, 0, 1, 0)
        if side < 0:
            glRotatef(180, 0, 1, 0)
        glCallList(model['static'])
        glRotatef(-deg if side > 0 else deg, 1, 0, 0)
        glCallList(model['spin'])
        glPopMatrix()
    glPopMatrix()
    SH.brake(0.0)


def draw_blob(x, z, w, l, alpha):
    """Soft contact shadow under a vehicle."""
    if alpha <= 0.01:
        return
    glBegin(GL_TRIANGLE_FAN)
    glColor4f(0, 0, 0, alpha)
    glVertex3f(x - 0.25, 0.03, z - 0.2)
    glColor4f(0, 0, 0, 0)
    for k in range(17):
        a = 2 * math.pi * k / 16
        glVertex3f(x - 0.25 + math.cos(a) * w * 0.62, 0.03, z - 0.2 + math.sin(a) * l * 0.60)
    glEnd()


def begin_2d():
    SH.off()
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    glOrtho(0, WIDTH, 0, HEIGHT, -1, 1)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()


def end_2d():
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)
    glPopMatrix()
    glDisable(GL_BLEND)
    glEnable(GL_DEPTH_TEST)
    SH.restore()


def draw_rect(x, y, w, h, rgba):
    glDisable(GL_TEXTURE_2D)
    glColor4f(*rgba)
    glBegin(GL_QUADS)
    glVertex2f(x, y)
    glVertex2f(x + w, y)
    glVertex2f(x + w, y + h)
    glVertex2f(x, y + h)
    glEnd()


def draw_text(font, text, x, y, color=(255, 255, 255), center=False):
    surf = font.render(text, True, color)
    w, h = surf.get_size()
    data = pygame.image.tostring(surf, "RGBA", True)
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
    if center:
        x -= w / 2
    glEnable(GL_TEXTURE_2D)
    glColor4f(1, 1, 1, 1)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 0); glVertex2f(x, y)
    glTexCoord2f(1, 0); glVertex2f(x + w, y)
    glTexCoord2f(1, 1); glVertex2f(x + w, y + h)
    glTexCoord2f(0, 1); glVertex2f(x, y + h)
    glEnd()
    glDisable(GL_TEXTURE_2D)
    glDeleteTextures([tex])
    return w, h


# ----------------------------------------------------------------------------
# Sound: a real-time synthesised race engine (no audio files needed)
# ----------------------------------------------------------------------------
def _fft(x):
    n = len(x)
    if n == 1:
        return x
    ev, od = _fft(x[0::2]), _fft(x[1::2])
    h = n // 2
    out = [0j] * n
    for k in range(h):
        t = cmath.exp(-2j * math.pi * k / n) * od[k]
        out[k] = ev[k] + t
        out[k + h] = ev[k] - t
    return out


class EngineSynth:
    """
    Flat-plane V8 model.  One engine cycle (2 crank revolutions) is stored as a
    wavetable per RPM and per load.  Firing orders (every 8th order of the
    cycle) form the pulse train, the other orders add cylinder-to-cylinder
    lumpiness, and the whole spectrum is shaped by exhaust/intake resonances.
    Playing the table at rpm/120 cycles per second gives the pitch; tables at
    neighbouring RPMs are cross-faded in the angle domain, so they stay in phase.
    """
    NT = 1024
    RPMS = [1000, 1900, 2900, 4100, 5400, 6800, 8400]
    FORMANTS = [(110, 3.0, 0.9), (240, 4.0, 1.0), (520, 5.0, 0.8),
                (980, 6.0, 0.7), (1900, 6.0, 0.6), (3300, 5.0, 0.4)]

    def __init__(self, rate=22050, seed=11):
        self.rate = rate
        self.rng = random.Random(seed)
        self.tab_on = [self._table(r, 1.0) for r in self.RPMS]
        self.tab_off = [self._table(r, 0.0) for r in self.RPMS]
        self.phase = 0.0
        self.rpm = 1000.0
        self.thr_s = 0.0
        self.nz = 0.0
        self.nz2 = 0.0
        self.wph = 0.0
        self.ov = []
        self.cut = 0.0          # fuel cut (seconds left)
        self.blip = 0.0         # throttle blip on downshift (seconds left)
        self.lift = 0.0         # overrun window after lifting off
        self.lim_t = 0.0
        self.prev_thr = 0.0
        self.pops = [self._pop_wave() for _ in range(5)]
        self.clunk = self._clunk_wave()
        self.events = []

    # ---- table / sample construction -----------------------------------
    def _table(self, rpm_t, load):
        N = self.NT
        fc = rpm_t / 120.0
        mmax = max(8, min(200, int(7500.0 / fc)))
        rng = random.Random(int(rpm_t) * 7 + int(load * 3))
        irr = 0.10 + 0.14 * (1.0 - rpm_t / 8400.0)
        X = [0j] * N
        for m in range(1, mmax + 1):
            f = m * fc
            E = 0.0
            for fr, q, a in self.FORMANTS:
                E += a / (1.0 + ((f - fr) / (fr / q)) ** 2)
            hf = 1.0 / (1.0 + (f / (1500.0 + 2000.0 * load)) ** 2)
            if m % 8 == 0:                                   # firing orders
                amp = (1.0 / (m / 8.0) ** 0.8) * (0.30 + E) * (0.5 + 0.5 * load)
                ph = 0.0
            else:                                            # lumpiness
                amp = irr * (m ** -0.5) * (0.3 + E) * (3.0 if m < 8 else 1.0)
                ph = rng.uniform(0, 2 * math.pi)
            X[m] = cmath.rect(amp * hf, ph)
        y = _fft([c.conjugate() for c in X])
        t = [-v.imag for v in y]
        peak = max(abs(v) for v in t) or 1.0
        t = [v / peak for v in t]
        t.append(t[0])
        return t

    def _pop_wave(self):
        n = int(self.rate * 0.14)
        r = self.rng
        hp, sm = 0.0, 0.0
        out = []
        f0 = 60 + 40 * r.random()
        for i in range(n):
            t = i / self.rate
            hp = r.uniform(-1, 1) - hp * 0.35
            sm += (hp - sm) * 0.45                      # soften the crack
            s = sm * math.exp(-t * 45.0) * 0.55 + math.sin(2 * math.pi * f0 * t) * math.exp(-t * 26.0) * 0.8
            out.append(s)
        return out

    def _clunk_wave(self):
        n = int(self.rate * 0.12)
        r = random.Random(3)
        return [(math.sin(2 * math.pi * 95 * i / self.rate) * 0.7 + r.uniform(-1, 1) * 0.3 * math.exp(-i / self.rate * 90))
                * math.exp(-i / self.rate * 38.0) for i in range(n)]

    # ---- events (called from any thread) ---------------------------------
    def event(self, kind, amp=1.0):
        self.events.append((kind, amp))

    def _overlay(self, wave, offset, amp):
        need = offset + len(wave)
        if len(self.ov) < need:
            self.ov.extend([0.0] * (need - len(self.ov)))
        for j, v in enumerate(wave):
            self.ov[offset + j] += v * amp

    def _handle_events(self):
        while self.events:
            kind, amp = self.events.pop(0)
            if kind == 'pop':
                self._overlay(self.rng.choice(self.pops), int(self.rng.random() * 600), amp)
            elif kind == 'up':
                self.cut = 0.10
                self._overlay(self.clunk, int(self.rate * 0.09), 0.5)
                self._overlay(self.rng.choice(self.pops), int(self.rate * 0.10), 0.7 * amp)
            elif kind == 'down':
                self.blip = 0.16
                self.lift = 0.0
                self._overlay(self.clunk, int(self.rate * 0.02), 0.45)
                self._overlay(self.rng.choice(self.pops), int(self.rate * 0.12), 0.9 * amp)

    # ---- the synthesiser ------------------------------------------------
    def render(self, n, rpm, thr, speed, level):
        rate, NT = self.rate, self.NT
        dt = n / rate
        self._handle_events()
        rpm0, rpm1 = self.rpm, rpm
        self.rpm = rpm1

        if self.blip > 0:
            thr = max(thr, 0.85)
            self.blip -= dt
        if self.prev_thr > 0.6 and thr < 0.2 and rpm1 > 4500:
            self.lift = 0.9
        self.prev_thr = thr
        self.thr_s += (thr - self.thr_s) * 0.35
        ts = self.thr_s

        # overrun backfire pops
        if self.lift > 0:
            self.lift -= dt
            if self.rng.random() < 0.20:
                self.events.append(('pop', 0.5 + 0.4 * self.rng.random()))
        elif ts < 0.1 and rpm1 > 5200 and self.rng.random() < 0.10:
            self.events.append(('pop', 0.35))

        # blend tables
        R = self.RPMS
        rp = clamp(0.5 * (rpm0 + rpm1), R[0], R[-1] - 1.0)
        i = 0
        while i < len(R) - 2 and rp >= R[i + 1]:
            i += 1
        w = (rp - R[i]) / (R[i + 1] - R[i])
        won = ts ** 0.7
        woff = 1.0 - won
        a0, a1, a2, a3 = (1 - w) * won, w * won, (1 - w) * woff, w * woff
        bt = [a * a0 + b * a1 + c * a2 + d * a3 for a, b, c, d in
              zip(self.tab_on[i], self.tab_on[i + 1], self.tab_off[i], self.tab_off[i + 1])]

        rf = clamp(rp / 8400.0, 0.0, 1.0)
        gA = level * (0.30 + 0.70 * (0.35 + 0.65 * ts)) * (0.6 + 0.4 * rf)
        gN = level * (0.03 + 0.10 * ts) * rf
        gW = level * 0.035 * clamp(speed / 50.0, 0.0, 1.0)
        winc = speed * 22.0 / rate

        ph = self.phase
        inc0 = rpm0 / 120.0 / rate
        dinc = (rpm1 - rpm0) / 120.0 / rate / n
        nz, nz2, wph = self.nz, self.nz2, self.wph
        rnd = self.rng.random
        sin = math.sin
        out = [0.0] * n
        for k in range(n):
            ph += inc0 + dinc * k
            if ph >= 1.0:
                ph -= 1.0
            x = ph * NT
            j = int(x)
            s = bt[j] + (bt[j + 1] - bt[j]) * (x - j)
            nz += (rnd() - 0.5 - nz) * 0.25
            nz2 += (nz - nz2) * 0.08
            wph += winc
            if wph >= 1.0:
                wph -= 1.0
            out[k] = s * gA + (nz2 * 3.0 + (nz - nz2) * 0.5) * gN + sin(6.2831853 * wph) * gW
        self.phase, self.nz, self.nz2, self.wph = ph, nz, nz2, wph

        # fuel cut (upshift) and rev limiter
        if self.cut > 0:
            self.cut -= dt
            out = [v * 0.22 for v in out]
        if rpm1 >= 8200 and ts > 0.5:
            lt = self.lim_t
            out = [v * (0.15 if ((lt + k / rate) * 17.0) % 1.0 > 0.6 else 1.0) for k, v in enumerate(out)]
            self.lim_t += dt

        m = min(n, len(self.ov))
        for k in range(m):
            out[k] += self.ov[k] * level
        del self.ov[:m]

        tanh = math.tanh
        return array.array('h', [int(tanh(v * 1.4) * 24000) for v in out])


def _loop_noise(rate, seconds, alpha, gain, seed, hp=False):
    rng = random.Random(seed)
    n = int(rate * seconds)
    fade = int(rate * 0.1)
    raw, y = [], 0.0
    for _ in range(n + fade):
        y += (rng.uniform(-1, 1) - y) * alpha
        raw.append(y * gain)
    if hp:
        lp, tmp = 0.0, []
        for v in raw:
            lp += (v - lp) * 0.05
            tmp.append(v - lp)
        raw = tmp
    for k in range(fade):
        wgt = k / fade
        raw[k] = raw[k] * wgt + raw[n + k] * (1 - wgt)
    return raw[:n]


class Audio:
    """Mixer front-end: engine stream (own thread) + wind / rumble / squeal loops + one-shots."""
    CHUNK = 1024

    def __init__(self):
        self.ok = False
        self.muted = False
        self.running = False
        self.engine_on = False
        self.active = False
        self.rpm = 1200.0
        self.thr = 0.0
        self.speed = 0.0
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(22050, -16, 1, 512)
            self.rate, _, self.chn = pygame.mixer.get_init()
            pygame.mixer.set_num_channels(14)
            pygame.mixer.set_reserved(4)
            self.synth = EngineSynth(self.rate)
            self.wind = self._snd(_loop_noise(self.rate, 1.0, 0.12, 2.4, 5, hp=True))
            self.rumble = self._snd(_loop_noise(self.rate, 1.0, 0.03, 5.0, 6))
            self.squeal = self._snd(self._squeal())
            self.crash_snd = self._snd(self._crash())
            self.whoosh_snd = self._snd(self._whoosh())
            self.ech = pygame.mixer.Channel(0)
            self.wch, self.rch, self.sch = (pygame.mixer.Channel(1), pygame.mixer.Channel(2),
                                            pygame.mixer.Channel(3))
            for ch, snd in ((self.wch, self.wind), (self.rch, self.rumble), (self.sch, self.squeal)):
                ch.set_volume(0.0)
                ch.play(snd, loops=-1)
            self.running = True
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            self.ok = True
        except Exception as e:                       # pragma: no cover
            print("Audio disabled:", e)

    # ---- sample helpers --------------------------------------------------
    def _bytes(self, data):
        if self.chn == 2:
            data = array.array('h', [v for s in data for v in (s, s)])
        return data.tobytes()

    def _snd(self, samples):
        data = array.array('h', [int(clamp(s, -1.0, 1.0) * 20000) for s in samples])
        return pygame.mixer.Sound(buffer=self._bytes(data))

    def _squeal(self):
        r, n = self.rate, self.rate
        rng = random.Random(9)
        out = []
        for i in range(n):
            t = i / r
            s = (0.50 * math.sin(2 * math.pi * 940 * t + 2.0 * math.sin(2 * math.pi * 6 * t)) +
                 0.35 * math.sin(2 * math.pi * 1410 * t + 1.5 * math.sin(2 * math.pi * 9 * t)) +
                 0.20 * math.sin(2 * math.pi * 2230 * t + 1.0 * math.sin(2 * math.pi * 4 * t)) +
                 0.25 * rng.uniform(-1, 1))
            out.append(s * 0.55)
        return out

    def _crash(self):
        r = self.rate
        rng = random.Random(7)
        n = int(r * 1.5)
        glass = [(rng.uniform(0.05, 0.9), rng.uniform(0.2, 0.5)) for _ in range(14)]
        out = []
        for i in range(n):
            t = i / r
            s = rng.uniform(-1, 1) * math.exp(-t * 7.0) * 0.9
            s += 0.8 * math.sin(2 * math.pi * 52 * t) * math.exp(-t * 7.0)
            for f, a in ((410, 0.35), (833, 0.25), (1270, 0.18)):
                s += a * math.sin(2 * math.pi * f * t) * math.exp(-t * 9.0)
            for (gt, ga) in glass:
                d = t - gt
                if 0 <= d < 0.05:
                    s += rng.uniform(-1, 1) * ga * math.exp(-d * 90.0)
            out.append(s * 0.8)
        return out

    def _whoosh(self):
        r = self.rate
        rng = random.Random(4)
        n = int(r * 0.7)
        y, out = 0.0, []
        for i in range(n):
            t = i / r
            a = 0.55 * math.exp(-t * 5.0) + 0.03
            y += (rng.uniform(-1, 1) - y) * a
            env = min(1.0, t / 0.05) * math.exp(-t * 5.5)
            out.append(y * env * 2.2)
        return out

    # ---- engine thread -----------------------------------------------------
    def _run(self):
        try:
            gain = 0.0
            ch = self.ech
            n = self.CHUNK
            silence = pygame.mixer.Sound(buffer=self._bytes(array.array('h', [0] * n)))
            while self.running:
                busy = ch.get_busy()
                if busy and ch.get_queue() is not None:
                    time.sleep(0.003)
                    continue
                target = 1.0 if (self.engine_on and not self.muted) else 0.0
                gain += (target - gain) * 0.3
                if gain < 0.004 and target == 0.0:
                    snd = silence
                else:
                    data = self.synth.render(n, self.rpm, self.thr, self.speed, 0.55 * gain)
                    snd = pygame.mixer.Sound(buffer=self._bytes(data))
                if not busy:
                    ch.play(snd)
                else:
                    ch.queue(snd)
        except Exception as e:                       # pragma: no cover
            print("Engine audio stopped:", e)

    # ---- public API (main thread) -------------------------------------------
    def update(self, rpm, throttle, speed, active, engine_on, slip=0.0, shoulder=0.0):
        if not self.ok:
            return
        self.rpm = clamp(rpm * 1.2, 1000.0, 8600.0)      # race engines scream a bit higher
        self.thr = throttle
        self.speed = speed
        self.engine_on = engine_on and active
        on = active and not self.muted
        sp = clamp(speed / 60.0, 0.0, 1.0)
        self.wch.set_volume(sp * 0.50 if on else 0.0)
        self.rch.set_volume(sp * (0.30 + 0.70 * shoulder) * 0.7 if on else 0.0)
        self.sch.set_volume(clamp(slip, 0.0, 1.0) * 0.45 if on else 0.0)

    def shift(self, up):
        if self.ok and not self.muted:
            self.synth.event('up' if up else 'down', 1.0)

    def crash(self):
        if self.ok and not self.muted:
            self.crash_snd.play()

    def whoosh(self, vol):
        if self.ok and not self.muted and vol > 0.05:
            ch = self.whoosh_snd.play()
            if ch:
                ch.set_volume(clamp(vol, 0.0, 1.0) * 0.8)

    def shutdown(self):
        self.running = False


# ----------------------------------------------------------------------------
# Game
# ----------------------------------------------------------------------------
class Game:
    MENU_ITEMS = ["START GAME", "HOW TO PLAY", "QUIT"]

    def __init__(self, audio):
        self.audio = audio
        self.high_score = 0
        self.paused = False
        self.state = "menu"
        self.menu_index = 0
        self.particles = []
        self.reset()

    # ---- menu helpers ----------------------------------------------------
    @staticmethod
    def button_rect(i):
        return 70, HEIGHT / 2 - 10 - i * 76, 380, 58

    def button_at(self, mx, my):
        my = HEIGHT - my
        for i in range(len(self.MENU_ITEMS)):
            x, y, w, h = self.button_rect(i)
            if x <= mx <= x + w and y <= my <= y + h:
                return i
        return None

    def start_game(self):
        self.reset()
        self.speed = 0.0
        self.gear = 0
        self.rpm = 1000.0
        self.paused = False
        self.state = "playing"

    def go_to_menu(self):
        if self.state == "playing":
            self.high_score = max(self.high_score, int(self.dist))
        self.reset()
        self.paused = False
        self.state = "menu"

    def activate(self, i):
        if i == 0:
            self.start_game()
        elif i == 1:
            self.state = "controls"
        else:
            return True
        return False

    # ---- state -------------------------------------------------------------
    def reset(self):
        self.dist = 0.0
        self.x = 0.0
        self.vx = 0.0
        self.steer = 0.0
        self.speed = 20.0
        self.gear = 1
        self.shift_t = 0.0
        self.rpm = 2500.0
        self.accel = 0.0
        self.pitch = 0.0
        self.throttle = 0.0
        self.braking = 0.0
        self.obstacles = []
        self.next_spawn = 90.0
        self.last_free = 1
        self.crashed = False
        self.crash_time = 0.0
        self.crash_vx = 0.0
        self.spin = 0.0
        self.time = 0.0
        self.wheel_ang = 0.0
        self.cam_x = 0.0
        self.particles = []
        self.shake = 0.0
        self.slip = 0.0
        self.shoulder = 0.0

    # ---- traffic -----------------------------------------------------------
    def spawn_row(self):
        choices = [l for l in range(3) if abs(l - self.last_free) <= 1]
        free = random.choice(choices)
        self.last_free = free
        others = [l for l in range(3) if l != free]
        filled = [l for l in others if random.random() < 0.65]
        if not filled:
            filled = [random.choice(others)]
        z = -self.next_spawn
        for lane in filled:
            kind = random.choices(["car", "truck", "barrier", "cones"], [50, 10, 22, 18])[0]
            o = {"kind": kind, "x": LANES[lane], "z": z, "speed": 0.0, "travel": 0.0,
                 "paint": random.choice(TRAFFIC_PAINTS), "model": random.choice(list(CAR_SPECS)),
                 "passed": False}
            if kind == "car":
                sp = CAR_SPECS[o["model"]]
                o.update(w=sp['W'] * 2 + 0.05, l=sp['L'], speed=random.uniform(8, 13))
            elif kind == "truck":
                o.update(w=2.45, l=9.0, speed=random.uniform(6, 10))
            elif kind == "barrier":
                o.update(w=2.7, l=0.9)
            else:
                o.update(w=2.6, l=0.9)
            self.obstacles.append(o)
        diff = max(0.6, 1.0 - self.dist / 14000.0)
        gap = (max(self.speed, 20.0) * random.uniform(1.0, 1.7) + 12.0) * diff
        self.next_spawn += gap

    # ---- particles ---------------------------------------------------------
    def emit_smoke(self, x, z, n=1, big=1.0):
        for _ in range(n):
            self.particles.append(dict(kind="smoke", x=x + random.uniform(-0.2, 0.2), y=0.15, z=z,
                                       vx=random.uniform(-0.8, 0.8), vy=random.uniform(0.4, 1.2),
                                       vz=random.uniform(2.0, 6.0), life=0.0,
                                       max=random.uniform(0.8, 1.6), size=random.uniform(0.35, 0.6) * big))

    def emit_sparks(self, x, y, z, n=12):
        for _ in range(n):
            self.particles.append(dict(kind="spark", x=x, y=y, z=z,
                                       vx=random.uniform(-5, 5), vy=random.uniform(1, 6),
                                       vz=random.uniform(-6, 6), life=0.0,
                                       max=random.uniform(0.25, 0.6), size=1.0))

    def update_particles(self, dt):
        alive = []
        for p in self.particles:
            p['life'] += dt
            if p['life'] >= p['max']:
                continue
            p['x'] += p['vx'] * dt
            p['y'] += p['vy'] * dt
            p['z'] += p['vz'] * dt
            if p['kind'] == "spark":
                p['vy'] -= 14.0 * dt
                if p['y'] < 0.02:
                    p['y'] = 0.02
                    p['vy'] = abs(p['vy']) * 0.3
            else:
                p['size'] += dt * 1.4
            alive.append(p)
        self.particles = alive[-260:]

    # ---- simulation --------------------------------------------------------
    def update(self, dt, keys):
        self.time += dt
        if self.state != "playing":
            self.dist += 20.0 * dt
            self.wheel_ang += 20.0 * dt / 0.34
            return
        if self.paused:
            return

        pz = -self.dist
        self.update_particles(dt)

        if self.crashed:
            self.speed = max(0.0, self.speed - 22.0 * dt)
            self.dist += self.speed * dt
            self.x += self.crash_vx * dt
            self.x = clamp(self.x, -5.0, 5.0)
            self.crash_time += dt
            self.spin += 420.0 * dt * clamp(self.speed / 12.0 + 0.15, 0, 1) * (1 if self.crash_vx >= 0 else -1)
            self.wheel_ang += self.speed * dt / WR
            self.rpm += (1200 - self.rpm) * dt * 3
            self.slip = 0.0
            self.shoulder = 0.0
            self.shake = max(0.0, self.shake - dt * 1.5)
            if self.speed > 3 and random.random() < 0.6:
                self.emit_smoke(self.x, pz, 1, 1.4)
            return

        left = keys[K_a] or keys[K_LEFT]
        right = keys[K_d] or keys[K_RIGHT]
        up = keys[K_w] or keys[K_UP]
        down = keys[K_s] or keys[K_DOWN]
        throttle = 1.0 if up else 0.0
        brake = 1.0 if down else 0.0
        self.throttle += (throttle - self.throttle) * min(1.0, dt * 8)
        self.braking = brake

        # ---- drivetrain
        self.shift_t = max(0.0, self.shift_t - dt)
        ratio = GEARS[self.gear] * FINAL
        rpm = max(1000.0, self.speed / WR * ratio * 30.0 / math.pi)
        if self.shift_t <= 0:
            if rpm > 6400 and self.gear < 5:
                self.gear += 1
                self.shift_t = 0.28
                self.audio.shift(True)
            elif rpm < 2300 and self.gear > 0:
                self.gear -= 1
                self.shift_t = 0.2
                self.audio.shift(False)
        ratio = GEARS[self.gear] * FINAL
        rpm = max(1000.0, self.speed / WR * ratio * 30.0 / math.pi)
        torque = TMAX * max(0.12, 1.0 - 0.85 * ((rpm - 4800.0) / 4800.0) ** 2)
        if rpm >= 7000:
            torque = 0.0
        if self.shift_t > 0:
            torque *= 0.1
        a_raw = self.throttle * torque * ratio * 0.88 / WR / MASS
        a = min(a_raw, 8.8)
        a -= 0.000288 * self.speed * self.speed + 0.147
        if brake and self.speed > 0:
            a -= 10.5
        elif not up:
            a -= 1.1
        old = self.speed
        self.speed = max(0.0, self.speed + a * dt)
        if self.speed > 0:
            self.accel += ((self.speed - old) / dt - self.accel) * min(1.0, dt * 6)
        else:
            self.accel += (0.0 - self.accel) * min(1.0, dt * 6)
        self.rpm += (rpm - self.rpm) * min(1.0, dt * 10)
        self.dist += self.speed * dt
        self.wheel_ang += self.speed * dt / WR

        # ---- steering & lateral dynamics
        target = (1.0 if right else 0.0) - (1.0 if left else 0.0)
        self.steer += (target - self.steer) * min(1.0, dt * 7)
        grip = clamp(self.speed / 6.0, 0.0, 1.0)
        vmax = 9.0 - 3.2 * clamp(self.speed / 55.0, 0.0, 1.0)
        self.vx += (self.steer * vmax * grip - self.vx) * min(1.0, dt * (4.5 - 1.5 * clamp(self.speed / 55.0, 0, 1)))
        self.x += self.vx * dt
        # shoulder & guard rail
        if abs(self.x) > 4.3:
            self.speed = max(0.0, self.speed - 4.0 * dt)
            if random.random() < 0.5:
                self.emit_smoke(self.x + (0.9 if self.x > 0 else -0.9), pz + 1.4, 1, 0.8)
        if abs(self.x) > 5.0:
            self.x = math.copysign(5.0, self.x)
            if self.vx * self.x > 0:
                self.vx = 0.0
            self.speed = max(0.0, self.speed - 12.0 * dt)
            self.emit_sparks(self.x + math.copysign(0.9, self.x), 0.4, pz, 3)

        # ---- tyre smoke
        rear_l, rear_r = self.x - 0.8, self.x + 0.8
        if a_raw > 8.8 and self.speed < 14 and throttle:
            for xx in (rear_l, rear_r):
                if random.random() < 0.7:
                    self.emit_smoke(xx, pz + 1.5, 1)
        if brake and self.speed > 28 and random.random() < 0.4:
            for xx in (rear_l, rear_r):
                self.emit_smoke(xx, pz + 1.5, 1)
        if abs(self.vx) > 6.0 and self.speed > 30 and random.random() < 0.4:
            self.emit_smoke(self.x + (0.8 if self.vx < 0 else -0.8), pz + 1.5, 1)

        # ---- tyre slip & surface (drives squeal / rumble sounds)
        wheelspin = 0.8 if (a_raw > 8.8 and self.speed < 16 and throttle) else 0.0
        braking_slip = 0.7 * clamp((self.speed - 25.0) / 30.0, 0, 1) if brake else 0.0
        cornering = clamp((abs(self.vx) - 5.2) / 3.0, 0, 1) * clamp((self.speed - 20.0) / 20.0, 0, 1)
        self.slip += (max(wheelspin, braking_slip, cornering) - self.slip) * min(1.0, dt * 10)
        self.shoulder = 1.0 if abs(self.x) > 4.3 else 0.0

        # ---- body motion
        self.pitch += (clamp(self.accel * 0.30, -3.5, 3.0) - self.pitch) * min(1.0, dt * 6)

        # ---- traffic
        while self.next_spawn < self.dist + SPAWN_DIST:
            self.spawn_row()
        for o in self.obstacles:
            o["z"] -= o["speed"] * dt
            o["travel"] += o["speed"] * dt
        for o in self.obstacles:
            if not o["passed"] and o["z"] > pz:
                o["passed"] = True
                lat = abs(o["x"] - self.x)
                if lat < 6.5:
                    closing = max(0.0, self.speed - o["speed"])
                    self.audio.whoosh(clamp(closing / 45.0, 0, 1) * (1.0 - lat / 7.0))
        self.obstacles = [o for o in self.obstacles if o["z"] < pz + 60]

        # ---- collisions
        pw, pl = 1.85, 4.4
        for o in self.obstacles:
            if abs(o["x"] - self.x) < (o["w"] + pw) / 2 and abs(o["z"] - pz) < (o["l"] + pl) / 2:
                self.crashed = True
                self.crash_vx = (self.x - o["x"]) * 2.5 + random.uniform(-1.5, 1.5)
                self.speed = max(self.speed * 0.8, 6.0)
                self.shake = 1.0
                self.high_score = max(self.high_score, int(self.dist))
                self.emit_sparks(self.x, 0.6, pz - 2.0, 40)
                self.emit_smoke(self.x, pz - 2.0, 14, 2.0)
                self.audio.crash()
                break

    # ---- rendering ---------------------------------------------------------
    def draw_scene(self):
        pz = -self.dist
        playing = self.state == "playing"

        glViewport(0, 0, WIDTH, HEIGHT)
        fov = 58.0 + min(self.speed, 70.0) / 70.0 * 16.0
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(fov, ASPECT, 0.3, 420.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        # ---- camera (everything is drawn relative to the player's z)
        if playing:
            self.cam_x += (self.x * 0.55 - self.cam_x) * 0.08
            sx = sy = 0.0
            if self.shake > 0:
                sx = math.sin(self.time * 63) * 0.22 * self.shake
                sy = math.sin(self.time * 71) * 0.16 * self.shake
            elif self.speed > 30:
                sy = math.sin(self.time * 38) * 0.006 * (self.speed - 30)
            cam = (self.cam_x + sx, 3.2 + self.speed * 0.004 + sy, 8.0 + self.speed * 0.03)
            tgt = (self.x * 0.75, 1.1, -16.0)
        else:
            a = math.sin(self.time * 0.35) * 0.95
            cam = (self.x + math.sin(a) * 9.5, 2.6 + math.sin(self.time * 0.5) * 0.5, math.cos(a) * 9.5)
            tgt = (self.x - 2.4, 1.0, 0.0)
        gluLookAt(cam[0], cam[1], cam[2], tgt[0], tgt[1], tgt[2], 0, 1, 0)

        raw = glGetFloatv(GL_MODELVIEW_MATRIX)
        try:
            flat = [float(v) for row in raw for v in row]
        except TypeError:
            flat = [float(v) for v in raw]
        M = lambda i, j: flat[i * 4 + j]
        invview = [M(r, c) for c in range(3) for r in range(3)]
        right = (M(0, 0), M(1, 0), M(2, 0))
        upv = (M(0, 1), M(1, 1), M(2, 1))

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # ---- sky
        if SH.ok:
            SH.use(SH.sky)
            SH.f3("uSunDir", *SUN_DIR)
            SH.f1("uTime", self.time)
            glDisable(GL_DEPTH_TEST)
            glDepthMask(GL_FALSE)
            glPushMatrix()
            glTranslatef(*cam)
            glCallList(ASSETS["sky"])
            glPopMatrix()
            glDepthMask(GL_TRUE)
            glEnable(GL_DEPTH_TEST)
            SH.use(SH.main)
            SH.m3("uInvView", invview)
            SH.f3("uCamPos", *cam)
            SH.f3("uSunDir", *SUN_DIR)
            SH.f1("uTime", self.time)
            SH.f1("uZOff", pz % ZMOD)
            SH.f2("uFog", 70.0, 250.0)
            SH.surf(0)
            SH.brake(0.0)
        else:
            glClearColor(0.6, 0.7, 0.85, 1)

        self.draw_ground()
        self.draw_scenery(pz)
        self.draw_traffic(pz)

        # ---- player
        pm = ASSETS.get("player") or ASSETS["car_sport"]
        yaw = -math.degrees(math.atan2(self.vx, max(self.speed, 6.0))) * 0.85 + self.spin
        roll = self.vx * 0.35 + (math.sin(self.spin * 0.02) * 4 if self.crashed else 0)
        pitch = self.pitch if not self.crashed else 0.0
        draw_vehicle(pm, self.x, 0.0, PLAYER_PAINT, yaw, pitch, roll, self.wheel_ang,
                     -self.steer * 20.0, 1.0 if (self.braking and not self.crashed) else 0.0)

        # ---- soft shadows + particles (fixed pipeline)
        SH.off()
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        draw_blob(self.x, 0.0, 2.1, 4.9, 0.55)
        for o in self.obstacles:
            rz = o["z"] - pz
            fade = 1.0 - smoothstep(70.0, 230.0, -rz)
            if o["kind"] == "car":
                draw_blob(o["x"], rz, o["w"] + 0.3, o["l"] + 0.5, 0.5 * fade)
            elif o["kind"] == "truck":
                draw_blob(o["x"], rz, 2.8, 9.4, 0.5 * fade)
            else:
                draw_blob(o["x"], rz, o["w"], 1.2, 0.35 * fade)
        self.draw_particles(pz, right, upv)
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)
        SH.restore()

    def draw_ground(self):
        z0, z1 = -DRAW_DIST - 20.0, 50.0
        glColor4f(0.5, 0.5, 0.5, 1.0)
        glNormal3f(0, 1, 0)
        SH.surf(1)
        glBegin(GL_QUADS)
        glVertex3f(-ROAD_HALF, 0, z0); glVertex3f(ROAD_HALF, 0, z0)
        glVertex3f(ROAD_HALF, 0, z1); glVertex3f(-ROAD_HALF, 0, z1)
        glEnd()
        SH.surf(3)
        glBegin(GL_QUADS)
        for a, b in ((-5.3, -ROAD_HALF), (ROAD_HALF, 5.3)):
            glVertex3f(a, -0.01, z0); glVertex3f(b, -0.01, z0)
            glVertex3f(b, -0.01, z1); glVertex3f(a, -0.01, z1)
        glEnd()
        SH.surf(2)
        glBegin(GL_QUADS)
        for a, b in ((-420.0, -5.3), (5.3, 420.0)):
            glVertex3f(a, -0.03, z0); glVertex3f(b, -0.03, z0)
            glVertex3f(b, -0.03, z1); glVertex3f(a, -0.03, z1)
        glEnd()
        SH.surf(0)

    def draw_scenery(self, pz):
        far = pz - DRAW_DIST
        # guard rails + lamps
        seg = 8.0
        k0, k1 = int(math.floor(far / seg)), int(math.ceil((pz + 40) / seg))
        for k in range(k0, k1):
            z = k * seg - pz
            if hash01(k, 77) < 0.93:
                glPushMatrix(); glTranslatef(5.9, 0, z); glCallList(ASSETS["rail"]); glPopMatrix()
                glPushMatrix(); glTranslatef(-5.9, 0, z); glRotatef(180, 0, 1, 0)
                glTranslatef(0, 0, -seg); glCallList(ASSETS["rail"]); glPopMatrix()
            if k % 6 == 0:
                glPushMatrix(); glTranslatef(6.8, 0, z); glCallList(ASSETS["lamp"]); glPopMatrix()
        # trees, bushes, rocks
        sp = 10.0
        t0, t1 = int(math.floor(far / sp)), int(math.ceil((pz + 40) / sp))
        for i in range(t0, t1):
            for side, salt in ((-1, 1), (1, 2)):
                r = hash01(i, salt)
                if r > 0.82:
                    continue
                off = 9.0 + hash01(i, salt + 10) * 30.0
                zz = i * sp + hash01(i, salt + 30) * sp - pz
                sc = 0.8 + hash01(i, salt + 20) * 0.7
                kind = hash01(i, salt + 40)
                glPushMatrix()
                glTranslatef(side * off, 0, zz)
                glRotatef(hash01(i, salt + 50) * 360.0, 0, 1, 0)
                glScalef(sc, sc, sc)
                if kind < 0.45:
                    glCallList(ASSETS["conifers"][int(hash01(i, salt + 60) * 3) % 3])
                elif kind < 0.75:
                    glCallList(ASSETS["leafy"][int(hash01(i, salt + 60) * 3) % 3])
                elif kind < 0.9:
                    glCallList(ASSETS["bush"][0])
                else:
                    glCallList(ASSETS["rock"][int(hash01(i, salt + 60) * 2) % 2])
                glPopMatrix()
            # small roadside bushes / rocks close to the road
            if hash01(i, 5) < 0.5:
                side = 1 if hash01(i, 6) < 0.5 else -1
                glPushMatrix()
                glTranslatef(side * (6.9 + hash01(i, 7) * 2.0), 0, i * sp + 4.0 - pz)
                glScalef(0.7, 0.7, 0.7)
                glCallList(ASSETS["bush"][0] if hash01(i, 8) < 0.7 else ASSETS["rock"][0])
                glPopMatrix()

    def draw_traffic(self, pz):
        for o in self.obstacles:
            rz = o["z"] - pz
            if rz < -DRAW_DIST or rz > 40:
                continue
            k = o["kind"]
            if k == "car":
                m = ASSETS["car_" + o["model"]]
                draw_vehicle(m, o["x"], rz, o["paint"], wheel_ang=o["travel"] / m['rw'], brake=0.0)
            elif k == "truck":
                draw_vehicle(ASSETS["truck"], o["x"], rz, o["paint"], wheel_ang=o["travel"] / 0.52)
            elif k == "barrier":
                glPushMatrix(); glTranslatef(o["x"], 0, rz); glCallList(ASSETS["barrier"]); glPopMatrix()
            else:
                for dx in (-0.9, 0.0, 0.9):
                    glPushMatrix(); glTranslatef(o["x"] + dx, 0, rz); glCallList(ASSETS["cone"]); glPopMatrix()

    def draw_particles(self, pz, right, upv):
        for p in self.particles:
            t = p['life'] / p['max']
            z = p['z'] - pz
            if p['kind'] == "smoke":
                a = 0.32 * (1.0 - t)
                s = p['size']
                glBegin(GL_TRIANGLE_FAN)
                glColor4f(0.85, 0.85, 0.85, a)
                glVertex3f(p['x'], p['y'], z)
                glColor4f(0.85, 0.85, 0.85, 0.0)
                for k in range(9):
                    ang = 2 * math.pi * k / 8
                    c, sn = math.cos(ang) * s, math.sin(ang) * s
                    glVertex3f(p['x'] + right[0] * c + upv[0] * sn, p['y'] + right[1] * c + upv[1] * sn,
                               z + right[2] * c + upv[2] * sn)
                glEnd()
            else:
                glLineWidth(2.0)
                glBegin(GL_LINES)
                glColor4f(1.0, 0.8, 0.3, 1.0 - t)
                glVertex3f(p['x'], p['y'], z)
                glColor4f(1.0, 0.4, 0.1, 0.0)
                glVertex3f(p['x'] - p['vx'] * 0.04, p['y'] - p['vy'] * 0.04, z - p['vz'] * 0.04)
                glEnd()

    # ---- HUD ---------------------------------------------------------------
    def draw_hud(self, font, big, mid):
        if self.state == "menu":
            self.draw_menu(font, big)
        elif self.state == "controls":
            self.draw_controls(font, mid)
        else:
            self.draw_play_hud(font, big, mid)

    def draw_menu(self, font, big):
        begin_2d()
        draw_rect(0, 0, 520, HEIGHT, (0, 0, 0, 0.55))
        draw_rect(520, 0, 4, HEIGHT, (0.95, 0.75, 0.1, 0.9))
        draw_text(big, "INFINITE", 70, HEIGHT - 155, (255, 210, 40))
        draw_text(big, "RACER", 70, HEIGHT - 240, (235, 50, 50))
        draw_text(font, "Dodge the traffic. Go as far as you can.", 70, HEIGHT - 290, (210, 210, 215))
        pulse = 0.85 + 0.15 * math.sin(self.time * 5)
        for i, label in enumerate(self.MENU_ITEMS):
            x, y, w, h = self.button_rect(i)
            if i == self.menu_index:
                draw_rect(x - 6, y - 6, w + 12, h + 12, (1.0, 0.8, 0.1, 0.35 * pulse))
                draw_rect(x, y, w, h, (1.0, 0.80, 0.10, 0.95))
                color, text = (30, 30, 30), "> " + label
            else:
                draw_rect(x, y, w, h, (1, 1, 1, 0.12))
                color, text = (240, 240, 240), label
            th = font.size(text)[1]
            draw_text(font, text, x + 24, y + (h - th) / 2, color)
        if self.high_score > 0:
            draw_text(font, f"Best: {self.high_score} m", 70, 110, (255, 210, 40))
        draw_text(font, "Up/Down + Enter, or use the mouse", 70, 60, (170, 170, 175))
        end_2d()

    def draw_controls(self, font, mid):
        begin_2d()
        draw_rect(0, 0, WIDTH, HEIGHT, (0, 0, 0, 0.62))
        draw_text(mid, "HOW TO PLAY", WIDTH / 2, HEIGHT - 130, (255, 210, 40), center=True)
        rows = [("A / Left", "Steer left"), ("D / Right", "Steer right"), ("W / Up", "Throttle"),
                ("S / Down", "Brake"), ("P", "Pause"), ("M", "Mute"), ("ESC", "Pause, then back to menu")]
        y = HEIGHT - 215
        for key, action in rows:
            draw_rect(WIDTH / 2 - 300, y - 8, 190, 42, (1, 0.8, 0.1, 0.9))
            kw = font.size(key)[0]
            draw_text(font, key, WIDTH / 2 - 205 - kw / 2, y, (30, 30, 30))
            draw_text(font, action, WIDTH / 2 - 85, y, (240, 240, 240))
            y -= 52
        y -= 12
        for t in ("You have to hold the throttle: the car has real weight, gears and grip limits.",
                  "Brake early at high speed. Dodge cars, trucks, barriers and cones."):
            draw_text(font, t, WIDTH / 2, y, (190, 190, 195), center=True)
            y -= 36
        draw_text(font, "Press Enter / ESC or click to go back", WIDTH / 2, 40, (255, 255, 255), center=True)
        end_2d()

    def draw_play_hud(self, font, big, mid):
        begin_2d()
        # vignette
        k = 0.30 + 0.25 * clamp(self.speed / 60.0, 0, 1)
        edge = 170.0
        glBegin(GL_QUADS)
        glColor4f(0, 0, 0, k); glVertex2f(0, 0); glVertex2f(WIDTH, 0)
        glColor4f(0, 0, 0, 0); glVertex2f(WIDTH, edge); glVertex2f(0, edge)
        glColor4f(0, 0, 0, k); glVertex2f(0, HEIGHT); glVertex2f(WIDTH, HEIGHT)
        glColor4f(0, 0, 0, 0); glVertex2f(WIDTH, HEIGHT - edge); glVertex2f(0, HEIGHT - edge)
        glColor4f(0, 0, 0, k); glVertex2f(0, 0); glVertex2f(0, HEIGHT)
        glColor4f(0, 0, 0, 0); glVertex2f(edge, HEIGHT); glVertex2f(edge, 0)
        glColor4f(0, 0, 0, k); glVertex2f(WIDTH, 0); glVertex2f(WIDTH, HEIGHT)
        glColor4f(0, 0, 0, 0); glVertex2f(WIDTH - edge, HEIGHT); glVertex2f(WIDTH - edge, 0)
        glEnd()
        # speed lines
        if self.speed > 38 and not self.crashed:
            a = clamp((self.speed - 38) / 30.0, 0, 1) * 0.25
            glLineWidth(1.5)
            glBegin(GL_LINES)
            rnd = random.Random(int(self.time * 30))
            for _ in range(26):
                ang = rnd.uniform(0, 2 * math.pi)
                r0 = rnd.uniform(380, 520)
                r1 = r0 + rnd.uniform(60, 190)
                cx, cy = WIDTH / 2, HEIGHT / 2
                glColor4f(1, 1, 1, 0.0); glVertex2f(cx + math.cos(ang) * r0, cy + math.sin(ang) * r0)
                glColor4f(1, 1, 1, a); glVertex2f(cx + math.cos(ang) * r1, cy + math.sin(ang) * r1)
            glEnd()

        # top-left panel
        draw_rect(15, HEIGHT - 105, 280, 90, (0, 0, 0, 0.45))
        draw_text(font, f"Distance: {int(self.dist)} m", 28, HEIGHT - 45)
        hs = max(self.high_score, int(self.dist))
        draw_text(font, f"Best: {hs} m", 28, HEIGHT - 80, (255, 210, 40))

        # speed / gear / rev bar
        kmh = int(self.speed * 3.6)
        draw_rect(WIDTH - 330, 28, 305, 120, (0, 0, 0, 0.5))
        sw, _ = draw_text(big, str(kmh), WIDTH - 320, 52, (255, 255, 255))
        draw_text(font, "km/h", WIDTH - 320 + sw + 8, 56, (200, 200, 205))
        gtxt = str(self.gear + 1) if self.speed > 0.3 else "N"
        draw_rect(WIDTH - 90, 90, 55, 45, (1, 0.8, 0.1, 0.9))
        gw = font.size(gtxt)[0]
        draw_text(font, gtxt, WIDTH - 62 - gw / 2, 98, (30, 30, 30))
        segs = 30
        frac = clamp(self.rpm / 7500.0, 0, 1)
        for i in range(segs):
            on = (i / segs) < frac
            f = i / segs
            col = (0.2, 0.9, 0.3) if f < 0.65 else ((1.0, 0.8, 0.1) if f < 0.85 else (1.0, 0.15, 0.1))
            draw_rect(WIDTH - 320 + i * 7.6, 34, 5.5, 14, (col[0], col[1], col[2], 0.95 if on else 0.18))

        if self.paused:
            draw_rect(0, 0, WIDTH, HEIGHT, (0, 0, 0, 0.4))
            draw_text(big, "PAUSED", WIDTH / 2, HEIGHT / 2, center=True)
            draw_text(font, "P = resume   -   ESC = main menu", WIDTH / 2, HEIGHT / 2 - 50, center=True)
        elif self.crashed and self.crash_time > 0.8:
            draw_rect(0, 0, WIDTH, HEIGHT, (0.3, 0, 0, 0.45))
            draw_text(big, "CRASH!", WIDTH / 2, HEIGHT / 2 + 50, (255, 80, 80), center=True)
            draw_text(font, f"You drove {int(self.dist)} m", WIDTH / 2, HEIGHT / 2 - 10, center=True)
            draw_text(font, "R = restart   -   ESC = main menu", WIDTH / 2, HEIGHT / 2 - 50, center=True)
        end_2d()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    global SH, ASSETS
    sys.setswitchinterval(0.002)      # keep the audio thread responsive
    pygame.mixer.pre_init(22050, -16, 1, 512)
    pygame.init()
    pygame.display.set_caption("Infinite Racer - realistic edition (OpenGL)")
    try:
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
        pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL)
    except pygame.error:
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
        pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL)

    glViewport(0, 0, WIDTH, HEIGHT)
    glClearColor(0.6, 0.7, 0.85, 1.0)
    glEnable(GL_DEPTH_TEST)
    try:
        glEnable(GL_MULTISAMPLE)
    except Exception:
        pass
    SH = Shaders()
    if not SH.ok:
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)

    font = pygame.font.Font(None, 34)
    big = pygame.font.Font(None, 110)
    mid = pygame.font.Font(None, 64)

    # loading screen (model building takes a couple of seconds)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    begin_2d()
    draw_rect(0, 0, WIDTH, HEIGHT, (0.05, 0.06, 0.08, 1.0))
    draw_text(mid, "Building car models...", WIDTH / 2, HEIGHT / 2, (255, 210, 40), center=True)
    end_2d()
    pygame.display.flip()
    ASSETS = build_assets()

    audio = Audio()
    clock = pygame.time.Clock()
    game = Game(audio)

    def quit_game():
        audio.shutdown()
        pygame.quit()
        sys.exit()

    while True:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        for e in pygame.event.get():
            if e.type == QUIT:
                quit_game()
            if e.type == KEYDOWN and e.key == K_m:
                audio.muted = not audio.muted
            if game.state == "menu":
                n = len(Game.MENU_ITEMS)
                if e.type == KEYDOWN:
                    if e.key in (K_UP, K_w):
                        game.menu_index = (game.menu_index - 1) % n
                    elif e.key in (K_DOWN, K_s):
                        game.menu_index = (game.menu_index + 1) % n
                    elif e.key in (K_RETURN, K_KP_ENTER, K_SPACE):
                        if game.activate(game.menu_index):
                            quit_game()
                    elif e.key == K_ESCAPE:
                        quit_game()
                elif e.type == MOUSEMOTION:
                    i = game.button_at(*e.pos)
                    if i is not None:
                        game.menu_index = i
                elif e.type == MOUSEBUTTONDOWN and e.button == 1:
                    i = game.button_at(*e.pos)
                    if i is not None:
                        game.menu_index = i
                        if game.activate(i):
                            quit_game()
            elif game.state == "controls":
                if (e.type == KEYDOWN and e.key in (K_ESCAPE, K_RETURN, K_KP_ENTER, K_SPACE, K_BACKSPACE)) \
                        or e.type == MOUSEBUTTONDOWN:
                    game.state = "menu"
            else:
                if e.type == KEYDOWN:
                    if e.key == K_ESCAPE:
                        if game.crashed or game.paused:
                            game.go_to_menu()
                        else:
                            game.paused = True
                    elif e.key == K_p and not game.crashed:
                        game.paused = not game.paused
                    elif e.key == K_r and game.crashed:
                        game.start_game()

        game.update(dt, pygame.key.get_pressed())
        playing = game.state == "playing" and not game.paused
        audio.update(game.rpm, game.throttle, game.speed, playing,
                     playing and not game.crashed, game.slip, game.shoulder)
        game.draw_scene()
        game.draw_hud(font, big, mid)
        pygame.display.flip()


if __name__ == "__main__":
    main()
