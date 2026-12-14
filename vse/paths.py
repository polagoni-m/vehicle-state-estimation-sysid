"""Reference paths (dense x, y, heading, curvature, arc length, speed profile)."""

import math

import numpy as np


def wrap(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


class Path:
    def __init__(self, x, y, name='path', v_max=12.0, a_lat=1.2, a_lon=0.4):
        self.name = name
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        dx = np.gradient(self.x)
        dy = np.gradient(self.y)
        self.psi = np.unwrap(np.arctan2(dy, dx))
        ds = np.hypot(np.diff(self.x), np.diff(self.y))
        self.s = np.concatenate([[0.0], np.cumsum(ds)])
        dpsi = np.gradient(self.psi)
        dss = np.gradient(self.s)
        self.kappa = dpsi / np.maximum(dss, 1e-9)
        self.v = self._speed_profile(v_max, a_lat, a_lon)
        self._hint = 0

    def _speed_profile(self, v_max, a_lat, a_lon):
        # Smooth the curvature over 20 m so the speed limit anticipates curves.
        k = np.abs(self.kappa)
        ds = max(self.s[-1] / max(len(self.s) - 1, 1), 1e-6)
        w = max(int(20.0 / ds), 1)
        k = np.array([k[max(0, i - w):i + w + 1].max() for i in range(len(k))])
        v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(k, 1e-6)))
        # forward / backward passes with longitudinal acceleration limit
        for i in range(1, len(v)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_lon * (self.s[i] - self.s[i - 1])))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_lon * (self.s[i + 1] - self.s[i])))
        return v

    @property
    def length(self):
        return self.s[-1]

    def reset(self):
        self._hint = 0

    def project(self, px, py, window=400):
        """Nearest-point projection of (px, py).

        Returns (index, s, signed lateral error e (left of path positive),
        path heading, curvature, reference speed). Uses a moving search window
        around the previous index (paths may cross themselves, e.g. figure-8).
        """
        lo = max(self._hint - window // 4, 0)
        hi = min(self._hint + window + 1, len(self.x))
        d2 = (self.x[lo:hi] - px) ** 2 + (self.y[lo:hi] - py) ** 2
        i = lo + int(np.argmin(d2))
        self._hint = i
        j = min(i, len(self.x) - 2)
        tx, ty = self.x[j + 1] - self.x[j], self.y[j + 1] - self.y[j]
        seg = math.hypot(tx, ty)
        tx, ty = tx / seg, ty / seg
        rx, ry = px - self.x[j], py - self.y[j]
        along = rx * tx + ry * ty
        e = tx * ry - ty * rx
        s = self.s[j] + along
        return i, s, e, float(self.psi[i]), float(self.kappa[i]), float(self.v[i])

    def lookahead_point(self, i, dist):
        """Point at arc length s[i] + dist."""
        target = self.s[i] + dist
        j = int(np.searchsorted(self.s, target))
        j = min(j, len(self.s) - 1)
        return self.x[j], self.y[j], j


def from_curvature(segments, ds=0.25, x0=0.0, y0=0.0, psi0=0.0):
    """Integrate a list of (length, kappa_start, kappa_end) segments."""
    xs, ys = [x0], [y0]
    psi = psi0
    for length, k0, k1 in segments:
        n = max(int(round(length / ds)), 1)
        h = length / n
        for i in range(n):
            k = k0 + (k1 - k0) * (i + 0.5) / n
            psi_mid = psi + 0.5 * k * h
            xs.append(xs[-1] + h * math.cos(psi_mid))
            ys.append(ys[-1] + h * math.sin(psi_mid))
            psi += k * h
    return np.array(xs), np.array(ys)


def figure8(R=40.0, ds=0.25):
    """Two tangent circles joined through the crossing point; one lap."""
    segs = [(R, 0.0, 0.0),
            (1.5 * math.pi * R, 1.0 / R, 1.0 / R),
            (2 * R, 0.0, 0.0),
            (1.5 * math.pi * R, -1.0 / R, -1.0 / R),
            (R, 0.0, 0.0)]
    x, y = from_curvature(segs, ds, psi0=math.pi / 4)
    return Path(x, y, 'figure8', v_max=8.0, a_lat=1.6)


def lane_change(offset=3.5, ds=0.25):
    """Straight, lane change over 50 m, hold 60 m, change back, straight."""
    xs = np.arange(0.0, 360.0 + ds, ds)

    def blend(t):
        t = np.clip(t, 0.0, 1.0)
        return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
    y = offset * (blend((xs - 100.0) / 50.0) - blend((xs - 210.0) / 50.0))
    return Path(xs, y, 'lane_change', v_max=12.0, a_lat=1.2)


def haul_loop(laps=2, ds=0.25):
    """Point-symmetric haul-road loop: long straights with an S-bend,
    clothoid-entry corners of 50 m and 30 m radius. Closes by symmetry."""
    R1, L1 = 50.0, 20.0
    R2, L2 = 30.0, 15.0
    Rs, th = 100.0, 0.15
    A, B = 250.0, 120.0

    def corner(R, Ls):
        arc = (math.pi / 2 - Ls / R) * R
        return [(Ls, 0.0, 1.0 / R), (arc, 1.0 / R, 1.0 / R), (Ls, 1.0 / R, 0.0)]
    s_bend = [(th * Rs, 1 / Rs, 1 / Rs), (2 * th * Rs, -1 / Rs, -1 / Rs), (th * Rs, 1 / Rs, 1 / Rs)]
    sb_len = 4 * th * Rs * math.cos(th)  # approx along-track length (both halves equal)
    half = ([(60.0, 0.0, 0.0)] + s_bend + [(A - 60.0 - sb_len, 0.0, 0.0)] +
            corner(R1, L1) + [(B, 0.0, 0.0)] + corner(R2, L2))
    segs = (half + half) * laps
    x, y = from_curvature(segs, ds)
    return Path(x, y, 'haul_loop', v_max=12.0, a_lat=1.2)
