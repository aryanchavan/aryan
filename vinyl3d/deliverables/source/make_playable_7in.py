#!/usr/bin/env python3
"""
Playable 7-inch (45 rpm) record generator  -  EXPERIMENTAL / lo-fi.

Encodes a mono audio clip as a lateral-cut V-groove spiral (the same principle
as a real record) and writes a single watertight STL.

    python3 make_playable_7in.py --audio song.wav --start 0 --duration 60
    python3 make_playable_7in.py --demo                 # built-in test scale

How it works
  * Groove centre radius  r(t) = r0 - pitch*(t*rpm/60) + displacement(t)
  * displacement = audio pre-filtered with the INVERSE RIAA curve, integrated
    (cartridges respond to stylus velocity; the phono preamp applies RIAA),
    high-passed, soft-limited and slope-limited.
  * One mesh column per audio sample, so groove vertices sit exactly on the
    waveform (no radial re-sampling noise).
  * The whole disc top is ONE spiral ribbon: coarse columns on the blank rim
    and label zone, fine columns on the audio turns.  Bottom + walls are
    generated from the top sheet's boundary, so the solid is closed.
After building, a virtual stylus reads the mesh back and reports how well the
audio survives (correlation).  Dependencies: numpy, ffmpeg (for non-WAV input).
"""
import argparse, os, subprocess, sys, wave
import numpy as np

# --------------------------------------------------------------------------- audio

def load_audio(path, fs, start, duration):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", path, "-ac", "1", "-ar", str(fs), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def demo_audio(fs, seconds=12.0):
    """C-major scale with harmonics - a stand-in test signal."""
    notes = [261.63, 293.66, 329.63, 349.23, 392.0, 440.0, 493.88, 523.25]
    n = int(seconds * fs / len(notes))
    t = np.arange(n) / fs
    env = np.minimum(1, np.minimum(t / 0.02, (t[-1] - t) / 0.08))
    out = [env * (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) +
                  0.2 * np.sin(6 * np.pi * f * t)) for f in notes]
    return np.concatenate(out)


def riaa_playback(f):
    """RIAA playback response H(f), normalised to |H(1 kHz)| = 1."""
    t1, t2, t3 = 3180e-6, 318e-6, 75e-6
    def raw(ff):
        w = 2j * np.pi * ff
        return (1 + w * t2) / ((1 + w * t1) * (1 + w * t3))
    return raw(f) / abs(raw(1000.0))


def encode_displacement(x, fs, a):
    """audio -> lateral displacement in mm (peak <= a.amp)."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    fs_ = np.maximum(f, 1.0)
    G = 1.0 / (2j * np.pi * fs_ * riaa_playback(fs_))       # inverse RIAA + integrate
    hp = 1.0 / (1.0 + (a.highpass / fs_) ** 4)
    lp = 1.0 / (1.0 + (fs_ / (0.42 * fs)) ** 8)
    G = G * hp * lp
    G[0] = 0
    d = np.fft.irfft(X * G, n)
    d = d / (np.sqrt(np.mean(d ** 2)) + 1e-30) * (a.amp * a.drive)   # RMS target
    d = a.amp * np.tanh(d / a.amp)                                  # soft limit
    return d


def slope_limit(d, fs, a, r_inner):
    """Keep lateral velocity below max_slope * linear groove speed at the inner radius."""
    v_lin = 2 * np.pi * r_inner * a.rpm / 60.0                      # mm/s
    vmax = np.max(np.abs(np.gradient(d) * fs))
    s = min(1.0, a.max_slope * v_lin / (vmax + 1e-30))
    return d * s, s


def fade(d, fs, secs=0.1):
    n = min(int(secs * fs), len(d) // 2)
    w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    d = d.copy()
    d[:n] *= w
    d[-n:] *= w[::-1]
    d[0] = d[-1] = 0.0
    return d

# --------------------------------------------------------------------------- mesh

def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def build(a, D):
    fs, rpm = a.fs, a.rpm
    spr = int(round(fs * 60.0 / rpm))
    assert abs(fs * 60.0 / rpm - spr) < 1e-9, "fs*60/rpm must be an integer"
    n_aud = int(np.ceil(len(D) / spr))
    Dp = np.zeros(n_aud * spr + 1)
    Dp[:len(D)] = D

    R, w, pitch, T = a.diameter / 2, a.groove_width, a.pitch, a.thickness
    rc0 = R - w / 2
    K = int((rc0 - w / 2 - a.hole / 2) / pitch)
    n_rim = int(round((R - a.audio_outer) / pitch))
    n_lead = a.lead_in_turns
    k_a0 = n_rim + n_lead
    k_a1 = k_a0 + n_aud
    k_end = k_a1 + a.run_out_turns
    assert k_end + 2 < K, "audio does not fit on the disc: shorten --duration"

    def depth(tau):
        up = smooth(tau - n_rim)
        down = smooth(tau - k_end)
        return a.groove_depth * up * (1 - down)

    verts, ids_prev, F = [], None, []
    nv = 0
    turn_ids, turn_N = [], []
    for k in range(K):
        N = spr if k_a0 <= k < k_a1 else a.coarse
        c = np.arange(N + 1)
        tau = k + c / N
        phi = 2 * np.pi * c / N
        rc = rc0 - pitch * tau
        if k_a0 <= k < k_a1:
            rc = rc + Dp[(k - k_a0) * spr + c]
        dep = depth(tau)
        P = np.empty((3, N + 1, 3))
        for q, (dr, z) in enumerate(((w / 2, np.full(N + 1, T)),
                                     (0.0, T - dep),
                                     (-w / 2, np.full(N + 1, T)))):
            r = rc + dr
            P[q, :, 0], P[q, :, 1], P[q, :, 2] = r * np.cos(phi), r * np.sin(phi), z
        ids = np.arange(nv, nv + 3 * (N + 1)).reshape(3, N + 1)
        if ids_prev is not None:                      # share the seam cross-section
            ids[:, 0] = ids_prev[:, -1]
            newmask = np.ones((3, N + 1), bool)
            newmask[:, 0] = False
            cnt = newmask.sum()
            ids[newmask] = np.arange(nv, nv + cnt)
            verts.append(P[newmask])
            nv += cnt
        else:
            verts.append(P.reshape(-1, 3))
            nv += 3 * (N + 1)
        # groove faces
        for o, n_ in ((0, 1), (1, 2)):
            O, I = ids[o], ids[n_]
            F.append(np.stack([O[:-1], O[1:], I[1:]], -1))
            F.append(np.stack([O[:-1], I[1:], I[:-1]], -1))
        turn_ids.append(ids)
        turn_N.append(N)
        ids_prev = ids
    # land stitching between consecutive turns (outer = P2 of k, inner = P0 of k+1)
    for k in range(K - 1):
        X, Y = turn_ids[k][2], turn_ids[k + 1][0]
        Nx, Ny = turn_N[k], turn_N[k + 1]
        if Nx == Ny:
            F.append(np.stack([X[:-1], X[1:], Y[1:]], -1))
            F.append(np.stack([X[:-1], Y[1:], Y[:-1]], -1))
        else:
            tri, i, j = [], 0, 0
            while i < Nx or j < Ny:
                if j >= Ny or (i < Nx and (i + 1) * Ny <= (j + 1) * Nx):
                    tri.append((X[i], X[i + 1], Y[j])); i += 1
                else:
                    tri.append((X[i], Y[j + 1], Y[j])); j += 1
            F.append(np.array(tri))
    V = np.concatenate(verts)
    top = np.concatenate(F).astype(np.int64)
    # boundary of the top sheet -> walls
    e = np.concatenate([top[:, [0, 1]], top[:, [1, 2]], top[:, [2, 0]]])
    key = e[:, 0] * len(V) + e[:, 1]
    rkey = e[:, 1] * len(V) + e[:, 0]
    bnd = e[~np.isin(key, rkey)]
    nvt = len(V)
    Vb = V.copy()
    Vb[:, 2] = 0.0
    allv = np.concatenate([V, Vb])
    bot = top[:, ::-1] + nvt
    A_, B_ = bnd[:, 0], bnd[:, 1]
    wall = np.concatenate([np.stack([A_, B_ + nvt, B_], -1),
                           np.stack([A_, A_ + nvt, B_ + nvt], -1)])
    faces = np.concatenate([top, bot, wall])
    # mirror so the groove spirals inward for a clockwise-spinning record
    allv[:, 1] *= -1
    faces = faces[:, ::-1]
    info = dict(spr=spr, n_aud=n_aud, K=K, k_a0=k_a0, k_a1=k_a1, nvt=nvt,
                p1=np.concatenate([turn_ids[k][1] for k in range(k_a0, k_a1)]) if n_aud else None,
                rc0=rc0)
    return allv, faces.astype(np.int32), info, Dp, turn_ids

# --------------------------------------------------------------------------- checks / io

def check_mesh(verts, faces):
    n = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    key = e[:, 0] * n + e[:, 1]
    rkey = e[:, 1] * n + e[:, 0]
    k, c = np.unique(key, return_counts=True)
    ok = (c == 1).all() and np.isin(rkey, k).all()
    vol = 0.0
    for s in range(0, len(faces), 2_000_000):
        t = verts[faces[s:s + 2_000_000]]
        vol += np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0
    return bool(ok), vol


def write_stl(path, verts, faces, name="playable7"):
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b"\0"))
        f.write(np.uint32(len(faces)).tobytes())
        for s in range(0, len(faces), 1_000_000):
            tri = verts[faces[s:s + 1_000_000]].astype(np.float32)
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            ln = np.linalg.norm(n, axis=1, keepdims=True)
            r = np.zeros(len(tri), dtype=rec)
            r["n"] = n / np.where(ln == 0, 1, ln)
            r["v"] = tri
            f.write(r.tobytes())


def virtual_stylus(V, info, tids, x_ref, a):
    """Read the groove bottom back out of the finished mesh and 'play' it through
    an RIAA phono stage.  Returns (corr, d_read)."""
    spr, k0, k1, rc0 = info["spr"], info["k_a0"], info["k_a1"], info["rc0"]
    cols = [tids[k][1][:-1] for k in range(k0, k1)]
    ids = np.concatenate(cols)
    r = np.hypot(V[ids, 0], V[ids, 1])
    tau = k0 + np.arange(len(ids)) / spr
    d_read = r - (rc0 - a.pitch * tau)
    fs = a.fs
    v = np.gradient(d_read) * fs
    Vf = np.fft.rfft(v)
    f = np.fft.rfftfreq(len(v), 1 / fs)
    y = np.fft.irfft(Vf * riaa_playback(np.maximum(f, 1.0)), len(v))
    n = min(len(y), len(x_ref))
    def band(sig):
        S = np.fft.rfft(sig[:n]); ff = np.fft.rfftfreq(n, 1 / fs)
        S[(ff < a.highpass * 1.5) | (ff > 0.4 * fs)] = 0
        return np.fft.irfft(S, n)
    ref, got = band(x_ref), band(y)
    m = slice(int(0.2 * fs), n - int(0.2 * fs))
    corr = float(np.corrcoef(ref[m], got[m])[0, 1])
    return corr, d_read, y

# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0, help="seconds to encode (0 = whole file)")
    ap.add_argument("--out", default="playable_7in.stl")
    ap.add_argument("--diameter", type=float, default=177.8)
    ap.add_argument("--thickness", type=float, default=2.0)
    ap.add_argument("--hole", type=float, default=7.24)
    ap.add_argument("--rpm", type=float, default=45.0)
    ap.add_argument("--fs", type=int, default=4500, help="audio sample rate encoded (also mesh columns/rev = fs*60/rpm)")
    ap.add_argument("--pitch", type=float, default=0.25, help="groove pitch, mm")
    ap.add_argument("--groove-width", type=float, default=0.12)
    ap.add_argument("--groove-depth", type=float, default=0.06)
    ap.add_argument("--amp", type=float, default=0.035, help="max lateral displacement, mm")
    ap.add_argument("--drive", type=float, default=0.4, help="RMS as fraction of --amp before soft limiting")
    ap.add_argument("--highpass", type=float, default=150.0)
    ap.add_argument("--max-slope", type=float, default=0.5)
    ap.add_argument("--audio-outer", type=float, default=84.0, help="radius where the lead-in groove starts, mm")
    ap.add_argument("--lead-in-turns", type=int, default=6)
    ap.add_argument("--run-out-turns", type=int, default=4)
    ap.add_argument("--coarse", type=int, default=360, help="columns per turn on non-audio turns")
    a = ap.parse_args()
    if not a.audio and not a.demo:
        ap.error("give --audio FILE (your own copy of the song) or --demo")

    x = demo_audio(a.fs) if a.demo else load_audio(a.audio, a.fs, a.start, a.duration)
    x = x / (np.max(np.abs(x)) + 1e-12)
    print(f"audio: {len(x)/a.fs:.1f} s @ {a.fs} Hz")
    d = encode_displacement(x, a.fs, a)
    spr = int(round(a.fs * 60.0 / a.rpm))
    n_aud = int(np.ceil(len(d) / spr))
    n_rim = int(round((a.diameter / 2 - a.audio_outer) / a.pitch))
    r_inner = (a.diameter / 2 - a.groove_width / 2) - a.pitch * (n_rim + a.lead_in_turns + n_aud)
    print(f"audio groove runs from r={a.audio_outer:.1f} to r={r_inner:.1f} mm ({n_aud} turns)")
    d, gain = slope_limit(d, a.fs, a, r_inner)
    d = fade(d, a.fs)
    print(f"displacement peak {np.abs(d).max()*1000:.1f} um, slope-limit gain {gain:.2f}")
    V, F, info, Dp, tids = build(a, d)
    print(f"mesh: {len(V):,} verts, {len(F):,} tris; turns total {info['K']}, audio turns {info['n_aud']}")
    ok, vol = check_mesh(V, F)
    print(f"watertight={ok} volume={abs(vol)/1000:.1f} cm3  bbox={np.round(V.min(0),1)} -> {np.round(V.max(0),1)}")
    if vol < 0:
        F = F[:, ::-1].copy()
    corr, d_read, played = virtual_stylus(V, info, tids, x, a)
    n = min(len(d), len(d_read))
    print(f"virtual stylus: groove read-back error {np.abs(d_read[:n]-d[:n]).max()*1000:.2f} um; "
          f"played-back vs original correlation = {corr:.3f}")
    write_stl(a.out, V, F)
    print("wrote", a.out, f"{os.path.getsize(a.out)/1e6:.1f} MB")
    import wave as _w
    pb = played / (np.max(np.abs(played)) + 1e-12)
    with _w.open(os.path.splitext(a.out)[0] + "_simulated_playback.wav", "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(a.fs)
        wf.writeframes((pb * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()
