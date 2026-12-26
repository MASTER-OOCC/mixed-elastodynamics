"""
Ten-storey tower made of container modules: DESIGN SPECTRUM AND SYNTHETIC RECORD
================================================================================
Elastic spectrum of NCh433:2026 (R* = 1), with zone 2, soil C, I = 1 and 5 % of damping (paper, Appendix E):
        Sa(T) = I S A0 alpha(T) ,       alpha(T) = (1 + 4.5 (T/T0)^p) / (1 + (T/T0)^3)

Synthetic acceleration of the ground whose response spectrum approaches Sa(T):
    1. white noise multiplied by an envelope: rise of 2 s, strong phase until 20 s, exponential decay;
    2. its response spectrum is computed with the exact solution of the oscillator (Nigam and Jennings);
    3. each Fourier amplitude is multiplied by the ratio target / obtained at its period;
    4. the part outside the envelope is removed and the base line is corrected, so that the ground ends
       at rest. Steps 2 to 4 are repeated.

Run:      python 1_record.py          (only NumPy)
Output:   data/record.csv, data/spectrum.csv, data/matching.csv
Units:    m, s
"""
import numpy as np

g = 9.81
A0, S, T0, p, I = 0.30 * g, 1.05, 0.40, 1.6, 1.0               # zone 2, soil C, importance factor
xi = 0.05                                                      # damping ratio of the spectrum
dt, duration = 0.005, 40.0
t_rise, t_strong, decay = 2.0, 20.0, 0.25                      # envelope
f_cut = 0.10                                                   # high-pass filter of the base line [Hz]
T_match = (0.02, 4.0)                                          # periods where the error is measured


def Sa(T):
    """Elastic design spectrum [m/s^2]."""
    r = np.asarray(T) / T0
    return I * S * A0 * (1 + 4.5 * r**p) / (1 + r**3)


def oscillator(a, dt, omega, xi):
    """Displacement and velocity of  q'' + 2 xi omega q' + omega^2 q = -a(t), exact if a is linear between points.
    One column per frequency."""
    w, wd = omega, omega * np.sqrt(1 - xi**2 + 0j)              # wd is imaginary if xi > 1
    e, s, c = np.exp(-xi * w * dt), (np.sin(wd * dt) / wd).real, np.cos(wd * dt).real
    h, d = e * (c + xi * w * s), e * s                          # free vibration from q = 1 and from q' = 1
    hv, dv = -w**2 * d, e * (c - xi * w * s)
    # particular solution for -a(t) = -(a0 + (a1 - a0) t / dt)
    q0, q1 = np.zeros_like(w), np.zeros_like(w)
    q, v = np.zeros((len(a), len(w))), np.zeros((len(a), len(w)))
    for i in range(len(a) - 1):
        slope = (a[i + 1] - a[i]) / dt
        part = lambda t: -(a[i] + slope * t) / w**2 + 2 * xi * slope / w**3
        A, B = q0 - part(0.0), q1 + slope / w**2
        q0, q1 = h * A + d * B + part(dt), hv * A + dv * B - slope / w**2
        q[i + 1], v[i + 1] = q0, q1
    return q, v


def response_spectrum(a, dt, T, xi):
    """Pseudo-acceleration, omega^2 max |q|."""
    w = 2 * np.pi / T
    return w**2 * np.abs(oscillator(a, dt, w, xi)[0]).max(axis=0)


def integrate(a, dt):
    """Velocity and displacement of the ground (trapezoidal rule)."""
    v = np.r_[0, np.cumsum((a[1:] + a[:-1]) / 2) * dt]
    return v, np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2) * dt]


def correct_base_line(a, dt):
    """High-pass filter, and subtraction of the second derivative of a polynomial fitted to the displacement."""
    f = np.fft.rfftfreq(len(a), dt)
    taper = np.clip((f - f_cut / 2) / (f_cut / 2), 0, 1)
    a = np.fft.irfft(np.fft.rfft(a) * (1 - np.cos(np.pi * taper)) / 2, n=len(a))
    s, powers = np.linspace(0, 1, len(a)), np.arange(2, 7)      # s^2 ... s^6: the ground starts at rest
    c = np.linalg.lstsq(s[:, None]**powers, integrate(a, dt)[1], rcond=None)[0]
    return a - s[:, None]**(powers - 2) @ (c * powers * (powers - 1)) / duration**2


if __name__ == "__main__":
    t = np.arange(0, duration + dt / 2, dt)
    envelope = np.where(t < t_rise, (t / t_rise)**2, np.where(t < t_strong, 1, np.exp(-decay * (t - t_strong))))
    window = np.clip(envelope / 0.05, 0, 1)
    T = np.logspace(np.log10(0.02), np.log10(6.0), 120)
    inside = (T >= T_match[0]) & (T <= T_match[1])

    a = np.random.default_rng(2026).standard_normal(len(t)) * envelope
    a *= Sa(0.0) / np.abs(a).max()
    f = np.fft.rfftfreq(len(a), dt)
    errors = []
    for iteration in range(1, 31):
        ratio = Sa(T) / response_spectrum(a, dt, T, xi)
        errors.append(np.abs(1 / ratio - 1)[inside].max())
        if errors[-1] < 0.05:
            break
        period = 1 / np.maximum(f, 1e-9)
        factor = np.interp(np.log(np.clip(period, T[0], T[-1])), np.log(T), ratio)
        a = correct_base_line(np.fft.irfft(np.fft.rfft(a) * factor, n=len(a)) * window, dt)

    obtained = response_spectrum(a, dt, T, xi)
    errors.append(np.abs(obtained / Sa(T) - 1)[inside].max())
    v, d = integrate(a, dt)
    np.savetxt("data/record.csv", np.column_stack([t, a, v, d]), delimiter=",", header="t_s,a_m_s2,v_m_s,d_m", comments="", fmt="%.8g")
    np.savetxt("data/spectrum.csv", np.column_stack([T, Sa(T), obtained]), delimiter=",", header="T_s,target_m_s2,record_m_s2", comments="", fmt="%.6g")
    np.savetxt("data/matching.csv", np.column_stack([np.arange(len(errors)), errors]), delimiter=",", header="iteration,max_error", comments="", fmt="%.6g")
    print(f"peak acceleration {np.abs(a).max() / g:.3f} g   velocity {100 * np.abs(v).max():.1f} cm/s   displacement {100 * np.abs(d).max():.1f} cm")
    print(f"largest error of the spectrum between {T_match[0]} and {T_match[1]} s: {100 * errors[-1]:.1f} %  (mean {100 * np.abs(obtained / Sa(T) - 1)[inside].mean():.1f} %)")
    print(f"at the end: velocity {100 * v[-1]:.2f} cm/s, displacement {100 * d[-1]:.2f} cm")
