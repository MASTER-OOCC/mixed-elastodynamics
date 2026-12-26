"""
Ten-storey tower made of container modules: FOURIER SPECTRUM OF THE BASE SHEAR
===============================================================================
Amplitude of the Fourier transform of the base shear during the earthquake (40 s, without window),
smoothed with the window of Konno and Ohmachi,  W(f, fc) = [sin(r) / r]^4 ,  r = b log10(f / fc) ,  b = 40 .
Two comparisons:   the four elements, direct integration
                   direct integration and superposition of 120 modes, for each element
The modes that are left out respond almost statically. Their contribution to the base shear is
        V_s = -(M - sum_k M_k) a_g(t) ,
where M is the total mass and M_k are the equivalent masses. The script prints the difference between both methods with
and without this correction.

Run:      python 9_fourier.py        (after 5_tower.py, 6_direct.py and 7_modal.py)
Output:   figures/tower7_*.png and figures/pdf/tower7_*.pdf
Units:    kN s
"""
import sys
import numpy as np
sys.path.append("..")
from style import new_figure, save, ORANGE, PURPLE, TEAL, AMBER     # noqa: E402

ELEMENTS = {"mixed": (r"$Q_1^3Q_1^3\Lambda^0$ (mixed)", ORANGE, "D"), "q1": (r"$Q_1^3\Lambda^0$", PURPLE, "s"),
            "solsh_b": (r"$Q_1^3E_7^0$ + ANS", AMBER, "o"), "q2": (r"$Q_2^3\Lambda^0$", TEAL, "^")}
t, ag = np.loadtxt("data/record.csv", delimiter=",", skiprows=1, unpack=True, usecols=(0, 1))
dt = t[1] - t[0]
f = np.fft.rfftfreq(len(t), dt)[1:]
fc = np.geomspace(0.3, 15, 240)                                    # frequencies of the plots
window = np.sinc(40 * np.log10(f / fc[:, None]) / np.pi)**4
window /= window.sum(axis=1, keepdims=True)


def spectrum(V):
    """Smoothed amplitude of the Fourier transform of a shear in GN."""
    return window @ (1e6 * dt * np.abs(np.fft.rfft(np.asarray(V, float)))[1:])


def finish(fig, ax, direction, name):
    ax.set(xlabel="Frequency [Hz]", ylabel=rf"Fourier amplitude of $V_{direction}$ [kN$\,$s]", xlim=(0.3, 15))
    ax.set_xticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    ax.minorticks_off()
    save(fig, name)


direct = {e: np.load(f"data/direct_{e}.npz")["shear"][:, 0] for e in ELEMENTS}      # base shear (time, direction)
for i, direction in enumerate("xy"):
    # ---------------------------------------------------------------- elements
    fig, ax = new_figure()
    for element, (label, color, marker) in ELEMENTS.items():
        S = spectrum(direct[element][:, i])
        if element in ("mixed", "q1"):
            ax.loglog(fc, S, color=color, lw=1.6, label=label)
        else:
            some = slice(4 if element == "solsh_b" else 0, None, 8)
            ax.loglog(fc[some], S[some], color=color, ls="none", marker=marker, ms=3.8, label=label)
    finish(fig, ax, direction, f"tower7_elements_{direction}")

    # ---------------------------------------------------------------- methods
    for element in ELEMENTS:
        modes = np.load(f"data/modes_{element}.npz")
        V, V_modal = direct[element][:, i], np.load(f"data/modal_{element}.npz")[f"shear_{direction}"][:, 0]
        V_static = -(modes["total"] - np.sum(modes["gamma"][i]**2)) * ag
        S = spectrum(V)
        fig, ax = new_figure()
        ax.loglog(fc, S, color=ORANGE, lw=1.6, label="Direct integration")
        ax.loglog(fc[::6], spectrum(V_modal)[::6], color=TEAL, ls="none", marker="o", ms=3.8, label="Modal, 120 modes")
        finish(fig, ax, direction, f"tower7_methods_{direction}_{element}")
        for name, W in (("modal", V_modal), ("modal + static", V_modal + V_static)):
            low = 100 * np.abs(spectrum(W) / S - 1)[fc < 6].max()
            rms = 100 * np.sqrt(np.mean((W - V)**2) / np.mean(V**2))
            print(f"{element:8s} {direction}  {name:15s} largest difference below 6 Hz {low:5.1f} %   difference in time (rms) {rms:.2f} %")
