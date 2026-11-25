"""
ME 360 - Problem Set 11, Problem 4

Plant:       P(s) = 1 / (s + 2)
Controller:  C(s) = k            (proportional)
Closed loop: T(s) = P(s)C(s) / (1 + P(s)C(s))

Fill in every block marked TODO. Do not change the function names.
Run with:  python problem4.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ---------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------
a = 2.0          # plant pole is at s = -a
k = 8.0          # proportional gain
omega = 1.0      # frequency of the sinusoidal reference (rad/s)


def closed_loop_T(k, a):
    """Return (num, den) of T(s) as coefficient lists in descending powers of s.
    Example: s^2 + 3s + 5  ->  [1, 3, 5]
    """
    # TODO: derive T(s) by hand (Problem 3(a)) and enter its coefficients
    num = None
    den = None
    return num, den


def T_of_iw(w, k, a):
    """Evaluate T(i*w) for an array of frequencies w (rad/s). Returns a complex array."""
    num, den = closed_loop_T(k, a) 
    s = 1j * w
    # TODO: return T evaluated at s = i*w, use np.polyval
    return None


def predicted_steady_state(t, w, k, a):
    """Predicted steady-state response to r(t) = sin(w t):
        y_ss(t) = |T(iw)| sin(w t + angle(T(iw)))
    """
    # TODO: use T_of_iw to compute the magnitude and phase, then return y_ss(t)
    return None


# ---------------------------------------------------------------
# Part (a): Bode plot of T(s)
# ---------------------------------------------------------------
w = np.logspace(-2, 3, 500)          # 0.01 to 1000 rad/s
Tw = T_of_iw(w, k, a)

# TODO: compute the magnitude in dB and the phase in degrees
mag_dB = None
phase_deg = None

fig1, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
ax1.semilogx(w, mag_dB)
ax1.set_ylabel("Magnitude (dB)")
ax1.set_title(f"Bode plot of T(s), k = {k}")
ax1.grid(True, which="both")
ax2.semilogx(w, phase_deg)
ax2.set_ylabel("Phase (deg)")
ax2.set_xlabel("Frequency (rad/s)")
ax2.grid(True, which="both")

# TODO (optional): mark the frequency omega on both plots with a vertical line

# ---------------------------------------------------------------
# Part (b): Time response to r(t) = sin(omega t), starting from rest
# ---------------------------------------------------------------
t = np.linspace(0, 15, 3000)
r = np.sin(omega * t)

num, den = closed_loop_T(k, a)
# TODO: simulate y(t) using signal.lsim((num, den), U=..., T=...)
y = None

y_ss = predicted_steady_state(t, omega, k, a)

fig2, ax = plt.subplots(figsize=(7, 4))
ax.plot(t, r, "k--", label="reference r(t)")
ax.plot(t, y, label="simulated y(t)")
ax.plot(t, y_ss, ":", label="predicted y_ss(t)")
ax.set_xlabel("t (s)")
ax.legend()
ax.grid(True)
ax.set_title(f"Response to sin({omega} t), k = {k}")

plt.tight_layout()
fig1.savefig('p4_bode.png', dpi=120)
fig2.savefig('p4_time.png', dpi=120)
print('|T(iw)| =', abs(T_of_iw(np.array(omega),k,a)), ' phase =', np.angle(T_of_iw(np.array(omega),k,a)))
print('max |y - y_ss| for t>5:', np.max(np.abs(y-y_ss)[t>5]))

# ---------------------------------------------------------------
# Part (c): Re-run code for part (b) after changing the parameters at the top:
#   (i)  k = 38, omega = 1
#   (ii) k = 8,  omega = 20
# ---------------------------------------------------------------
# TODO: implement the code to re-run part (b) for the different parameter cases and compare the results


plt.tight_layout()
plt.show()