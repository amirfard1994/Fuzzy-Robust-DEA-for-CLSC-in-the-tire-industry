"""Triangular fuzzy number (TFN) utilities.
A TFN is stored as a tuple (a1, a2, a3) with a1 <= a2 <= a3."""
import numpy as np

def ev(t):
    """Expected value of a TFN (Liu & Liu, 2002; Jimenez et al., 2007): (a1 + 2 a2 + a3)/4."""
    a1, a2, a3 = t
    return (a1 + 2.0 * a2 + a3) / 4.0

def nec_geq(t, eta):
    """Crisp equivalent of Nec{ x >= t } >= eta, i.e. x >= (1-eta) a2 + eta a3."""
    a1, a2, a3 = t
    return (1.0 - eta) * a2 + eta * a3

def nec_leq(t, eta):
    """Crisp equivalent of Nec{ x <= t } >= eta, i.e. x <= (1-eta) a2 + eta a1."""
    a1, a2, a3 = t
    return (1.0 - eta) * a2 + eta * a1

def alpha_cut(t, alpha):
    a1, a2, a3 = t
    return a1 + alpha * (a2 - a1), a3 - alpha * (a3 - a2)

def mul(t, u):
    """Approximate product of two positive TFNs (vertex-wise)."""
    return tuple(float(x * y) for x, y in zip(t, u))

def scale(t, c):
    return tuple(float(c * x) for x in t)
