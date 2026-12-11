"""Two-state vector toys: what a 'future boundary' can and cannot do.

The two-state vector formalism describes a system between a preparation
|psi> and a later post-selection <phi|. Two standard results:

  ABL rule  P(a_k) = |<phi|P_k|psi>|^2 / sum_j |<phi|P_j|psi>|^2
  weak value  A_w = <phi|A|psi> / <phi|psi>

Weak values can sit far outside the eigenvalue range ("a spin of 100"),
which invites talk of the future reaching back. The functions here also
check the other half of the story: averaged over every possible future,
the past's statistics are exactly the ordinary ones. The pull exists only
inside the sub-ensemble you select afterwards.
"""

import numpy as np


def ket(*amps):
    v = np.asarray(amps, dtype=complex)
    return v / np.linalg.norm(v)


def qubit(theta):
    """cos(theta)|0> + sin(theta)|1>."""
    return ket(np.cos(theta), np.sin(theta))


def projector(v):
    v = np.asarray(v, dtype=complex)
    return np.outer(v, v.conj())


def abl(psi, phi, projectors):
    """ABL probabilities for a complete set of projectors."""
    amps = np.array([phi.conj() @ P @ psi for P in projectors])
    w = np.abs(amps) ** 2
    if w.sum() == 0:
        raise ValueError("pre- and post-selection give zero weight to every outcome")
    return w / w.sum()


def three_box():
    """The three-box paradox with psi = (1,1,1)/sqrt3 and phi = (1,1,-1)/sqrt3.

    Returns the ABL probability of finding the ball when opening one box,
    for each box in turn (the other two lumped together as the alternative).
    """
    psi = ket(1, 1, 1)
    phi = ket(1, 1, -1)
    out = {}
    I = np.eye(3)
    for i in range(3):
        P = projector(I[i])
        out["box %d" % (i + 1)] = float(abl(psi, phi, [P, I - P])[0])
    return out


def weak_value(A, psi, phi):
    den = phi.conj() @ psi
    if abs(den) < 1e-15:
        raise ValueError("pre- and post-selected states are orthogonal")
    return complex(phi.conj() @ A @ psi / den)


SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def pointer(A, psi, phi, g, width=1.0, n=8001, span=None):
    """Exact von Neumann pointer after a coupling g*A and a post-selection on phi.

    The pointer starts as a Gaussian of the given width centred at 0. Returns
    (probability of the post-selection, mean pointer position given it).
    With phi=None there is no post-selection and the mean is g*<A>.
    """
    lam, vecs = np.linalg.eigh(A)
    span = span or (abs(g) * np.max(np.abs(lam)) + 10 * width)
    x = np.linspace(-span, span, n)
    dx = x[1] - x[0]
    G = lambda mu: (2 * np.pi * width ** 2) ** -0.25 * np.exp(-(x - mu) ** 2 / (4 * width ** 2))
    if phi is None:
        dens = sum(abs(vecs[:, k].conj() @ psi) ** 2 * np.abs(G(g * lam[k])) ** 2 for k in range(len(lam)))
    else:
        amp = sum((phi.conj() @ vecs[:, k]) * (vecs[:, k].conj() @ psi) * G(g * lam[k]) for k in range(len(lam)))
        dens = np.abs(amp) ** 2
    p = float(dens.sum() * dx)
    mean = float((x * dens).sum() * dx / p)
    return p, mean


def no_signal(A, psi, basis, g, width=1.0):
    """Average the post-selected pointer mean over a complete set of futures.

    Returns (weighted average over the basis, unconditioned mean). They agree
    whatever basis is chosen: the choice of future cannot be read in the past.
    """
    total_p = 0.0
    acc = 0.0
    for phi in basis:
        p, m = pointer(A, psi, phi, g, width)
        total_p += p
        acc += p * m
    _, m0 = pointer(A, psi, None, g, width)
    return acc / total_p, m0, total_p
