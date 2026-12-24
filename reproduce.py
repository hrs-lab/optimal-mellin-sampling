"""Reproduce the tables and the data for the figure in Section 9.
Run with OPENBLAS_NUM_THREADS=1 python reproduce.py in an empty writable folder.
No internet, files from the authors, or random number generator are needed.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.special import expn, loggamma, roots_legendre

PI = np.pi
ETA = 1 / 32
RHO = np.exp(-2 * PI)
BUDGETS = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
LEVELS = (12, 36, np.inf)


def save(name, header, rows):
    with Path(name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def spectra(t, law):
    s = 2 + 1j * t
    gamma = np.exp(loggamma(s))
    if law == "U":
        flux, kernel = s * gamma, 1 / s
    elif law == "B":
        flux = gamma * (s + 1) * (s + 2) / (s + 5)
        kernel = 6 / ((s + 1) * (s + 2))
    elif law == "A":
        prod = (s + 3) * (s + 4) * (s + 5)
        kernel = 1 / s + ETA * (s - 1) * (s - 2) / prod
        flux = s * gamma / (1 - 2 * ETA * s * (s - 1) / prod)
    else:
        raise ValueError(law)
    return flux, -1j * t * gamma, kernel


def physical(n, law):
    # Evaluate the true transforms only for the comparison and known source.
    t = np.arange(127) * 0.05
    v = np.linspace(-14, 5, n + 1)
    x = np.exp(v)
    if law == "B":
        mass = (x - 2) * np.exp(-x) + 12 * expn(6, x)
    else:
        mass = x * np.exp(-x)
    mass[[0, -1]] *= 0.5
    data = (19 / n) * (np.exp(np.outer(2 + 1j*t, v)) @ mass)
    flux, source, kernel = spectra(t, law)
    estimate = 0.5 * (1 + source / data)
    return np.max(abs(data - flux)), np.max(abs(estimate - kernel))


def quotient(t, end, level, law):
    flux, source, _ = spectra(t, law)
    noise = np.exp(-level) * np.exp(1j * np.sqrt(2) * t)
    data = flux + noise
    margin = np.exp(loggamma(3 + 1j * end).real) / 3
    result = np.zeros_like(data)
    mask = abs(data) >= margin / 2
    result[mask] = 0.5 * (1 + source[mask] / data[mask])
    return result


def degree_count(end):
    return int(np.ceil(np.log2(1 + end)))


def general(budget, level, order=32):
    end = max(j for j in range(1, budget + 1)
              if j * degree_count(j) <= budget and j <= level / PI)
    m = degree_count(end)
    # Values -> coefficients of a Chebyshev expansion on each unit interval.
    theta = PI * (np.arange(m) + 0.5) / m
    offset = np.arange(end)[:, None] + 0.5
    values = quotient(offset + np.cos(theta)[None, :] / 2, end, level, "A")
    coef = (2 / m) * (values @ np.cos(np.outer(theta, np.arange(m))))
    coef[:, 0] *= 0.5
    x, w = roots_legendre(order)
    estimated = coef @ np.polynomial.chebyshev.chebvander(x, m - 1).T
    exact = spectra(offset + x[None, :] / 2, "A")[2]
    band = np.sum(abs(estimated - exact)**2 * w[None, :]) / (2 * PI)
    tail = quad(lambda t: abs(spectra(t, "A")[2])**2 / PI, end, np.inf,
                epsabs=1e-13, epsrel=1e-12)[0]
    return end, end * m, np.sqrt(band + tail)


def symmetric(n, level, order=256, depth=1, aliases=2):
    t = np.arange(1, n + 1, dtype=float)
    coefficients = quotient(t, n, level, "B")
    x, w = roots_legendre(order)
    u = (x + 3) / 4

    def solve(y, k):
        phase = np.exp(-1j * np.outer(np.log(y), t))
        ans = (0.5 + 2 * np.real(phase @ coefficients)) / (2 * PI * y**2)
        if k:
            for j in range(1, aliases + 1):
                ans -= RHO**(2 * j) * solve(1 - RHO**j * y, k - 1)
        return ans

    values = solve(u, depth)
    return np.sqrt(w @ ((u**3 + (1 - u)**3) * (values - 6*u*(1-u))**2) / 4)


def main():
    print("Python, NumPy, SciPy:", sys.version.split()[0], np.__version__, scipy.__version__)
    quadrature = [[n, *physical(n, "U"), *physical(n, "B")]
                  for n in [32, 48, 64, 96, 128, 256]]
    save("quadrature.csv", ["intervals", "flux_U", "kernel_U", "flux_B", "kernel_B"],
         quadrature)
    rows = []
    gap_a, gap_b = 0.0, 0.0
    for level in LEVELS:
        for budget in BUDGETS:
            end, used, general_error = general(budget, level)
            n = int(min(budget, np.floor(level / PI)))
            sym_error = symmetric(n, level)
            rows.append([level, budget, end, used, general_error, n, sym_error])
            gap_a = max(gap_a, abs(general(budget, level, 64)[2] - general_error))
            gap_b = max(gap_b, abs(symmetric(n, level, 512, 2, 3) - sym_error))
    save("budgets.csv", ["L", "N", "T", "queries_A", "spectral_error_A",
                         "queries_B", "physical_error_B"], rows)
    over = []
    gap_c = 0.0
    for n in (2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32):
        value = symmetric(n, 12)
        over.append([n, value, symmetric(n, np.inf)])
        gap_c = max(gap_c, *(abs(symmetric(n, l, 512, 2, 3) - symmetric(n, l))
                             for l in (12, np.inf)))
    save("bandwidth.csv", ["n", "noisy_error", "exact_error"], over)
    print("Maximum changes on refinement (A, B, bandwidth):", gap_a, gap_b, gap_c)
    roots = (np.array([30 - np.sqrt(60), 30 + np.sqrt(60)])) / 42
    h = quad(lambda u: u * abs(10 - 30*u + 21*u**2), 0, 1, points=roots)[0]
    print("H(h)/ETA:", h)
    for law in ["U", "A", "B"]:
        t = np.linspace(0, 64, 641)
        flux, source, kernel = spectra(t, law)
        assert max(abs((2*kernel-1)*flux - source)) < 1e-13
        assert kernel[0] == 0.5
    assert all(row[3] <= row[1] and row[5] <= row[1] for row in rows)
    print("Transfer identities, first moments and query budgets checked.")


if __name__ == "__main__":
    main()
