# Optimal Mellin sampling for inverse problems in growth–fragmentation equations

Companion code and synthetic numerical data for Section 9, Tables 1–2, and Figure 1 of the manuscript

> Rongsheng Huang, *Optimal Mellin sampling for inverse problems in growth–fragmentation equations*.

All data are synthetic. The calculations use no external dataset, network connection, random generator, or input file.

## Repository layout

| Path | Description |
| --- | --- |
| `reproduce.py` | Self-contained script for Section 9, Tables 1–2, and Figure 1 |
| `quadrature.csv` | Table 1: flux and kernel errors for the uniform law U and Beta(2,2) law B |
| `budgets.csv` | Table 2 and Figure 1(a): budgets at L = 12, 36, infinity |
| `bandwidth.csv` | Figure 1(b): forced-bandwidth errors for L = 12 and exact data |
| `checks.txt` | Console output from the reference run |
| `requirements.txt` | Required Python packages |

## Requirements

Python 3 with NumPy and SciPy:

```text
pip install -r requirements.txt
```

The reference run used Python 3.12.14, NumPy 2.3.5, and SciPy 1.17.0.

## Running the tests

From the repository root, run

```bash
OPENBLAS_NUM_THREADS=1 python reproduce.py
```

For a shell that does not support the environment-variable prefix, run `python reproduce.py`. In PowerShell, use

```powershell
$env:OPENBLAS_NUM_THREADS=1; python reproduce.py
```

Each run writes three CSV files to the current directory and replaces files with the same names. The reference console output is in `checks.txt`. Small differences in floating-point results may occur across library versions and processors, especially near roundoff. The CSV files use a decimal point and a comma field separator.

## Output guide

1. `quadrature.csv` corresponds to Table 1. Each row uses J trapezoidal intervals in log size. The other four columns give the largest absolute flux and kernel errors over t = 0, 0.05, ..., 6.30 for the uniform law U and the Beta(2,2) law B. Table 1 shows three significant figures.

2. `budgets.csv` contains the results for all 13 budgets at L = 12, 36, and infinity. The string `inf` means zero added error. Otherwise the complex perturbation is exp(-L) exp(i sqrt(2) t) at positive frequency t. L = 36 is comparable to the roundoff scale for values near one.

   | Column | Meaning |
   | --- | --- |
   | `N` | maximum number of positive frequencies |
   | `T` | number of unit intervals for the asymmetric law A |
   | `queries_A` | actual number of Chebyshev nodes used for A |
   | `spectral_error_A` | L2 error on the frequency line with measure dt/(2 pi) |
   | `queries_B` | number of consecutive positive integers used for B |
   | `physical_error_B` | L2 error on (0,1) with weight u^3 for B |

   Table 2 selects L = 36 and `inf`, then N = 4, 8, 16, 32, 48, 64, 128, 256. Errors are printed to six decimal places. Figure 1(a) plots `physical_error_B` against N for L = `inf` and 36 using all 13 budgets on logarithmic axes.

3. `bandwidth.csv` corresponds to Figure 1(b). It forces the estimator for B to keep frequencies 1 through n, even beyond the prescribed cutoff. Plot `noisy_error` (L = 12) and `exact_error` (L = `inf`) against n, using a logarithmic vertical axis. The denominator threshold is recomputed at n.

## Implementation notes

`ETA` in the code is gamma = 1/32 in Section 9.2. The function `physical()` computes flux data by quadrature using the physical expressions for U and B. The function `spectra()` supplies the exact comparison values and known source. In the finite-budget tests, `quotient()` uses the analytic flux and adds the specified deterministic error before applying the threshold.

The script repeats the calculations at higher resolution. The number of Gauss–Legendre nodes increases from 32 to 64 for A and from 256 to 512 for B. For B the second run also uses three aliases and two Neumann corrections in place of two aliases and one correction. The reported maxima are absolute changes in the computed error norms. The script also checks the transfer identity on a finite grid, the first moments, and the measurement counts. These diagnostics test the examples only. The mathematical bounds in Sections 5–8 are proved analytically.

## License

MIT License; see `LICENSE`.
