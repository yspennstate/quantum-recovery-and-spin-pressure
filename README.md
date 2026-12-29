# Quantum recovery, entanglement distillation and the pressure of a spin system

Yitzchak Shmalo · The Hebrew University of Jerusalem · 29 December 2026

[Download the paper](https://raw.githubusercontent.com/yspennstate/quantum-recovery-and-spin-pressure/main/Recovery.pdf) · [LaTeX source](Recovery.tex) · [Finite checks](check.py) · [Results](checks.json) · [Contributions and review](PROVENANCE.md)

## Abstract

In the Haar Hayden–Preskill model the optimal recovery score is, up to universal factors, the larger of the blind guessing score and the one-shot distillation fidelity of the initial entangled pair at a prescribed rank. With high probability a single draw works for every choice of Schmidt weights in a fixed basis. The Petz decoder attains the comparison for the diamond score and Bell fidelity. For finite-range quantum spin systems we determine the recovery exponent from the pressure, with a logarithmic error in the log score on a chain and a surface-order error in higher dimensions. A partial swap of two copies gives a lower bound on the Gibbs mass of a spectral window. For independent spins we compute the worst loss in the rank estimate up to a vanishing error. The bound holds through phase coexistence and allows the local couplings to be selected after the draw. A finite grid of ranks recovers pressure differences to the same accuracy per site. In the square-lattice Potts model with at least five colours the latent heat gives the length of an affine interval in the recovery exponent.

## Reading guide

* Theorem 4 compares six recovery scores with one rank-constrained optimization problem. The comparison is multiplicative even when the score is small.
* Theorems 8 and 9 bound the finite-volume error. A partial swap between two copies controls the probability of a narrow window of energies, including for Hamiltonians with noncommuting terms.
* Theorem 11 and Corollary 12 compute the worst loss in the rank estimate under an explicit normal approximation. They cover products of unequal spins with bounded single-site log probability ratios and growing total variance at the last tilt. The additive constant applies to the rank estimate. Passing to recovery scores introduces a further bounded error.
* Theorem 13 gives the additional assumptions needed to vary the preparation basis. Corollaries 14–16 recover pressure differences and describe a first-order transition in the square-lattice Potts model.

## Reproduction

Build the paper with pdfLaTeX three times for cross-references. The checks require Python 3 and NumPy. From the repository root run

```sh
pdflatex -no-shell-escape -halt-on-error Recovery.tex
pdflatex -no-shell-escape -halt-on-error Recovery.tex
pdflatex -no-shell-escape -halt-on-error Recovery.tex
python check.py
```

The program generates its own inputs with seed 872910. It raises an exception if a tested inequality or identity exceeds its tolerance. Compare the counts and residuals with [the reference run](checks.json). Floating-point residuals can vary with the linear algebra library. The [checksums](SHA256SUMS) identify the distributed files.

The arguments are analytic. Finite calculations check normalizations and selected steps. They cannot prove a concentration estimate, a thermodynamic limit or the uniform asymptotic formula. The model uses global Haar evolution with equilibrium preparation. It supplies no implementation complexity bound for a decoder.
