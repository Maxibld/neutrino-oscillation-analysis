# Extraction of Muon Neutrino Oscillation Parameters

Computational Physics Project — Imperial College London, December 2024.

**Author:** Maximilien Beliard

[Read the full report (PDF)](report.pdf)

## Overview

This project investigates muon neutrino oscillations using
simulated data from the T2K experiment. The aim is to extract
neutrino oscillation parameters through the minimisation of a
Poisson negative log-likelihood.

The analysis considers a baseline of 295 km and an energy
spectrum divided into 200 bins between 0 and 10 GeV.

The model is progressively extended from one to four
dimensions, incorporating detector resolution and the
energy dependence of the neutrino interaction cross-section.

## Numerical methods

Four optimisation algorithms were implemented in Python:

- Parabolic interpolation and multidimensional coordinate minimisation.
- Newton's method using numerical gradients and Hessians.
- Quasi-Newton method using the Davidon–Fletcher–Powell (DFP)
  algorithm and Armijo line search.
- Simulated annealing.

The algorithms were tested on the Ackley and McCormick
benchmark functions before being applied to the
multidimensional likelihood.

Parameter uncertainties were estimated using bisection
and likelihood variations.

## Physical model

The four fitted parameters are:

- θ₂₃: atmospheric neutrino mixing angle.
- Δm²₂₃: neutrino mass-squared splitting.
- σ: Gaussian detector-smearing parameter.
- α: energy-dependent cross-section scaling parameter.

## Results

The four-dimensional fit yielded the following best-fit
parameter values:

| Parameter | Best-fit value |
|---|---|
| θ₂₃ | 1.12 π/4 |
| Δm²₂₃ | 2.27 × 10⁻³ eV² |
| σ | 6.67 × 10⁻² |
| α | 0.740 GeV⁻¹ |

The coordinate minimisation and quasi-Newton methods
both reached a minimum objective value of approximately
36.9. The four-parameter model yielded a goodness-of-fit
p-value of 0.28.

Further details, comparisons between optimisation methods,
uncertainties and limitations are discussed in the report.

## Running the code

Install the required Python libraries:

    pip install -r requirements.txt

Place the original simulated dataset, data_netrino.txt,
in the same directory as the Python script.

Run:

    python neutrino_oscillations.py

The script generates survival probability curves,
likelihood contours, optimisation trajectories and
comparisons between predicted and observed event rates.

## References

The physical background, numerical methodology and
references are provided in the accompanying report.

Department of Physics, Imperial College London, 2024.
