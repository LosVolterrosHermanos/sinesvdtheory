# Sine SVD Theory: Deterministic-Equivalent Loss Curves

This repository contains code for computing deterministic-equivalent risk trajectories for **spectral gradient updates** of the form

$$\widetilde{G} = \varphi(GG^\top)\,G,$$

where $\varphi$ is a spectral function applied to the gradient's left Gram matrix. Different choices of $\varphi$ yield different optimizers:

| `--phi` flag | $\varphi(x)$ | Algorithm |
|---|---|---|
| `x` | $1$ (identity) | SGD |
| `invsqrt` | $x/(x+\varepsilon)^{3/2}$ | Regularized inverse square root (Sine SVD) |
| `ns` | Newton-Schulz polynomial | Muon |

The script `muon_loss_curve_v2.py` solves a fixed-point system for the resolvent deterministic equivalent on a complex contour, then uses it to predict the risk $\mathcal{R}(t)$, projected drift, and projected variance at each step of gradient descent. These predictions are compared against JAX Monte Carlo simulations.

## Sine SVD (`--phi invsqrt`): works well

The regularized inverse-square-root nonlinearity $\varphi(z) = z/(z+\varepsilon)^{3/2}$ gives clean, stable predictions that match simulation to within noise:

```bash
python muon_loss_curve_v2.py --d 100 --B 100 --n-contour 300 --phi invsqrt \
  --eta 1.0 --lr 0.01 --n-steps 300 --contour-xmax 40 --contour-xmin 0.01 \
  --contour-diag --n-newton-update 3
```

![Sine SVD validation](muon_loss_curve_v2_invsqrt.png)

The theory (red dashed) and simulation (blue solid) are essentially indistinguishable in the risk trajectory (top left), and the v4 fixed-point residual (bottom right) stays at machine precision (~$10^{-14}$) throughout.

## Newton-Schulz / Muon (`--phi ns`): numerically fragile

The Newton-Schulz variant is much more sensitive to the choice of contour parameters. In theory, the contour integral does not depend on the contour at all (by Cauchy's theorem). In practice, the NS polynomial $\varphi$ has large oscillations outside its convergence region (see the quintic recurrence), which makes the numerical contour integration highly finicky:

```bash
python muon_loss_curve_v2.py --d 100 --B 100 --lr 0.01 --n-steps 300 \
  --contour-xmin 0.001 --contour-diag --n-newton-update 3 --contour-xmax 40 \
  --n-contour 320 --eta 0.05 --phi ns
```

![Newton-Schulz validation](muon_loss_curve_v2_ns.png)

There is a visible gap between theory and simulation in the risk trajectory, and the fixed-point residual is orders of magnitude noisier than the `invsqrt` case. Small changes to `--eta`, `--n-contour`, `--contour-xmax`, or `--contour-xmin` can significantly affect the quality of the prediction.

## Requirements

- Python 3.8+
- NumPy, SciPy, matplotlib, tqdm
- JAX (for simulations; not needed if running `--no-sim`)
