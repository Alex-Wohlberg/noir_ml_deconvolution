#!/usr/bin/env python
"""Tweedie deviance as an auxiliary x0-space term, and the test that decides
whether it is worth wiring into train_conditional_diffusion.py.

WHY NOT THE eps-LOSS.  The DDPM objective ||eps - eps_theta||^2 is NOT a
distributional assumption about star fields.  eps is drawn by us from N(0,I);
MSE is exact regression onto a variable whose law we control.  eps is symmetric
about zero, has no point mass, and is negative half the time -- Tweedie
deviance is undefined there (it needs y >= 0, mu > 0).  So the training loss
cannot simply be swapped.  The only well-posed entry point is an AUXILIARY term
on the Tweedie estimate x0_hat = (x_t - sqrt(1-ab) eps_theta)/sqrt(ab), scored
in LINEAR FLUX against the ideal patch.  (Note the collision: "Tweedie" here is
Tweedie's FORMULA, a different object from Tweedie's DISTRIBUTION below.)

WHAT THIS SCRIPT MEASURES.  CLAUDE.md 8 lists "the background floor --
reconstructions hold the sky off zero where the truth sits on it" as open.
That is a zero-inflation failure, which is exactly what Tweedie is for.  The
question is whether the Tweedie deviance supplies a gradient mechanism at
y_true = 0 that the incumbent asinh-MSE does not.
"""
import numpy as np
import torch


def tweedie_deviance(mu, y, p=1.5, eps=1e-8):
    """Unit Tweedie deviance, the loss form from Thavabalasingam's article.

        L(mu; y) = -y * mu^(1-p)/(1-p) + mu^(2-p)/(2-p)

    mu must be strictly positive (hence `eps`); y must be >= 0.  Dropping the
    a(y,phi,p) normaliser is legitimate -- it has no mu dependence.
    """
    mu = mu.clamp_min(eps)
    return (-y * mu.pow(1 - p) / (1 - p) + mu.pow(2 - p) / (2 - p))


def asinh_mse(mu, y, beta, A, eps=1e-8):
    """The incumbent: MSE in the asinh domain the whole pipeline trains in."""
    z = lambda v: torch.asinh(v / beta) / A
    return (z(mu.clamp_min(eps)) - z(y)) ** 2


def grad_at(loss_fn, mu_vals, y_val):
    g = []
    for m in mu_vals:
        t = torch.tensor([float(m)], dtype=torch.float64, requires_grad=True)
        loss_fn(t, torch.tensor([float(y_val)], dtype=torch.float64)).backward()
        g.append(float(t.grad))
    return np.array(g)


if __name__ == "__main__":
    beta, A = 246.92922973632812, 7.3842756966410406   # m32_sim_f435w ideal
    mus = np.array([1e-3, 1e-2, 0.1, 1.0, 10.0, 50.0, 247.0])

    print("GRADIENT PRESSURE TOWARD ZERO where the truth is EXACTLY zero")
    print("(y_true = 0; dL/dmu > 0 means the loss pushes mu down)\n")
    g_as = grad_at(lambda m, y: asinh_mse(m, y, beta, A), mus, 0.0)
    out = {p: grad_at(lambda m, y: tweedie_deviance(m, y, p), mus, 0.0)
           for p in (1.3, 1.5, 1.7)}

    print(f"{'mu (flux)':>11} {'asinh-MSE':>13} {'Tweedie1.3':>13} "
          f"{'Tweedie1.5':>13} {'Tweedie1.7':>13}   ratio T1.5/asinh")
    for i, m in enumerate(mus):
        r = out[1.5][i] / g_as[i]
        print(f"{m:11.4g} {g_as[i]:13.4g} {out[1.3][i]:13.4g} "
              f"{out[1.5][i]:13.4g} {out[1.7][i]:13.4g}   {r:14.3g}")

    print("\nANALYTIC LIMITS as mu -> 0+ with y_true = 0:")
    print("  asinh-MSE : dL/dmu = 2*asinh(mu/beta)/(A^2*sqrt(beta^2+mu^2))")
    print(f"              ~ 2*mu/(A^2*beta^2) = {2/(A**2*beta**2):.3g} * mu  ->  0")
    print("              VANISHING. No pressure to reach exact zero; the floor")
    print("              is a free parameter the loss stops caring about.")
    print("  Tweedie   : dL/dmu = mu^(1-p)  ->  +infinity  for p in (1,2)")
    print("              DIVERGENT. Unbounded pressure onto the zero floor.")
    print("\n  This is the one real mechanism Tweedie adds for this project.")

    # --- and the cost: what it does to the bright end ---------------------
    print("\n" + "=" * 70)
    print("THE COST: relative weight on a BRIGHT pixel vs a faint one")
    print("(curvature d2L/dmu2 at y=mu, normalised to mu=50)")
    for name, w in [("asinh-MSE", 1.0 / (beta ** 2 + mus ** 2)),
                    ("Tweedie p=1.5", mus.clip(1e-8) ** -1.5)]:
        ref = w[np.argmin(abs(mus - 50))]
        print(f"  {name:>14}: " + "  ".join(f"{v/ref:8.3g}" for v in w))
    print(f"  {'mu':>14}: " + "  ".join(f"{v:8.4g}" for v in mus))
