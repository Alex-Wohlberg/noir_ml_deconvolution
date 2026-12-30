# Diffusion-Prior Deconvolution of Crowded Stellar Fields

A reference document: the math, the ideas, the methodology, and the history of this
project — written to be read end to end and turned into a talk.

Working directory: `~/noir_ml/mycode` (solvers, training, evaluation).
Shared team repo: `~/noir_ml/global/ml-decon` (datasets, checkpoints, the shared
model-agnostic evaluation contract).

---

## 1. The problem in one paragraph

A ground- or space-based telescope pointed at a nearby galaxy (M31, M32) does not
record the stars; it records the stars convolved with a point-spread function and
buried in noise. In a *crowded* field — resolved stellar populations where sources sit
~6 pixels apart against a PSF ~2–3.4 pixels wide — the blur does not just soften the
image, it **merges neighbouring stars into single blobs**. The science downstream
(luminosity functions, colour–magnitude diagrams, star-formation histories) needs a
*catalogue*: positions and fluxes of individual stars. So deconvolution here is not an
aesthetic restoration task. It is a measurement instrument, and it is judged by
completeness, purity, and photometric accuracy — not by PSNR.

The project asks: **can a diffusion model, used as a learned prior inside a classical
inverse-problem solver, beat classical sparse deconvolution at this measurement task?**

The answer that emerged over ~two months of measurement is nuanced and is the spine of
any talk about it:

> The prior only helps when it is **conditioned on the measurement**. Every
> unconditional learned prior tried here was *worse than no prior at all*. And the
> classical data-fidelity term is not decoration on top of the generative model — it is
> what makes the output **measurable** rather than merely plausible.

---

## 2. The forward model

### 2.1 The operator

```
b  =  g · (k ∗ x)  +  s  +  n
```

| symbol | meaning |
|---|---|
| `x` | the **ideal** image — the underlying intensity field (what we want) |
| `k` | the PSF, unit sum |
| `g` | gain / photometric scale between the two frames |
| `s` | sky pedestal (diffuse galaxy light, unmodelled by a point-source truth) |
| `n` | noise (photon + read) |
| `b` | the **observed** image |

Vocabulary is binding across the team repo: `observed` / `ideal` / `predicted`. Never
`lr`/`hr`, never `gt`. This is deconvolution, not super-resolution, and the names should
not imply otherwise.

Convolution is diagonalised by the FFT, `K = F(k)`, which is what makes every solver
below cheap: the data subproblem is a single Fourier division, not an inner CG loop.

### 2.2 Why it is hard: bandwidth, not algorithm

The decisive controlled experiment of the project (2026-08). Take a *sharp* patch, blur
it with a **known** isotropic Gaussian σ = 1.0, and hand all three solvers that exact
kernel:

| method | completeness | spurious | peak/truth |
|---|---|---|---|
| Graikos (score) | 94.2% | 12.3% | 0.996 |
| RED | 91.7% | 4.3% | 0.958 |
| SGPnP-PGM | 92.6% | 5.9% | 0.903 |
| *the same solvers on the real PSF* | *62–82%* | *10–31%* | *0.42–0.68* |

The methods and the prior are fine. **The ceiling is the operator.** The MTF at
Nyquist/2 is 0.020 for the real PSF versus 0.291 for the σ=1.0 Gaussian — the real
kernel passes ~2% of mid-frequency power. No regulariser restores what the operator
deleted. (Corrected en route: an earlier "the PSF is cross-shaped" diagnosis was a
metric artifact — comparing pixels at equal *index* offset, when a diagonal pixel at
index r sits at distance r√2. Measured at fixed Euclidean radius the PSF is *more*
isotropic than a Gaussian.)

#### 2.2.1 The m32 ceiling, and the retirement of m31f11 (2026-12-15)

The same argument, measured again on the two simulated fields, and this time it
**retires a baseline**. Effective MTF of the operator each solver actually faces —
azimuthally averaged `|F(observed)| / |F(truth)|` on a 1024² tile, each curve
normalised at low frequency:

| field | @Nyq/4 | **@Nyq/2** | @Nyq | truth concentration |
|---|---|---|---|---|
| m32 sim F435W | 0.297 | **0.070** | 0.041 | **1.0000** |
| m32 sim F555W | 0.269 | **0.024** | 0.012 | **1.0000** |
| M31f11 F475W | 0.836 | **0.452** | 0.207 | 0.524 |
| M31f11 F814W | 0.753 | **0.465** | 0.329 | 0.474 |

At Nyquist/2 M31f11 passes ~0.45 against m32's 0.024–0.070 — **a factor of 6 to 19**.
Read that against §2.2's own control: the σ=1.0 Gaussian passed **0.291** and every
solver hit 92–94%; the real PSF passed **0.020** and they fell to 62–82%. **M31f11 is
easier than this project's synthetic best case.** m32 sits at the real-PSF end.

Two causes compound, both in the same direction:

1. **M31f11's target is already deconvolved.** Its truth is an ACS **DRZ** frame
   (`D001KERN='lanczos3'`, `NDRIZIM=8`), so the drizzle kernel did part of the job *to
   the truth* — concentration 0.47–0.52 against a delta's 1.0000, plus 5.7–6.8% negative
   pixels from sinc ringing and **zero** exact zeros. m32's truth is a pure delta
   catalogue render: 94.8% exact zeros, concentration 1.0000, no negatives,
   `truth[floor(y),floor(x)] / 10^(-0.4(mag-25.187))·45000 = 1.00000` at p10, median and
   p90. They are different *kinds of object*, so the task is not the same task.
2. **Its operator preserves 6–19× more mid-frequency power.**

**So: can m32 be recovered as well as m31f11? No, and that is not an algorithm
failure.** At MTF@Nyq/2 of 0.024–0.070 the information needed to reach 0.45-level
performance is not in the data. The m32 ceiling is the operator, exactly as §2.2 says.

**And M31f11's numbers were never a target to chase.** Its MTF@Nyquist of 0.21–0.33 is
*high* — the signature of **undersampling** (FWHM 1.15–1.47 px, below the 2-px Nyquist
limit), i.e. aliased power masquerading as resolution. A model trained there learned to
invert an aliased operator and under-sharpened badly on the real `ef` frame:
concentration 0.092 against l160's 0.297. m32 sim's FWHM 3.14 px matches the real `ef`
frame's 3.10 px.

> **M31f11 is RETIRED as a baseline.** Do not table its metrics beside m32's, and do not
> read the difference as a deficit to close. m32 is the honest testbed; m31f11 is the
> flattering one. This is the same correction as the 75-star ranking (Phase 5): a
> comparison that was valid in its own narrow frame and misleading the moment it was
> generalised.

Caveat kept: the MTF curves come from a windowed, radially binned division on one tile,
so treat them as order-of-magnitude. The 6–19× ordering is robust; the third decimal is
not.

### 2.3 The second hard bound: confusion

Every M31 patch is **confusion-limited**: ~107–131 sources per 64×64 patch at 5σ,
median ~119. Sources sit ~6 px apart; after a ~2 px PSF they overlap by construction.
Consequences that shape the whole evaluation:

- Per-source photometry over the *full* population is not well-posed for **any** method
  at this density. Aperture background annuli are contaminated by neighbours.
- The detection ceiling is not 100%: run the detector on the **truth image** and it
  scores 88.3% completeness. That is the ceiling every table is measured against.
- Confusion-proof metrics (whole-patch total flux, peak height, concentration) are the
  trustworthy ones.

Later, on the m32 `ef` field, this was made quantitative against the literature: the
reconstruction's completeness tracks the **Olsen, Blum & Rigaut (2003)** crowding
prediction for a **1.5 px beam** to within ~2 pp from the bright end down to mag ~2,
while the raw seeing-limited (3.4 px) curve sits far below. That is the cleanest
statement of what the method buys: *the reconstruction delivers roughly the completeness
of a 1.5 px beam, and it is confusion-limited rather than algorithm-limited over that
range.*

---

## 3. The representation: the asinh domain

Star fields have a ~6000:1 dynamic range. A neural network trained on raw flux sees
nothing but the brightest star; trained on `log`, the noise floor explodes. The whole
pipeline therefore lives in an **asinh stretch**:

```
z = asinh(x / β) / A          (flux → network space)
x = β · sinh(z · A)           (exact inverse)
```

- **β** — softening scale, set from the background noise σ. Linear below β, logarithmic
  above, so the noise floor passes through un-amplified while stars are compressed.
- **A** — range constant, set so the 99.9th percentile of the *blurry* pixels maps to
  z = 1. The blurry domain bounds the dynamic range the loop will push through the
  transform, so the loop stays inside the range the prior was trained on.
- Negative background pixels **pass through untouched** (asinh is odd). There is no
  clip at zero — clipping biases faint photometry upward.
- A net-space affine `x_net = z/0.20 − 1` was needed because raw-z sharp data has
  std ~0.09 against unit diffusion noise, so "predict blank" is loss-optimal and the
  prior collapses to noise.

**This transform is also the source of the project's most persistent artifact.** Because
`x = β sinh(zA)`, the flux sensitivity `dx/dz` grows exponentially at the top of the
range:

```
z = 0.90  →  flux  469     0.01 of z is worth   67 flux
z = 0.95  →  flux  914     0.01 of z is worth  130
z = 1.00  →  flux 1780     0.01 of z is worth  254
```

The solver is essentially **exact** on mid-brightness sources (flux/truth 1.003,
peak/truth 0.990, concentration matching the truth to three decimals). On the brightest
patches, a normalised peak error of only −0.034 becomes a ~580-flux deficit on a
~1240 peak — which is precisely the observed peak/truth 0.80, and the missing flux is
what appears as the **bright-source halo**. The halo is a *normalisation* pathology, not
a solver or PSF pathology. Two attractive explanations were tested and refuted: iterate
averaging (`--avg-last`, moves the halo 3%) and the x0 clamp (raising it 1.0 → 1.3 moves
it 0.5%).

**The failed alternative, worth one slide.** Train on *linear* patches with the loss
measured through the asinh stretch, so the model's state space is not compressed at the
bright end. It failed, and the failure is instructive: what matters is the **target's
std against ε ~ N(0,1)**. Tweedie gives `x0_err = ε_err · √((1−ᾱ)/ᾱ)`; with a p100
min-max anchor the data std is 6.7e-4, so the accuracy the anchor *demands* exceeds
what the model delivers everywhere except t ≤ 1 — and at t=999 the required ε accuracy
is 3.3e-8, below float32 epsilon. No amount of training reaches it. The fix is not to
normalise the target at all (raw std 3.93 is already within 4× of what a DDPM assumes).

---

## 4. The prior: a conditional diffusion model

### 4.1 DDPM in 40 seconds

Forward: `x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε`, ε ~ N(0, I). A network `ε_θ(x_t, t)`
predicts the noise. Two things are then available:

- **Tweedie / posterior mean** — one step:
  `x̂_0 = (x_t − √(1−ᾱ_t) · ε_θ) / √ᾱ_t  =  E[x_0 | x_t]` **exactly**.
- **DDIM chain** — iterate down a timestep grid; at η = 0 this is the probability-flow
  ODE, whose pushforward of `p_t` is exactly `p_0`, so it returns a **sample**.

The equivalent additive noise level of a timestep is
`σ(t) = √((1 − ᾱ_t)/ᾱ_t)`, which is how a solver's denoising strength is mapped onto a
timestep.

### 4.2 Sample vs. mode — the conceptual correction

The standing justification for long chains ("one step gives the mean, the chain gives
the mode") is **wrong on the second half**, and getting this right reframed the solver
design:

- One Tweedie step is the posterior **mean**. Its Jacobian is `Cov(x_0|x_t)/σ²`, so it
  shrinks every direction the posterior is unsure about, and its output lies in the
  **convex hull** of the prior's support — it can never return an on-manifold star field.
- The DDIM chain returns a **sample**, not a mode.
- The provable mode-finder is repeated `x ← D_σ(x)` at **fixed** σ — that is mean-shift
  with a Gaussian kernel, it monotonically increases `p_σ`, and its fixed points satisfy
  `∇ log p_σ = 0`.

**Why the chain works anyway:** where `p` concentrates on a discrete set or a
low-dimensional manifold — sparse point sources — *samples are modes* and the mean is
neither. Two-point model `p = ½δ(−μ) + ½δ(+μ)` gives `D_σ(x) = μ tanh(μx/σ²)`, so at
σ = 3μ one Tweedie step returns 0.32μ (a 3× amplitude deficit) while the PF-ODE lands
exactly on ±μ.

**And the trap:** in that same model, for σ² > μ² the smoothed density `p_σ` is
**unimodal and its mode *is* the mean**. Mode-seeking only separates from the mean once
σ is small. So **annealing is not a refinement, it is the whole mechanism** — confirmed
experimentally, since a flat-ρ (non-annealed) arm degrades every metric at once
(concentration 0.789, spurious 46.3%).

### 4.3 Architecture: a flat CNN, not a U-Net

Sharp patches have sub-pixel spatial autocorrelation and an approximately flat power
spectrum. There is no multi-scale structure for a U-Net pyramid to exploit, and
downsampling would destroy exactly the point-source statistics that matter. So: a
DnCNN-style flat stack with a **dilation pyramid (1,2,3,4,4,3,2,1)** = 41 px receptive
field on 64×64 patches, **FiLM** (scale/shift) timestep conditioning, and the observed
patch concatenated as a **second input channel at every diffusion step**.

### 4.4 Why conditional — the single most important experimental result

An unconditional prior knows what star fields look like, but nothing about how a
*specific* observation constrains the reconstruction. The conditional model learns
`p(ideal | observed)`, so its z-update is a posterior sample and it can **place**
sources; the data term then only has to keep it honest.

Measured on 8 held-out m32 patches, ADMM identical across arms, **only the network
changed**:

| prior | conditional? | trained on | compl | spur | conc | phot scatter |
|---|---|---|---|---|---|---|
| truth (ceiling) | | | 100% | 0% | 0.830 | 0 |
| **conditional** | yes | m32 | **68.7%** | 41.8% | **0.824** | **0.034** |
| no prior (Wiener) | – | – | 59.9% | 59.3% | 0.258 | 0.097 |
| conditional | yes | m31 | 47.5% | 62.3% | 0.623 | 1.249 |
| flat CNN v3 | **no** | m31 | 47.5% | 69.6% | **0.068** | 0.190 |
| **same weights, null token** | **no** | m32 | 18.4% | 78.8% | **0.019** | — |

The **null-token row is the clean experiment**: same weights, same training data,
conditioning replaced by the null token the checkpoint was trained to accept
(p_uncond = 0.15). Concentration collapses 0.824 → 0.019. **Conditioning, not the
training field, is what makes the prior work.** And an unconditional prior is *worse
than no prior*: flat-CNN lands at concentration 0.068 against the Wiener solve's 0.258
and the raw input's 0.084 — it drains flux monotonically and does not sharpen at any
timestep.

The mechanism: an unconditional prior can only denoise toward its training
distribution, and on m31 that distribution is a *populated sky* (51.9% exact zeros)
against an m32 catalogue truth that is 95.6% zeros — so it fills background instead of
sharpening.

The same result reproduced independently inside DPS (`--guidance 0` → 47.4%
completeness, 65.9% spurious, concentration 0.049) and via a cheap go/no-go diagnostic
worth reusing on any denoiser-prior: a step `x ← x − γλg` with `g = x − D(x)` reduces
`‖x − truth‖` only when `g · (x − truth) > 0`. Measure `cos(g, x − truth)` per t. On the
unconditional net it reads −0.467 at t=5, −0.273 at t=50, +0.459 at t=200 — useful only
at high t, actively harmful below t≈75. **Ten forward passes (~1 min) correctly
predicted the outcome of a 100-minute sweep.**

---

## 5. The solvers

All five share the same forward operator, the same detection/scoring path, and differ
only in how the prior enters.

### 5.1 PnP-ADMM (the workhorse)

```
minimise  ½‖Ax − b‖²  +  λ·Ψ(z)     s.t.  z − x = 0
```

Three cheap steps per outer iteration:

```
x^{k+1} = argmin_x ½‖Ax−b‖² + (ρ/2)‖x − (z^k − u^k)‖²
        = F⁻¹[ (conj(K)·B + ρ·F(z^k − u^k)) / (|K|² + ρ) ]        ← EXACT, one FFT solve
z^{k+1} = D_σ(x^{k+1} + u^k)                                       ← diffusion prior here
u^{k+1} = u^k + x^{k+1} − z^{k+1}                                  ← dual ascent
```

Timestep selection follows the paper's heuristic: match `σ(t) = √((1−ᾱ_t)/ᾱ_t)` to the
ADMM denoising level `√(λ/ρ)`.

**Why the x-update matters structurally.** Gradient descent on `½‖Ax−b‖²` with a
band-limited `A` amplifies exactly the frequencies the PSF suppressed (with λ=0: 43% of
pixels clamped, background scatter 540× the truth). ADMM's x-update is a single exact
Fourier solve with a **ρ ridge**, so `(|K|² + ρ)` is bounded away from zero and those
modes are damped rather than amplified.

`x`, `z`, `u` all live in **physical flux**, because `A` is linear only there. The
denoiser wraps the normalisation around the model call and clamps `x̂_0` to [0,1] in
normalised units before inverting — the asinh inverse is explosive (normalised 1.2 →
14× flux error; 2.0 → inf in float32).

References: Venkatakrishnan, Bouman & Wohlberg (2013) for the PnP-ADMM framework;
Deutsch for the conditioned-diffusion-prior variant.

### 5.2 RED

Regularisation-by-denoising: use the denoising **residual** `x − D(x)` as a gradient.
Cheap, elegant, and — as measured here — carrying a caveat: `R = ½xᵀ(x − D(x))` goes
**negative** at t = 50–200 even with a correct deterministic denoiser. RED assumes a
contractive denoiser with symmetric Jacobian; this one is neither at those levels, so
the logged "objective" is not an objective and convergence cannot be read from it.

### 5.3 DPS (Chung et al. 2022)

Bayes gives the measurement term **additively** — no CFG-style subtraction:

```
∇ log p(x_t | y)  =  ∇ log p(x_t)  +  ∇ log p(y | x_t)
                     [ the network ]   [ the operator ]
```

`p(y|x_t)` is intractable for t > 0 (y was measured on the clean `x_0`), so DPS
substitutes the Tweedie estimate `p(y|x_t) ≈ p(y|x̂_0(x_t))` and **differentiates through
the network**. That Jacobian is the whole method and the reason this is not PnP with
extra steps.

Three problem-specific details that were load-bearing:

1. **Per-patch residual normalisation.** The val patches span an 18× brightness range;
   one pooled norm hands essentially all the guidance to the brightest patch.
2. **Straight-through x0 clamp.** A hard clamp would zero the guidance gradient on every
   out-of-range pixel — early in the chain, most of them.
3. **`--step-cap` is a trust region and is not cosmetic: without it the problem diverges
   in the first step.** Two factors multiply — Tweedie's `1/√ᾱ_t` ≈ 300 at t=999, and
   the asinh seam's `β·A·cosh(zA)` ≈ 2.1e3 at the clamp ceiling. Measured: `z_rms`
   19776 after one step, against a target whose 99th percentile is 0.077.

### 5.4 SGPnP (stochastic generative PnP)

Keeps **two** noise scales per iteration: `σ_cond` picks the timestep, `σ_inject` is
extra noise added before denoising (the "stochastic generative" part — optimising a
Gaussian-smoothed objective, which helps escape strict saddle points). One Tweedie step
per **outer** iteration with `σ_cond` annealed.

Its theorems guarantee convergence to a critical point of `g − log p̂` for the *learned*
prior — **convergence, not correctness**, which is the right caveat to state out loud
given that the unconditional `p̂`'s gradient provably points the wrong way here.

### 5.5 FISTA-L1 — the classical baseline

```
min_x  ½‖Ax − b‖²  +  τ‖x‖₁     s.t.  x ≥ 0
```

The right baseline, because the ideal is genuinely sparse **in the pixel basis** — a
field of delta functions. No transform needed. Two FFTs per iteration, so tens of
thousands of iterations are free, which matters: the problem is ill-conditioned
(cond(AᵀA) ~ 1e8) and L1 completeness climbs for *thousands* of iterations
(43% @300 → 55% @1000 → 71% @5000 → 74% @8000). **Never judge a regulariser at 300
iterations.**

Its characteristic failure is **LASSO shrinkage bias**, and this was pinned precisely:
around a bright source, recon/truth flux is 0.43× at 3–6 px, 0.69× at 6–9 px, 1.14×
beyond 15 px. The cause is *not* PSF error — `|y − Ax_true|` near bright sources is
0.46–0.90× the far-field noise, i.e. **below** noise. Soft-thresholding subtracts the
threshold from every amplitude, and neighbouring PSF columns are highly coherent, so L1
assigns shared flux to the bright source and shrinks its neighbours below detection.
Best classical fix found: **reweighted L1 with a LATE start** (`w_i = ε/(|x_i|+ε)` as a
per-pixel threshold multiplier, started at iteration 6500 of 8000) → 80.2% completeness.
Early reweighting converges faster but **plateaus** at 63.6% — it locks in the support
greedily and zeroed pixels cannot revive.

---

## 6. Methodology: datasets, training, evaluation

### 6.1 Data

| dataset | observed | ideal / truth | note |
|---|---|---|---|
| **m31bK100** | `m31bK100_trim` | `m31bK100` | first dataset; min-max normalised per image |
| **m31bK50** | `m31bK50_trim` | `m31bK50` | main benchmark; a milder blur, a different scene |
| **m32 / Klong** | `Klong.fits` | `m3201newK.fits` | real pair; Klong **hard-saturated at 2¹⁶−1** |
| **m32 ef / l160** | `m32b_phase_v2ef` | `l160` is *another deconvolution output*, **not a truth** | score with `--compare-file`, never `--truth-file` |
| **m32 sim f435w/f555w** | simulated | catalogue rendering | current work; generator is `dataset/image_sim.py` on ml-decon `main` (PR #6) |
| ~~**M31f11 F475W/F814W**~~ | ~~`M31f11sim*`~~ | ~~`M31f11truth*`~~ | **RETIRED 2026-12-15 — see §2.2.1.** Undersampled and the truth is lanczos3-drizzled; not comparable to m32 |

**The m32 simulator, recovered and then confirmed against its own source (§2.2.1).**
`config/m32_sim.yaml` + `m32_sim.par`, rendered by `dataset/image_sim.py`:
magnitudes → electrons at `zeropoint` 25.187 (F435W) / 25.255 (F555W) VEGAMAG and
**effective** exposures **45000 / 80000 s** — *not* the frames' header `EXPTIME` of 1279,
which is one exposure of a mosaic. Sky **161.0 / 230.0** e-/pix (measured independently
from the forward residual as 163.60 ± 2.39, the 2.6 excess being the unresolved-light
mean). Noise is `Poisson + N(0, 4.7·√num_reads)` with `num_reads = exptime/1279`, so
27.9 e- (F435W) and 37.2 e- (F555W) of read noise — which fully explains the
"2.3× super-Poisson" background and means it is **not** a miscalibration.

Two properties of that generator bear directly on results, both load-bearing:

- **The pair is self-inconsistent to 0.41 px.** `simulate()` integer-bins the ideal
  (`bin_flux(floor(x), floor(y))`) but places the observed with a sub-pixel Fourier
  phase ramp (`sub_pixel_bins=8`). Measured from `stars.dat`: dx RMS 0.2889, dy RMS
  0.2888, **radial RMS 0.4085 px**. So there is no `x` with `observed = PSF ∗ ideal`;
  the pair carries an irreducible positional model error that floors position accuracy
  and feeds the truth's own 0.78 data residual (§6.2 trap 1). This is a **trade-off, not
  a bug** — a delta truth cannot encode sub-pixel position, and Fourier-shifting a delta
  gives a ringing sinc, i.e. exactly the M31f11 pathology.
- **Cross-band positions are identical and noise-free.** `stars.dat` holds **one** `(X,Y)`
  and two magnitudes, and both bands get the same `floor()` and the same sub-pixel
  offsets. A joint two-band prior therefore learns "a source in one band sits at the
  *identical* pixel in the other" as a hard constraint — which real F435W/F555W frames,
  with independent registration, do not satisfy. Consequence: the sim **understates
  colour error**, because the 0.41 px jitter is common-mode and cancels in colour. Never
  tune colour on this sim.

Patch generation (`gen_data.py`) fits `observed ≈ gain·ideal + sky` on block means,
stores `(observed − sky)/gain`, then fits the asinh from sigma-clipped background stats.
Train/val split is a **spatial block split**, so val patches are genuinely held out.
Augmentation is on-the-fly D4 (rot90 + flip) applied *jointly* to the pair.

### 6.2 Metrics, and the traps

The scorer is deliberately **model-agnostic**: it takes `(observed, predicted, ideal)`
and knows nothing about what produced `predicted`. Classical baselines and every
network go through the identical path.

Detection pipeline (steps applied identically to truth and reconstruction):
threshold at N·σ above sky → local maxima of a 3×3 neighbourhood → flux = 3×3 box sum →
match within 1 px → completeness, spurious rate, photometric scatter.

**Four metric traps, each of which produced at least one wrong conclusion:**

1. **`floor_frac` and `‖Az − b‖` must be MATCHED, not minimised.** The truth's own data
   residual on m32 is **0.78** — the operator explains only ~60% of the measurement. A
   solver whose residual sits far *below* the truth's row is fitting **model error**;
   the no-prior Wiener solve reaches 0.12 and is visibly ringing. Likewise the truth
   itself has 7.28% of pixels on the zero floor; a reconstruction at 0.06% deviates in
   the same magnitude as one at 12.85%, just in the opposite direction.
2. **Detect every method at the TRUTH's threshold.** The default threshold is
   `median + N·σ` of each image's *own* background — so a solver emitting mostly exact
   zeros collapses its own σ and awards itself a deeper cut. Measured: L1 was detecting
   **1.57 magnitudes deeper than everyone else for free**, inflating completeness and
   spurious simultaneously. (But the threshold sets *depth only* — each image must still
   background-subtract with its **own** sky, or L1's zero sky over-subtracts 0.058 from
   every 3×3 box, which is the entire flux of a faint source.)
3. **Never quote completeness without real/false counts.** FISTA-L1 on m32 buys 67 more
   real sources with **487 more false ones** (49.2% purity vs the ADMM's 57.8%). A
   GroupNorm checkpoint's "+5.4 pp completeness" was 45 more real sources bought with
   **389 more false**.
4. **Photometric scatter is measured over matched detections only**, so it is
   selection-coupled to completeness — always compare **at matched completeness**.
   Similarly, artificial-star injection carries a **~22% chance-match floor** (with
   95–100 detections per 64×64 patch, a star that was never injected still lands within
   2.5 px of *some* detection 21–23% of the time); the correction `(c − floor)/(1 −
   floor)` moves 50% limits 0.27–0.33 mag brighter.
5. **A significance cut is a MAGNITUDE cut in disguise, so it must be applied at a shared
   magnitude, never a shared threshold.** `dchi2 = flux²·Σpsf²/σ_obs²` is *quadratic* in
   flux, hence `m = const − 1.25·log10(dchi2)` identically — measured slope **−1.2494**
   against theory −1.25, with only 0.08–0.17 mag of per-patch fuzz. So one numerical
   `--min-dchi2` truncates two catalogues at magnitudes differing by *exactly* their
   zero-point offset. That single artifact produced the project's "over-fragmentation"
   open problem (§8): faint-bin LF ratios of 2.19 and 2.68 collapse to 1.19 and 0.96 at a
   shared registered limit. **Register the zero points first, then truncate both
   catalogues at a shared magnitude, then compare.** Two corollaries: raising the cut
   *worsens* LF agreement monotonically (ratios ~1.05 at cut 100, ~3.1 at 5000) while
   manufacturing a blue faint-end colour gradient (median-colour span −0.322 → −0.721
   over cuts 100 → 1000), because a per-band cut admits faint stars only if they are
   bright in the other band; and a reference catalogue that looks *detection*-limited may
   only be *cut*-limited — ours reached 1.1 mag deeper once the cut was loosened.

Two estimator traps that rode along with it: **nMAD is translation-invariant**, so no
zero-point correction can ever change a colour scatter (measured Δ exactly 0.0000) —
but it is *not* invariant under a cut change, which alters the sample (colour nMAD is
U-shaped, 0.438 → 0.239 → 0.427 over cuts 100 → 1000 → 3300). And **regressing
`d = m_ours − m_ref` on `m_ref` is Berkson-biased**: the reference's noise enters the
response with a minus sign, `cov = −var(noise)`, giving a spurious negative slope (it
inflated one measured tilt from −0.0351 to −0.0569 per mag). Use the *other band's*
magnitude as the predictor.

Plus one figure-reading trap: **never read completeness-vs-σ_mag diagonally.** σ_mag is
a parametric variable, not a quality axis; two methods at the same σ_mag are being
compared at *different magnitudes*. Only the vertical comparison is valid.

### 6.3 The most informative comparison in the suite

The **luminosity function**. On the m32 `ef` field:

| | sources | LF peak | faintest bin |
|---|---|---|---|
| ef input | 781 | ~2.2 | 3.5 |
| l160 reference | 5909 | ~2.4 | 3.6 |
| **ADMM + conditional** | **12616** | ~3.4 | **8.05** |

Our LF sits **+1.25 mag fainter**, and even after removing that shift holds **2.09×**
the reference counts in every populated bin, plus 3513 sources fainter than the
reference's faintest bin. Combined with a per-source flux deficit and a high spurious
rate, the coherent reading is that the solver **splits flux into more, fainter sources**
rather than missing them — one mechanism explaining the sparse-spike background, the
excess counts, and the 63% total flux at once. A nice self-consistency check: the
crowding predictor run *on our own catalogue* penalises us with its own numbers — our
output describes a more crowded field (σ 0.402 at mag 3) than the reference does (0.102).

> ⚠ **This table is under suspicion as of 2026-12-15 and must not be quoted until
> re-measured.** The same comparison on the two-band m32 field, done with a shared
> significance threshold, produced faint-bin LF ratios of 2.19 and 2.68 — and *all* of it
> turned out to be the §6.2 trap-5 artifact: `--min-dchi2` is a magnitude cut, so the two
> catalogues were truncated at magnitudes differing by their zero-point offset. At a
> shared registered limit the ratios became 1.19 and 0.96, and the integrated agreement
> 1.0102. Note the tell is already visible above: **"+1.25 mag fainter"** is exactly the
> kind of zero-point offset that converts into a spurious count excess. Re-do this with
> the zero points registered and both catalogues truncated at a shared magnitude before
> drawing any conclusion about fragmentation.

---

## 7. History — the arc

Roughly chronological. Each entry is a slide's worth.

**Phase 0 — plumbing (early July).** MNIST DDPM, basic PnP pseudocode, first patches.

**Phase 1 — "it produces noise mush."** Two fixes turned PnP-PGD from noise into
localised point sources at the true star positions:
1. **The PSF was wrong.** The patches are cut from min-max-normalised global images, so
   the sharp→blurry map is `y = α(k∗x) + β`, not a bare convolution, and the "21× flux
   difference" is a *normalisation artifact*, not an exposure ratio. An ePSF measured
   from stars gave a **72% forward residual**; recovering `k` by Fourier division of the
   global pair gave **1.7%**. Dropped the data-fidelity objective ~20×.
2. **The sigma schedule was inverted.** `--sigma-end 3e-6` mapped to t ≥ 125 of 300,
   where the one-step Tweedie prox is *mean-reverting and destroys flux* — the
   reconstruction came out at 0.33× the true total flux.

**Phase 2 — "why are the sources blobs?"** Measured concentration (centre px / 7×7 sum):
truth 0.167, **prior samples 0.160**, reconstruction 0.092. So the prior generates
truth-compact sources; **blobbing is introduced by the optimisation, not the prior.**
Root-caused by feeding the *true sharp image* straight into the prox with no
deconvolution at all: the one-step Tweedie prox at high timestep is the culprit
(concentration 0.203 at t=50, 0.063 at t=200, 0.040 at t=299), because dividing by
`√ᾱ = 0.219` amplifies ε error ~4.6×, and the posterior mean at high noise is an
average over many plausible images. **Fix:** multi-step DDIM (at t=200, 4-step
concentration 0.194 vs 1-step 0.063).

**Phase 3 — the classical baseline wins, then doesn't.** On one image with prox-blending
schemes, pure L1 beat every diffusion hybrid, and the hybrids' apparent advantage at 300
iterations turned out to be *compensating for under-convergence*. This was recorded as a
headline result — and later, on the mature 2000-star comparison, **reversed**: L1 leads
completeness by 0.5 pp (a wash) and loses spurious 2×, position error 2×, and
photometric accuracy by 13 pp. **Scope discipline matters:** the original finding is
still true in its narrow context, and generalising it cost weeks.

**Phase 4 — the ill-posedness is quantified.** The known-Gaussian control experiment
(§2.2) proves the ceiling is the operator. Separately, the residual ~5% per-star flux
scatter **survives removing the noise entirely** (0.048 → 0.060 on noiseless data), so
it is prior/solver bias, not photon noise. Crowding is only a 1.5× effect. Budget:
~3% irreducible bias on isolated stars, ×1.5 for confusion. **Sharpness is already
solved** — RED-sharp's concentration (0.770) *exceeds* the truth's (0.749).

**Phase 5 — the sample-size lesson.** Ranked on **75 bright stars**: sampler 77%, ADMM
85%, RED-phot 92% within 10%. Ranked on the **full 2000-source catalogue**: sampler
60.7%, ADMM 39.5%, **RED-phot last at 36.7%** — the exact opposite order. At 75 stars
the binomial error is ±3.5% and every method is near its ceiling; at 2000 it is ±1.1%
and the methods differ on the *faint* sources, which the bright cut excluded by
construction. **Rank solvers on the full pooled catalogue, never on the bright subset.**

**Phase 6 — tuning ADMM, and what tuning is worth.** ADMM at the old default (30
iterations, ρ continuation) was **never converged**. Iterations dominate every other
knob and saturate at ~200 (+7.3 pp completeness); the ρ continuation *hurts* and was a
crutch for running too few iterations. Then a 19-config sweep at **matched completeness**
found the real frontier: **η is the scatter culprit** (η 0 → 1 costs +34% scatter and
buys a genuine +5 pp completeness ceiling), **t_max is the depth dial** (pick the lowest
that reaches your target), and the chain saturates at 8 steps. Best config found:
44% less photometric scatter at equal completeness than the previous best.
Also free: `--avg-last 10` (+2.5 pp; the residuals never converge by construction).

**Phase 7 — the held-out transfer test.** Applied to a completely different scene
(correlation −0.00006 with training data) and a *milder* blur, the **conditional
sampler's photometry does not transfer**: in-distribution peak 1.06× / flux 1.05×,
held-out peak **3.07×** / flux 1.88×. It still finds sources; every flux is wrong. The
control proves it is a memorised forward model rather than problem difficulty — L1,
which has no learned component, *improved* on the same data. **And the data term fixes
it**: the same mismatched prior with a correct `‖y − Ax‖²` gives flux 0.990, peak 1.031,
the lowest spurious rate. **This is the argument for the optimisation over pure
conditional sampling.** In-distribution the optimisation looks redundant; out of
distribution it is what makes the output *measurable* rather than merely *plausible*.

**Phase 8 — port to m32, where the assumptions break.** A new field exposed everything
the m31 setup was quietly relying on:
- **m31's "ideal" is not a clean point-source model.** Its sources sit on a floor that
  is 92.8% non-zero — and that floor is *real unresolved flux* (push it alone through
  the PSF and regress: slope 911 vs the sources' own gain of 990, 8% agreement). m32's
  truth is a **catalogue rendering** (91% exact zeros). Different *kinds of object*. On
  a genuinely sparse target the m31 prior **invents a background**: flux/truth 9–15.
  Giving the sparse ideal a matched floor took flux/truth **9.04 → 1.39**.
- **The forward model is wrong in three separable ways**, all larger than any prior
  effect: gain 0.822, an unmodelled sky pedestal varying 250× across the field, and a
  truth-vs-data residual of 0.78. And yet — **putting gain and sky in the operator
  changes nothing** (identical to 4 significant figures across four runs). A clean null
  result, and it has a mechanism: the **sky leak is in the network**, not the data term.
  The model removes 87% of each patch's sky and the 13% left over tracks the true sky at
  **r = +0.93**. The fix is training-time sky **augmentation**, not an operator term.
- **The tempting conclusion "so the data term is inert" is also wrong.** Drop it and the
  conditional sampler alone inflates flux 49%, scatters photometry 4× worse, and lands
  at a data residual of 4.38 against the truth's 0.78. Both facts hold at once.

**Phase 9 — architecture forensics.** `nn.GroupNorm` in the FiLM blocks **annihilates
absolute scale at the first block**: std_in 3.74 → std_out 1.00, gone immediately; the
only surviving residue arrives via the residual skip that bypasses the norm. It also
makes behaviour **input-size dependent** (3.7% median difference between a patch alone
and the same patch as a quadrant of a mosaic), which blocks full-frame inference
outright. Retrained with `--norm none`: the zero-pixel floor moves **+49.5 pp**
(22.8% → 72.3%), ~11× the measured checkpoint-noise scale, and it **stacks** with sky
augmentation (→ 78.7%). End-to-end scale slope at t=800: GroupNorm **−5.06** (a 4×
brighter field reconstructs *darker*), normless 0.964. Caveat kept: normless *overshoots*
narrow scale perturbations, which plausibly explains its slightly worse photometric
scatter. The win is on absolute calibration and transfer, not everywhere.

**Phase 10 — the cost result.** A grid-construction bug (`np.linspace(0, t0, 1)` returns
`[0]`, the *start* point) had been making every 1-step denoiser a near-identity, which
had silently justified long chains for months. Fixed, and re-measured with every arm
pinned to the same σ range so cost is the only variable: **chain length beyond 4 does
nothing** (4-step and 20-step agree to 0.05 pp completeness and 1e-7 concentration —
genuine convergence, not a bug; 3200 extra model calls buy nothing), and the best
configuration measured runs **one Tweedie step per outer iteration at 1/10 the cost**,
with the *lowest* spurious rate and half the interior RMSE. Noise injection is
load-bearing; *matching* the injection level is not — which is close to the opposite of
the source paper's prescription for its own (MRI) setting.

---

## 8. Where it stands

*Written before the two-filter network (`cross`) and the planted-star tests of late December. The present state is in `docs/FINDINGS_2026-12-27.md`.*

**What is established.**
- Conditioning is what makes a learned prior work here; unconditional priors are worse
  than none. (Three independent confirmations: ADMM arms, the null-token control, DPS
  `--guidance 0`.)
- The data term is what makes the output measurable, especially out of distribution.
- Sharpness is solved; the reconstruction delivers ~1.5 px-beam completeness on a 3.4 px
  beam and is confusion-limited over the useful range.
- The ceiling is the PSF's bandwidth and the field's crowding, not the algorithm.
- **The m32 ceiling is quantified and M31f11 is retired (§2.2.1).** m32's operator passes
  0.024–0.070 of mid-frequency power at Nyquist/2 against M31f11's ~0.45 — a 6–19× gap,
  and M31f11 is easier than this project's own σ=1.0 control (0.291). m32 *cannot* be
  recovered as well as M31f11, and M31f11's advantage is an artifact of undersampling
  plus an already-deconvolved target. The gap is not a deficit to close.
- Cheap beats expensive: one Tweedie step per iteration, ~200–400 iterations.

**What is open.**
- **The bright-end halo** — it lives in the top ~5% of the asinh range and is a
  normalisation problem. Iterations trade the peak deficit against the halo and there is
  no setting of the current knobs that fixes both.
- ~~**Over-fragmentation**~~ — **RETIRED 2026-12-15 on the two-band m32 field (§6.2 trap 5).**
  The "+1275 fainter sources" was ~100% an unequal-truncation artifact: `--min-dchi2` is a
  *magnitude* cut, so a single numerical value truncated our catalogue and the reference at
  magnitudes differing by exactly the zero-point offset. At a shared registered limit the
  two luminosity functions agree to **1.0102 integrated and ≤7% in every bin**, and the
  unmatched fraction falls 0.187 → 0.061. Nor are the extra sources low-significance:
  controlling for magnitude, their significance residual against matched sources is
  +0.0001 to −0.0145 mag (p = 0.18–0.86, all null). **The fabrication framing does not
  apply to this field.** *Still to re-check: the m32 `ef` 2.09× excess in §6.3 was measured
  the same way and is likely the same artifact.*
- **NEW, and the live LF disagreement: a 5–7% BRIGHT-end deficit.** The m555 20.0–20.5 bin
  sits at 0.946 (joint) / 0.925 (matched) against the reference and is unmoved by any cut
  or fairness correction. Together with the flux-sum violation below, the real problem is
  at the bright end, not the faint end.
- **A flux-sum violation in F435W.** In the dataset's flux domain `obs = psf∗x + sky` with
  unit-sum PSF and gain 1, so `sum(x) = sum(obs) − N·sky` **with no free parameters**.
  Measured sum/demand: joint F435W **1.1591**, matched 1.1246, against F555W's 1.0098.
  The excess is in the *sources* (floor 0.057/px against an excess of 19.57/px). It is
  two-thirds of the −0.2422 mag F435W zero-point offset against the reference, the other
  third being the reference's own block-mean gain fit. Note the naive fix is known-bad:
  explicit flux-conservation guidance is rank-1 and the solver satisfies it by spilling
  36% of its flux onto empty sky.
- **The background floor** — reconstructions hold the sky off zero where the truth sits
  on it. `--sparse-tau` and `--norm none` both help substantially; both are trades.
- **Purity** — 50–70% on m32. Detection and photometry rank the three solvers
  *differently*; name which one before declaring a winner.
- **Transfer to real telescope data** with an unknown PSF — the whole point, and the
  place where the "use the optimisation, not the sampler" result becomes operational.

---

## 9. A suggested talk

Twelve slides, in the order that makes the argument land.

1. **The measurement, not the picture.** A crowded-field cutout + the catalogue we
   actually want. Deconvolution as an instrument.
2. **The forward model** — one equation, the FFT diagonalisation, the three unknowns.
3. **Two hard bounds.** MTF at Nyquist/2 = 2%; ~119 sources per 64×64 patch; the truth
   itself only scores 88.3%.
4. **The controlled experiment.** Known Gaussian → 92–94% for all three solvers. *The
   ceiling is the operator.* (Best single slide in the deck.)
5. **Representation.** The asinh stretch, and the sensitivity table showing why the top
   of the range is where the artifacts live.
6. **The prior.** DDPM in one slide; Tweedie = mean, DDIM = sample, mean-shift = mode;
   the two-point model showing why samples-are-modes for point sources.
7. **Conditioning is the whole story.** The five-row ablation table with the null-token
   row highlighted. Concentration 0.824 → 0.019 with identical weights.
8. **The solvers side by side.** ADMM / RED / DPS / SGPnP / FISTA-L1 — one box each,
   what each does with the prior.
9. **The held-out test.** Peak 1.06× in-distribution, 3.07× held out; the data term
   restores it to 1.03×. *Plausible vs measurable.*
10. **How to score this honestly.** The five traps: match-don't-minimise, the truth's
    threshold, real/false counts, matched completeness, and a significance cut is a
    magnitude cut. Each with its cautionary number.
11. **How a headline result died.** (Replaces the old over-fragmentation slide — see §6.3's
    warning and §6.2 trap 5.) `dchi2 ∝ flux²` makes a significance cut a magnitude cut, so
    one threshold truncated two catalogues 0.24 mag apart. Faint-bin LF ratios 2.19/2.68 →
    1.19/0.96. The "biggest single discrepancy with the reference" was an artifact, and
    what replaced it is a 5–7% *bright*-end deficit. Best closing example of the suite
    working — and of why §6.2 keeps growing.
12. **What changed my mind.** The 75→2000 star reversal, the 1-step/1-linspace bug, and
    the gain/sky null result — three cases where the measurement contradicted a
    confident prediction. Close on the methodology, not the metrics.

---

## 10. Provenance

Every number in this document is measured, not estimated, and traceable to a script in
this directory: `admm_diffusion_deconvolve.py`, `dps_cond_m32.py`, `sgpnp_deconvolve.py`,
`red_pnp_deconvolve.py`, `l1_deconvolve.py` (solvers); `train_conditional_diffusion.py`
(prior); `benchmark_eval.py`, `solver_metrics.py`, `score_recon.py`,
`photometry_benchmark.py`, `compare_cond_uncond_m32.py`, `ef_lumfunc_compare.py`,
`injection_completeness.py` (evaluation); `denoise_probe.py`,
`diag_scale_invariance.py`, `analyze_halo.py`, `estimate_true_psf.py` (diagnostics).

Several claims in this document are **corrections of earlier claims** made in the same
project — the cross-shaped PSF, "L1 beats the prior", the 75-star ranking, "one Tweedie
step sharpens nothing", "the data term is inert on m32". Those reversals are not
embarrassments to hide in a talk; they are the strongest evidence that the evaluation
suite works.
