# Methods

Notation. Lengths are in units of the cylinder diameter D, velocities in units
of the free-stream speed U, times in units of D/U. Ur = U / (f_n D) is the
reduced velocity (f_n: natural frequency of the spring-mounted cylinder in
vacuum), Re = U D / nu = 100 the Reynolds number, m* = 10 the mass ratio. y is
the transverse displacement of the cylinder, omega the vorticity in the frame
attached to the cylinder, sampled every dt = 0.3 on a 161 x 81 grid over
[-2, 14] x [-4, 4] with the points within 0.6 of the centre masked.

## 1. Data and the v2 baseline

All data come from the recorded OpenFOAM runs of viv-digital-twin (no new
CFD): 12 training runs (Ur = 3.0, 4.2, 4.4, 4.8, 5.1, 5.4, 5.7, 6.0, 6.65,
7.3, 8.65, 10.0), the interpolation runs (4.6, 5.55, 6.25, 7.8), the
extrapolation runs (2.6, 11.0) and the twin scenarios T1 (Ur = 5.55 constant),
T2 (step 4.0 to 5.85) and T3 (ramp 4.0 to 7.0). T1 to T3 and the
interpolation runs are synthetic truth: CFD runs that no model saw in training
or tuning. Training runs are split by time: the first 80 % trains, the last
20 % validates. Sensors and noise are those of v2: y with noise std 0.01,
wake pressure probes with noise std 5 % of each probe's fluctuation RMS, the
v2 noise seeds.

The v2 code is imported unchanged (`src/vdt`). E0 refits the v2
phase-amplitude ROM, reruns its filter tuning and its twin on T1 to T3 with
the v2 functions, and checks the result against the numbers stored by v2.
All v2 numbers in this repository are these recomputed values.

## 2. PBDW (E1)

**Space and inner product.** A field u is the vector of its values at the N
fluid grid points. X is L2 with the rectangle rule, (u, v) = sum_i w_i u_i v_i,
w_i = dx dy. Relative errors in this norm equal the plain Euclidean relative
errors used by v2. An H1 product (u, v) + l^2 (grad u, grad v) is implemented
and tested but not used for results.

**Sensors and Riesz representers.** Sensor k measures a Gaussian-weighted
local average of the vorticity,

    l_k(u) = sum_i w_i g_k(x_i) u_i,   g_k(x) = c_k exp(-|x - x_k|^2 / (2 s^2)),

with s = 0.1 (one grid spacing), truncation at 4 s, restriction to fluid
points and c_k such that l_k(1) = 1. Its Riesz representer q_k solves
(q_k, v) = l_k(v) for all v; in L2 it is g_k itself. The update space is
W_m = span{q_1, ..., q_m}.

**Background.** Affine: the training mean ubar plus V_n, the span of the
leading n POD modes of the centred training snapshots, orthonormal in X
(SVD of W^(1/2) times the snapshot matrix). A parametric variant uses local
POD bases built from the two training runs that bracket an Ur interval, and
picks per snapshot the basis with the smallest data misfit ||eta*||.

**Estimate.** PBDW (Maday, Patera, Penn and Yano 2015) finds z* in V_n and
eta* in W_m minimizing ||eta|| subject to l_k(ubar + z + eta) = y_k. With
z = Z c and eta = Q a the optimality system is

    [A  B] [a]   [y - L ubar]
    [B' 0] [c] = [    0     ],   A_kl = (q_k, q_l),  B_kj = l_k(zeta_j).

It is well posed if and only if beta(V_n, W_m) > 0, which needs m >= n. The
map y -> u* = ubar + Z c + Q a is linear and assembled once, so a
reconstruction is one matrix-vector product.

**Stability constant.** beta = inf_{v in V_n} sup_{w in W_m} (v, w) / (||v|| ||w||)
= inf_v ||P_W v|| / ||v||, computed as the smallest singular value of
A^(-1/2) B. The test suite and the toy compare it with a brute-force inf-sup
(explicit projections in the full discrete space, minimized over the unit
sphere of V_n from many starts).

**Error estimates (noise-free).** Let e = u - u* and mu = 1 / beta. Because
the data fix P_W u, e lies in the orthogonal complement of W_m. The optimality
condition B' a = 0 says eta* is orthogonal to V_n. Then

- a priori: ||e|| <= mu dist(u - ubar, V_n) (Binev et al. 2017);
- a posteriori: if dist(u - ubar, V_n) <= eps,
  ||e|| <= Delta = mu (eps^2 - ||eta*||^2)^(1/2).

Derivation of the second bound: P_{V perp}(u - ubar - z*) = eta* + P_{V perp} e,
and the two terms are orthogonal (eta* is in W, e is orthogonal to W, and eta*
is orthogonal to V, so (eta*, P_{V perp} e) = (eta*, e) = 0). Hence
dist(u - ubar, V)^2 = ||eta*||^2 + ||P_{V perp} e||^2 <= eps^2. For e orthogonal
to W, ||P_V e|| <= (1 - beta^2)^(1/2) ||e|| (the cosine of the angle between V
and the complement of W is (1 - beta^2)^(1/2)), so ||P_{V perp} e|| >= beta ||e||.
This is the radius of the set of states consistent with the data and with the
background accuracy eps in Binev et al. (2017, Theorem 2.8 of the arXiv
version). Delta is computable online: it uses the data through ||eta*||.
eps is estimated as the largest background error over the validation
snapshots of the training runs. The bound is rigorous when that estimate
holds; at unseen Ur it may not, which the effectivity Delta / ||e|| < 1 shows.

**Noisy data.** The Tikhonov-regularized PBDW of Taddei (2017) minimizes
xi ||eta||^2 + (1/m) sum_k (l_k(ubar + z + eta) - y_k)^2, the same saddle
point with A replaced by A + xi m I. xi and n are chosen per placement and m
on the validation split of the training runs with noisy readings (training
noise seeds), never on test runs.

**Greedy sensor placement.** Worst-case orthogonal matching pursuit (Binev,
Cohen, Mula and Nichols 2018, Section 4.1; the stability-maximizing idea of
SGreedy, Maday et al. 2015, Algorithm 2). At step k: v_k is the unit vector of
V_n least captured by the current W (the minimizer of ||P_W v||), r_k =
v_k - P_W v_k, and the new sensor is the candidate grid point maximizing
|l_x(r_k)| / ||q_x||. Candidates: every fluid grid point at least 2 s inside
the window. The rule is deterministic and never re-picks a point (r_k is
orthogonal to the chosen representers, and chosen points are excluded).

## 3. Latent SDE and amortized variational inference (E2)

**Generative model.** dz = f(z, Ur) dt + diag(sigma) dW for a latent state
z(t) in R^d, observed through y_i = h(z(t_i), Ur) + noise.

**Variational posterior.** On a window of n_t = 40 snapshots (12 time units,
about two cycles), q is a Gaussian Markov process with marginals
N(m(t), diag(s(t)^2)), where m and rho = log s are cubic B-splines (knots
every two snapshots). The linear SDE with these marginals and the same
diffusion has drift f_q(z, t) = m' + (rho' - sigma^2 / (2 s^2)) (z - m). An
encoder (bidirectional GRU over the window, read out at the knots) outputs
the spline coefficients of every window: this is the amortization. Inference
cost per window is one encoder pass instead of an optimization.

**ELBO.** For one window,

    L = sum_i E_q log p(y_i | z(t_i)) - KL(q(z(0)) || N(0, 3^2 I))
        - T E_{t ~ U(0, T)} E_{q(z(t))} [ 1/2 || (f(z, Ur) - f_q(z, t)) / sigma ||^2 ],

the last term being the KL divergence between the two path measures
(Girsanov). Every expectation is estimated with reparametrized samples
z = m(t) + s(t) eps at random times t, so no SDE is solved during training
(Course and Nair 2023, NeurIPS). The estimator and its gradient are unbiased;
the test suite checks the gradient against finite differences in double
precision with the random draws fixed. Windows are independent (each with its
own initial prior). The KL weight rises from 0 to 1 over the first iterations
(the final objective is the ELBO).

**Latent coordinates for VIV.** z = (w, v, r) in R^6: w = alpha_w (cos phi_w,
sin phi_w) is the wake oscillator (phase of the shedding, amplitude factor),
v = alpha_y (cos phi_y, sin phi_y) the structure oscillator, r two residual
coordinates. The decoder is the v2 model: y is the v2 Fourier series of y at
(phi_y, Ur), scaled by alpha_y; each probe and each of the leading 10 v2 POD
coefficients is its v2 Fourier series at (phi_w, Ur), scaled by alpha_w; the
POD coefficients also receive a learned linear map of r. When phi_y = phi_w
and alpha_y = alpha_w, the decoder equals the v2 model (tested).

**Known drift (v2 dynamics).** Both oscillators turn at omega(Ur) = 2 pi f(Ur)
(the v2 GP frequency), their amplitude factors relax to 1 at the v2 rate
kappa = -ln(0.99) / 0.3, and r relaxes to 0. What v2 hard-wires, phi_y = phi_w,
is absent: the relative phase is neutral, so locking, phase slip (beating) and
amplitude growth must come from the data.

**Models.** (a) fully learned: the drift is a network; (b) hybrid: known drift
plus a network correction g, zero at initialization and penalized by
lambda E_q ||g||^2 inside the path-KL expectation, lambda chosen by the
validation ELBO. Both networks act in the co-rotating frame: inputs
(alpha_w, alpha_y, cos dphi, sin dphi, r, Ur) with dphi = phi_y - phi_w,
outputs radial and tangential rates of each oscillator and rates of r, mapped
back to Cartesian coordinates. This makes the drift equivariant to a shift of
the absolute phase (tested). The diffusion is diagonal, constant and learned;
the observation noise of each training channel is learned (it absorbs the
representation error of the decoder).

**Training data.** Training runs only. For each run: the training split of
the recording, observed through y, the 8 probes and 10 POD coefficients; and,
before it, the settle phase of the same run (the cylinder released from rest
into the developed wake), observed through y only (solver output resampled
every 0.3). The settle phase is part of the v2 data that v2 did not use; it
is the only source of transient growth in the training data.

**State estimation.** Smoothing: a second encoder, trained with the model
frozen on noisy sensor windows of the training runs (y plus probes 2 and 3,
v2 noise model, training noise seeds), outputs q(z(t)) and a static Gaussian
q(Ur) per window (prior N(6.5, 1.5^2), the v2 prior); the record is cut into
overlapping windows and each time takes the window in which it is most
central. Filtering: the v2 stochastic EnKF (v2 analysis and RTPS functions)
with the latent SDE as forecast model (Euler-Maruyama, 3 sub-steps per
snapshot, the learned diffusion as process noise), Ur an augmented random
walk Ur <- Ur (1 + q eps) clipped to the training range, observation error
variance = sensor noise^2 + learned representation variance. q and the RTPS
factor are tuned exactly as in v2: on the stitched training step (Ur = 3.0
then 5.4), lowest Ur error after the step among settings whose 90 % y
coverage lies in [75 %, 97 %].

**Forecasts.** From the smoothed state at the end of the first window of a
run (sensors only), the SDE is integrated with the true Ur (as in the v2 E1
protocol) with 50 samples. v2 is run on the same protocol (warm-up of the same
length, from the noise-free field and y, as in v2). Amplitude-envelope error:
mean over the first 10 cycles of |A_pred(c) - A_true(c)| divided by the mean
true amplitude, with A(c) the per-cycle amplitude of y (v2 cycle detection);
for the SDE, the median over samples.

## 4. Combined twin (E3)

At each snapshot the filter gives a background field (the field of the
analysis ensemble: the mean of the decoded POD coefficients, mapped to the
physical coordinate at the mean Ur). PBDW with the E1 background space V_n,
m = 8 greedy vorticity sensors and the E1 xi corrects it:
u* = ubar_k + Z c + Q a, with ubar_k the background instead of the training
mean. The correction does not feed back into the filter. Applying the same
affine map to the fields of 20 ensemble members gives error bands. The field
sensors are additional sensors that v2 did not have; the comparison is
therefore reported in four cells (v2 or hybrid filter, with or without the
PBDW update), so that the filters are also compared on identical sensors.

## 5. Identifiability of Ur (E4)

For the v2 model at constant Ur over a window of 5 cycles, with the initial
phase and the amplitude factor as nuisance parameters, the Fisher information
F = sum_t J_t' Sigma^(-1) J_t (central differences, Sigma = sensor noise plus
representation error) gives the Cramer-Rao bound sd(Ur) >= ((F^-1)_{Ur,Ur})^(1/2)
for several sensor sets. The posterior width of Ur from the hybrid smoother is
reported alongside.

## 6. Toy validations (E0)

**PBDW toy** (`toys/pbdw_toy.py`). Steady advection-diffusion with a hole
in the unit square, parameters (diffusivity, advection speed); snapshots by
finite differences. Checks: beta by SVD against a brute-force maximization of
the inf-sup quotient; exactness for a truth in ubar + V_n; effectivity of the
a posteriori bound at least 1 with noise-free data and eps from training
snapshots; greedy beta above the median of random placements.

**Latent-SDE toy** (`toys/vdp_sde_toy.py`). Stochastic Van der Pol
oscillator, dx = y dt + s dW_1, dy = (mu (1 - x^2) y - x) dt + s dW_2, with
only x observed (Gaussian noise) every dt_obs. Two models: fully learned,
and partially known with the term -x removed and learned. The correction
acts on the dy equation only: the kinematic equation dx = y dt is known. A
correction allowed in both equations can absorb a change of latent
coordinate y' = y + h(x) (with a compensating -h(x) in the dx equation), so
the missing term is not identifiable. Reference: bootstrap particle filter
with the true model and a fixed-lag smoother by ancestral tracing. Gates:
smoothed-state RMSE within 1.5 times the reference, missing term within 20 %
relative L2 on the visited states, 90 % coverage of the state in [80 %,
97 %]. For the fully learned model only x is compared (its latent
coordinates are defined up to a smooth change of variables).
