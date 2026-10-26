# API verification notes: pysteps 1.18.0 / torch 2.8.0 (2026-10-26)

Sources read (verbatim source at the exact tags):
- pysteps tag v1.18.0 (commit 8c4e510b): https://github.com/pySTEPS/pysteps/blob/v1.18.0/<path>
- pysteps docs v1.18.0: https://pysteps.readthedocs.io/en/v1.18.0/ (docstrings identical to source)
- torch tag v2.8.0: https://github.com/pytorch/pytorch/blob/v2.8.0/<path>
- torch docs 2.8: https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.grid_sample.html,
  .../torch.nn.functional.max_pool2d.html, .../torch.nn.MaxPool2d.html

Empirical checks: read-only `python -B -` on the GPU host binh1@172.30.41.27,
`~/nowcastnet-rewritten/.venv` = pysteps 1.18.0, torch 2.8.0+cu128, numpy 2.2.6, scipy 1.15.3,
opencv-python 4.12.0.88. Nothing installed and no files written.
Also: verification/*.py and utils/spectral.py are byte-identical in v1.18.0 and master
(diff 2026-10-26), so none of the issues below is fixed upstream.

---------------------------------------------------------------------------------------------
## 1. pysteps.verification.detcatscores  (pysteps/verification/detcatscores.py)

Signatures:
    det_cat_fct(pred, obs, thr, scores="", axis=None)
    det_cat_fct_init(thr, axis=None) -> dict(thr, axis, hits=None, false_alarms=None, misses=None, correct_negatives=None)
    det_cat_fct_accum(contab, pred, obs)          # in place, returns None
    det_cat_fct_merge(contab_1, contab_2) -> dict # checks thr and axis are equal
    det_cat_fct_compute(contab, scores="") -> dict

Score keys: ACC, BIAS, CSI, ETS, F1, FA, FAR, GSS, HK, HSS, MCC, POD, SEDI.
The default `scores=""` returns GSS but **no "ETS" key**. The code does
`if score_ == "ets": result["ETS"] = GSS else: result["GSS"] = GSS`, so you must ask for "ETS" by name.
Checked: keys(scores='') = ['ACC','BIAS','CSI','F1','FA','FAR','GSS','HK','HSS','MCC','POD','SEDI'].

Formulas (verbatim from det_cat_fct_compute, H=hits, M=misses, F=false_alarms, R=correct_negatives):
    POD = H / (H + M)
    FAR = F / (H + F)
    FA = F / (F + R)
    s = (H + M) / (H + M + F + R)
    ACC = (H + R) / (H + M + F + R)
    CSI = H / (H + M + F)
    B = (H + F) / (H + M)                   # result["BIAS"]: frequency bias
    HSS = 2 * (H * R - F * M) / ((H + M) * (M + R) + (H + F) * (F + R))
    HK = POD - FA
    GSS = (POD - FA) / ((1 - s * POD) / (1 - s) + FA * (1 - s) / s)
    SEDI = (log FA - log POD + log(1-POD) - log(1-FA)) / (log FA + log POD + log(1-POD) + log(1-FA))
    MCC = (H * R - F * M) / sqrt((H + F) * (H + M) * (R + F) * (R + M))
    F1 = 2 * H / (2 * H + F + M)
Checked: GSS equals the textbook ETS = (H-Hr)/(H+M+F-Hr) with Hr=(H+M)(H+F)/N
(0.482759 both, for H,M,F,R=30,10,20,940). BIAS = 1.25 = (30+20)/(30+10).

Thresholding (verbatim): `predb = pred > contab["thr"]`, `obsb = obs > contab["thr"]`, so the test is strict `>`.
Checked: pred = obs = thr gives hits = 0.

NaN handling. The docstring says "Array of predictions. NaNs are ignored." **That is false.** The accumulation is:
    H_idx = np.logical_and(predb == 1, obsb == 1)
    F_idx = np.logical_and(predb == 1, obsb == 0)
    M_idx = np.logical_and(predb == 0, obsb == 1)
    R_idx = np.logical_and(predb == 0, obsb == 0)
    contab["hits"] += np.nansum(H_idx.astype(int), axis=axis)    # nansum over ints: no effect
`NaN > thr` is False, so a NaN pixel counts as "no event" on that side:
(NaN,NaN) and (NaN,dry) go to R, (wet,NaN) goes to F, and (NaN,wet) goes to M.
Checked: pred=[nan,nan,5,nan,0,5], obs=[nan,0,nan,5,0,5], thr=0.1 gave H,M,F,R = 1,1,1,3.
If NaNs were really ignored it would be 1,0,0,1.
Consequence: a shared NaN mask inflates R. That leaves CSI, POD, FAR and BIAS unchanged but biases ETS/GSS, HSS,
ACC, FA, HK, SEDI and MCC. A NaN mask that differs between forecast and observation adds false misses or false alarms.
Fix: build a common valid mask and pass only valid pixels as 1-D arrays, or count H/M/F/R yourself.

Merge mutates its first argument (aliasing). Verbatim:
    contab = contab_1.copy()            # shallow dict copy
    contab["hits"] += contab_2["hits"]  # in-place on the SAME ndarray as contab_1["hits"]
Checked: a.hits 1 -> 2 after det_cat_fct_merge(a, b), and merged["hits"] is a["hits"] -> True.
In a bootstrap with replacement this corrupts the per-day accumulators, and merge(c, c) doubles c in place.
`det_cont_fct_merge` has the same problem (checked: e1.n 2 -> 4, e1.mae 1.5 -> 3.25), and so does
`intensity_scale_merge`, because its nested dicts are shared.
Safe pattern: store per-day integer counts and sum them yourself:
    det_cat_fct_compute({"hits": H, "misses": M, "false_alarms": F, "correct_negatives": R}, ["CSI", "ETS", "BIAS", "POD", "FAR"])
(compute reads only those 4 keys; checked.)

Axis: with `det_cat_fct_init(thr, axis=(1, 2))` and pred/obs of shape (20, 512, 512) the counts come out per lead time
(shape (20,)). That cannot drop NaN pixels, though, so count per lead with masks instead.
Side effect: importing pysteps (through utils/transformation.py) runs
`warnings.filterwarnings("ignore", category=RuntimeWarning)` for the whole process, which hides 0/0 warnings in scores.
Checked: the filter is active after `import pysteps`.

---------------------------------------------------------------------------------------------
## 2. pysteps.verification.spatialscores (FSS)

    fss(X_f, X_o, thr, scale)
    fss_init(thr, scale) -> dict(thr, scale, sum_fct_sq=0.0, sum_fct_obs=0.0, sum_obs_sq=0.0)
    fss_accum(fss, X_f, X_o)      # X_f, X_o must be 2-D with the same shape (raises ValueError otherwise)
    fss_merge(fss_1, fss_2)       # checks thr and scale equal; sums the 3 sums
    fss_compute(fss) = 1 - (Σf² - 2Σfo + Σo²) / (Σf² + Σo²)
Verbatim accum:
    X_f[~np.isfinite(X_f)] = fss["thr"] - 1          # NaN/inf -> below threshold (no event)
    X_o[~np.isfinite(X_o)] = fss["thr"] - 1
    I_f = (X_f >= fss["thr"]).astype(float)          # >= (inclusive), unlike det_cat's >
    I_o = (X_o >= fss["thr"]).astype(float)
    if fss["scale"] > 1:
        S_f = uniform_filter(I_f, size=fss["scale"], mode="constant", cval=0.0)
        S_o = uniform_filter(I_o, size=fss["scale"], mode="constant", cval=0.0)
    else:
        S_f = I_f; S_o = I_o
    fss["sum_obs_sq"] += np.nansum(S_o**2); fss["sum_fct_obs"] += np.nansum(S_f * S_o); fss["sum_fct_sq"] += np.nansum(S_f**2)
- scale is the full side length in pixels of a square moving-average window (scipy uniform_filter `size`), with
  zero padding outside the grid. With scale <= 1 there is no smoothing. The docstring says: "The spatial scale in
  pixels. In practice, the scale represents the size of the moving window". The official example uses
  scales [2,4,...,512] on a 1 km grid with the legend "Scale [km]".
  Even sizes give an off-centre window. Checked with a delta at index 4: size=2 gives [4,5] and size=4 gives [3..6],
  so use odd sizes. A float scale is accepted by scipy 1.15.3 without error.
- NaN pixels are not excluded: they become non-events, and the neighbourhood fractions near a mask edge include them.
  Checked: forecast NaN where obs=5 gives FSS 0.667, because it is counted as a miss.
- Merging: fss_merge does NOT mutate its inputs because the sums are immutable scalars (checked). The sums are
  additive, so the pooled FSS over any set of days = 1 - Σ(...)/Σ(...) from summed per-day triples.
- An all-dry pair gives nan (0/0, with the warning hidden). fss_compute on a never-accumulated object raises
  ZeroDivisionError (Python floats).
- thr=0 with FSS counts every 0 as an event (>=). Do not use it.

---------------------------------------------------------------------------------------------
## 3. pysteps.verification.probscores (CRPS)

    CRPS(X_f, X_o); CRPS_init() -> {"CRPS_sum": 0.0, "n": 0.0}; CRPS_accum(CRPS, X_f, X_o); CRPS_compute(CRPS) = CRPS_sum / n
    X_f: (k, m, n, ...) with the member axis FIRST; X_o: (m, n, ...)
No CRPS_merge exists (checked with hasattr). Merging is trivial: add CRPS_sum and n.
NaN: `mask = np.logical_and(np.all(np.isfinite(X_f), axis=1), np.isfinite(X_o))`, so a pixel is dropped if ANY
member or the obs is non-finite. Checked: n = 2 of 4.
Algorithm: Hersbach (2000) decomposition with p = i/m, i.e. the CRPS of the empirical ensemble CDF (not the "fair"
CRPS). For k = 1 it equals MAE (checked: [3.0] vs 1.0 gives 2.0).
**BUG with ties (observation exactly equal to a member value).** Every branch uses strict inequalities:
    mask = X_o > X_f[:, i]                                              -> alpha = x_i - x_{i-1}
    mask = np.logical_and(X_f[:, i] > X_o, X_o > X_f[:, i - 1])         -> alpha, beta split
    mask = X_o < X_f[:, i - 1]                                          -> beta = x_i - x_{i-1}
When obs == x_{i-1} or obs == x_i, no branch fires and that interval contributes 0.
For rain, obs = 0 alongside zero-valued members is the normal case. dB_transform(inverse=True) sets every value
below 0.1 mm/h to exactly 0.0.
Checked on the real library (members, obs: pysteps vs exact E|X-y| - 0.5 E|X-X'|):
    [0,0,0,0.5,1.0], 0.0   -> 0.0200 vs 0.1000
    [0,0.5,1.0], 0.5       -> 0.0000 vs 0.1111
    [0,0,2,2,4], 0.0       -> 0.0800 vs 0.8000
    [0.2,0.7,1.5,3.0], 1.0 -> 0.3250 vs 0.3250   (no ties: correct)
Use your own CRPS instead (closed form checked against brute force, max diff 9e-16). With xs sorted ascending
(i = 1..m):
    CRPS      = mean|x_i - y| - (1/m^2)      * Σ_i (2i - m - 1) x_(i)
    CRPS_fair = mean|x_i - y| - (1/(m(m-1))) * Σ_i (2i - m - 1) x_(i)
Keep per-day sums and counts for the bootstrap. The pysteps maintainers point users to `scoringrules` for fuller
CRPS methods (issue #362). That library was not checked here.

---------------------------------------------------------------------------------------------
## 4. pysteps.verification.ensscores

    rankhist(X_f, X_o, X_min=None, normalize=True)
    rankhist_init(num_ens_members, X_min=None) -> {"num_ens_members", "n": zeros(k+1, int), "X_min"}
    rankhist_accum(rankhist, X_f, X_o)    # X_f (k,m,n,...), member axis first; raises if k != num_ens_members
    rankhist_compute(rankhist, normalize=True) -> k+1 bin frequencies (sum 1) or raw counts
- NaN: drops a pixel if obs or any member is non-finite.
- X_min: drops pairs where the obs AND all members are < X_min, then sets values < X_min to X_min - 1.
  Ties are broken at random with the GLOBAL `np.random.uniform`.
- No rankhist_merge. The counts are additive, so sum rh["n"].
- "Spread-skill" helpers: only `ensemble_skill(X_f, X_o, metric, **kwargs)` (mean over members of a deterministic
  metric) and `ensemble_spread(X_f, metric, **kwargs)` (mean of that metric over all member pairs, Zacharov &
  Rezacova 2009). Both need a 3-D X_f (l,m,n). There is no spread/skill-ratio function (RMSE of the ensemble mean
  vs mean ensemble std) in verification/ or in postprocessing/ensemblestats.py (mean, excprob, banddepth).
- STEPS calls `np.random.seed(self.__config.seed)` (steps.py ~L732), which resets the global NumPy RNG.
  Use a dedicated `np.random.default_rng` for the bootstrap.

---------------------------------------------------------------------------------------------
## 5. pysteps.utils.spectral.rapsd

    rapsd(field, fft_method=None, return_freq=False, d=1.0, normalize=False, **fft_kwargs)
- `if np.sum(np.isnan(field)) > 0: raise ValueError("input field should not contain nans")`. Checked.
  You must fill NaN first, and inf is not checked.
- Pass fft_method=np.fft. With None the field is assumed to be an already fftshifted spectrum and NO FFT is taken.
  It returns silently (checked).
- psd = |fftshift(fft2(field))|^2 / field.size; radial bins r = round(sqrt(xc^2+yc^2)); l = max(m,n).
  Length is int(l/2) for even l (256 for 512, r = 0..255, including DC) or int(l/2)+1 for odd l.
- freq = np.fft.fftfreq(l, d=d)[r_range], in cycles per unit of d. With d = 1 (1 km pixels) that is cycles/km;
  checked: freq[1] = 1/512, freq[-1] = 0.498. Wavelength = 1/freq.
- normalize=True divides by the sum over the returned bins.

---------------------------------------------------------------------------------------------
## 6. Nowcasting usage (official examples at v1.18.0)

examples/plot_steps_nowcast.py (verbatim key lines):
    R, metadata = transformation.dB_transform(R, metadata, threshold=0.1, zerovalue=-15.0)
    R[~np.isfinite(R)] = -15.0
    V = dense_lucaskanade(R)
    R_f = nowcasts.get_method("sprog")(R[-3:, :, :], V, n_leadtimes, n_cascade_levels=6, precip_thr=-10.0)
    R_f = transformation.dB_transform(R_f, threshold=-10.0, inverse=True)[0]
    R_f = nowcasts.get_method("steps")(R[-3:, :, :], V, n_leadtimes, n_ens_members, n_cascade_levels=6,
        precip_thr=-10.0, kmperpixel=2.0, timestep=timestep, noise_method="nonparametric",
        vel_pert_method="bps", mask_method="incremental", seed=seed)        # n_ens_members=20, seed=24, 2 km grid
examples/plot_extrapolation_nowcast.py:
    R, metadata = transformation.dB_transform(R, metadata, threshold=0.1, zerovalue=-15.0)
    V = motion.get_method("LK")(R[-3:, :, :])          # LK is given the NaN-containing dBR fields
    R[~np.isfinite(R)] = metadata["zerovalue"]
    R_f = nowcasts.get_method("extrapolation")(R[-1, :, :], V, n_leadtimes)
    R_f = transformation.dB_transform(R_f, threshold=-10.0, inverse=True)[0]
    fss = verification.get_method("FSS"); scales = [2, 4, ..., 512]; thr = 1.0

dB_transform(R, metadata=None, threshold=None, zerovalue=None, inverse=False) -> (R, metadata)
- Forward: zeros = R < threshold (default 0.1). R[~zeros] = 10*log10(R). The threshold becomes 10*log10(thr)
  = -10 dBR. zerovalue defaults to threshold_dB - 5 = -15. NaN stays NaN.
  Checked: [nan,0,0.05,0.1,1] -> [nan,-15,-15,-10,0].
- Inverse: threshold defaults to metadata or -10.0, zerovalue defaults to 0.0. R = 10**(R/10); R[R < 10**(thr/10)] = 0.
  Checked: back to [nan,0,0,0.1,1].

motion.get_method: names are lower-cased. "lk" and "lucaskanade" both map to dense_lucaskanade(input_images,
lk_kwargs=None, fd_method="shitomasi", fd_kwargs=None, interp_method="idwinterp2d", interp_kwargs=None, dense=True,
nr_std_outlier=3, k_outlier=30, size_opening=3, decl_scale=20, verbose=False).
- Needs T >= 2 frames.
- Returns (2,m,n), with [0] = x/u (columns) and [1] = y/v (rows), in pixels per input timestep. It returns zeros if
  no features are found.
- NaN/inf are masked: no features are detected there (Shi-Tomasi buffer_mask=5 px dilation), and the image is
  filled with its min before OpenCV. Checked: LK on NaN-containing input returns a finite V.

nowcasts.get_method("extrapolation") -> extrapolation.forecast(precip, velocity, timesteps,
extrap_method="semilagrangian", extrap_kwargs=None, measure_time=False). It returns (T,m,n) and sets
allow_nonfinite_values automatically.
semilagrangian.extrapolate:
- outval=np.nan by default, so pixels advected in from outside the domain are NaN.
  Checked: u=+1 gives NaN counts [10, 20] at leads 1-2.
- Uses map_coordinates order=1, mode="constant" for the field and mode="nearest" for the velocity.
- n_iter=1 uses the midpoint rule.

nowcasts.get_method("sprog") -> sprog.forecast(precip, velocity, timesteps, precip_thr=None, norain_thr=0.0,
n_cascade_levels=6, extrap_method="semilagrangian", decomp_method="fft", bandpass_filter_method="gaussian",
ar_order=2, conditional=False, probmatching_method="cdf", num_workers=1, fft_method="numpy", domain="spatial",
extrap_kwargs=None, filter_kwargs=None, measure_time=False). It returns (T,m,n).
- precip_thr is required (ValueError if None).
- precip must be (>= ar_order+1, m, n) and only the last ar_order+1 frames are used.
- velocity must be all finite (ValueError).

nowcasts.get_method("steps") -> steps.forecast(precip, velocity, timesteps, n_ens_members=24, n_cascade_levels=6,
precip_thr=None, norain_thr=0.0, kmperpixel=None, timestep=None, extrap_method="semilagrangian",
decomp_method="fft", bandpass_filter_method="gaussian", noise_method="nonparametric", noise_stddev_adj=None,
ar_order=2, vel_pert_method="bps", conditional=False, probmatching_method="cdf", mask_method="incremental",
seed=None, num_workers=1, fft_method="numpy", domain="spatial", extrap_kwargs=None, filter_kwargs=None,
noise_kwargs=None, vel_pert_kwargs=None, mask_kwargs=None, measure_time=False, callback=None, return_output=True).
It returns (n_ens_members, T, m, n).
- kmperpixel (km/pixel) and timestep (minutes, the time step of the motion vectors) are REQUIRED when
  vel_pert_method is not None or mask_method == "incremental" (ValueError otherwise).
- precip_thr is required when mask_method is not None, conditional=True, probmatching "mean", or noise_stddev_adj "auto".
- The incremental mask grows by mask_f*timestep/kmperpixel pixels per step (mask_f=1.0 means 1 km/min), with mask_rim=10.
- vel_pert_kwargs p_par/p_perp default to BPS2006 values. The docstring also lists LK-fitted values for fmi/mch.
- Seeding: np.random.seed(seed) is global, then per-member RandomState chains.
For our grid: kmperpixel=1.0, timestep=10, precip_thr=-10.0 (dBR), inputs R[-3:] (ar_order=2), timesteps=20.

NaN inside S-PROG/STEPS:
- domain_mask = logical OR of ~isfinite over the input frames.
- Inputs are filled internally with each frame's nanmin.
- Every forecast step sets `[domain_mask] = np.nan`, and that region is then advected.
- The inflow boundary is also NaN, because outval defaults to NaN in nowcast_main_loop.
The official STEPS example fills NaN with -15 dBR before LK and the nowcast. Even so, the outputs still have NaN
inflow bands, so the verification mask must be common to all models.
Pitfall: do not pass "outval" in extrap_kwargs to sprog/steps. Their init step calls
extrapolate(precip[i], velocity, ar_order - i, "min", **extrap_kwargs), so outval would be given twice (TypeError).

---------------------------------------------------------------------------------------------
## 7. torch 2.8.0: grid_sample / max_pool2d

F.grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=None)  [None -> False, with a warning]
- 4-D: input (N,C,H_in,W_in), grid (N,H_out,W_out,2) -> output (N,C,H_out,W_out).
- grid[n,h,w] = (x, y): x indexes WIDTH (columns), y indexes HEIGHT (rows).
  "values x = -1, y = -1 is the left-top pixel ... x = 1, y = 1 is the right-bottom pixel".
- Modes: 'bilinear' | 'nearest' | 'bicubic' (bicubic is 4-D only and can overshoot).
  Padding: 'zeros' | 'border' | 'reflection'.
- Unnormalize (aten/src/ATen/native/GridSampler.h):
    align_corners=True : p = ((g + 1) / 2) * (size - 1)      # -1 -> centre of pixel 0, +1 -> centre of pixel size-1
    align_corners=False: p = ((g + 1) * size - 1) / 2        # -1 -> -0.5 (outer edge), +1 -> size-0.5
- Docs note: "NaN values in grid would be interpreted as -1." Checked on 2.8.0, CPU and CUDA: true only for
  padding_mode border/reflection. With padding_mode="zeros" the output is NaN.
- Input NaN spreads to neighbours even under an exact identity warp (0 * NaN). Checked: 1 NaN in gives NaN at
  (2,2) and (2,3). So fill NaN before sampling and carry a validity mask.
- Gradients: tools/autograd/derivatives.yaml has
  `grid_sampler_2d: input, grid: grid_sampler_2d_backward(...)`, so it is differentiable w.r.t. both input and grid.
  In nearest mode the grid gradient is zero (GridSamplerKernel.cpp: "grid has zero 0 gradient in Nearest mode";
  checked). With border padding, clipped coordinates also get a zero grid gradient (clip_coordinates_set_grad).
  Docs: the CUDA backward "may induce nondeterministic behaviour".
- Checked: identity error 4.8e-7 for both conventions when the grid uses the matching formula. A grid built for True
  but sampled with False gives max error 30.75 on a 6x7 ramp (half-pixel shifts plus zero-padding bleed at the borders).

max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)
- stride defaults to kernel_size. Padding is implicit -inf.
- The docs do NOT mention NaN. In the source, the CPU kernel (aten/src/ATen/native/cpu/MaxPoolKernel.cpp) uses
  `(val > maxval) || is_nan(val)` and the CUDA kernel (aten/src/ATen/native/cuda/DilatedMaxPool2d.cu) uses
  `(val > maxval) || at::_isnan(val)`, so NaN propagates.
  Checked on CPU and CUDA: a 2x2 window containing NaN gives NaN.

### Recipe: checked to reproduce pysteps semilagrangian.extrapolate to 4e-15 (float64), with an identical NaN mask
### (sheared/sinusoidal flow, 96x128, 6 steps, with and without an interior NaN patch)

    import torch, torch.nn.functional as F

    def warp(img, x, y, padding_mode):
        """Bilinear sample img (N,C,H,W) at pixel coords x (column), y (row) of shape (N,H,W)."""
        H, W = img.shape[-2:]
        grid = torch.stack((2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1), dim=-1)  # (N,H,W,2), order (x, y)
        return F.grid_sample(img, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True)

    def semilagrangian(field, uv, n_steps):
        """Backward semi-Lagrangian advection, midpoint rule (= pysteps n_iter=1).
        field (N,1,H,W) may contain NaN; uv (N,2,H,W) px/step, uv[:,0]=u (+column), uv[:,1]=v (+row)."""
        N, _, H, W = field.shape
        yy, xx = torch.meshgrid(torch.arange(H, dtype=field.dtype, device=field.device),
                                torch.arange(W, dtype=field.dtype, device=field.device), indexing="ij")
        xx, yy = xx.expand(N, H, W), yy.expand(N, H, W)
        finite = torch.isfinite(field).to(field.dtype)
        f0 = torch.nan_to_num(field, nan=0.0)
        dx = torch.zeros_like(xx); dy = torch.zeros_like(yy)
        v = uv
        out = []
        for _ in range(n_steps):
            v = warp(uv, xx + dx - v[:, 0] / 2, yy + dy - v[:, 1] / 2, "border")  # velocity at midpoint
            dx, dy = dx - v[:, 0], dy - v[:, 1]
            v = warp(uv, xx + dx, yy + dy, "border")                              # first guess for next step
            xs, ys = xx + dx, yy + dy
            val = warp(f0, xs, ys, "zeros")                                      # ALWAYS resample the t0 field
            ok = (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1)            # departure point inside domain
            ok &= warp(finite, xs, ys, "zeros")[:, 0] > 1 - 1e-6                 # all 4 neighbours were finite
            out.append(torch.where(ok[:, None], val, torch.full_like(val, float("nan"))))
        return torch.cat(out, 1)  # (N, n_steps, H, W)

Notes on the recipe:
- align_corners=True with g = 2p/(S-1) - 1 makes integer pixel indices land exactly on pixel centres. Zero motion is
  then an identity, and the result matches scipy map_coordinates (pysteps).
- The cost of that choice is that the normalisation depends on S-1. Rebuild the grid if the resolution changes.
- If you prefer align_corners=False, use g = (2p+1)/S - 1. Never mix the two conventions.
- Velocity is sampled with "border" (= scipy mode="nearest"). The field is sampled with "zeros" plus a
  coordinate-based mask, which gives pysteps' NaN outval.
- To avoid compounding bilinear diffusion over 20 steps, resample the ORIGINAL field at the accumulated
  displacement, as pysteps does. Do not re-warp the previous output.
- Simple u=+1 check: row [0..6] becomes [0,0,1,2,3,4,5], so the content moves toward +x (right) when sampling at x-u.
