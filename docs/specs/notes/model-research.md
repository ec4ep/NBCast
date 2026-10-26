# Model-implementation research notes (Nha Be thesis): primary-source verification

Date: 2026-10-26. Read-only research. Nothing was installed; no project file was modified.

**Status labels**
- **[P]**: verified in the primary source. That means the paper PDF/HTML or the authors' official repo, read directly and quoted below.
- **[S]**: secondary source. A third-party re-implementation, used only to cross-check.
- **[UNVERIFIED]**: not found in any primary source.
- **[EST]**: my own derivation or estimate. It was not measured.

**Where the downloaded material is.** Downloads and shallow clones live in
`/tmp/claude-1000/-home-tun-ecaep-nowcastnet-rewritten/f4969e02-d315-4435-bc27-fb5c6a3eac48/scratchpad/dl_*`. Each has its own folder, and none of the code was executed.

| Repo | Branch @ commit |
|---|---|
| FACL | main @ f46009f |
| STLDM | main @ f0e3d21 (2026-10-02) |
| OpenSTL | OpenSTL-Lightning @ eecf8a3 |
| DiffCast | main @ e934093 |
| CasCast | master @ 487a68b |
| PreDiff | main @ 30ce3a0 |
| SDIR | main @ 5054823 |

**Cross-check against the existing digest.** The prior digest is `/home/tun/ecaep/nhabe-nowcast/docs/handoff/research-digest-2026-10-23.txt`. Its entries S12/S13 (NowcastNet) were marked "chưa kiểm chứng" (not yet verified). All their numbers are now confirmed against the Nature Methods text, with these additions:
- the evolution-network learning-rate schedule;
- the Sobel kernels;
- the discriminator figure;
- the CSI-neighbourhood stride.

The digest has no entry for the DGMR acceptance formula; it is added below.

The digest's STLDM entry (row "Code MIT + weights HKO-7 ✓") is confirmed. One new issue was found: HEAD has a broken import (see Q5).

---------------------------------------------------------------------------------------------------

## Q1. NowcastNet (Zhang et al., Nature 619, 526–532, 2023): training recipe

Sources:
- Methods (HTML): https://www.nature.com/articles/s41586-023-06184-4
- Supplementary Information PDF: https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-023-06184-4/MediaObjects/41586_2023_6184_MOESM1_ESM.pdf
- Extended Data Fig. 1 (architecture): https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41586-023-06184-4/MediaObjects/41586_2023_6184_Fig5_ESM.jpg

### (a) Evolution network [P]

Verbatim, Methods, "Evolution network":

> "The objective function for training the evolution network comprises two parts. The first part is the accumulation loss, which is the sum of the weighted L1 distances between real observations and predicted fields:
> J_accum = Σ_{t=1}^{T} ( L_wdis(x_t, (x'_t)_bili) + L_wdis(x_t, x''_t) ).  (4)
> L_wdis(x_t, x'_t) = ‖ (x_t − x'_t) ⊙ w(x_t) ‖_1,  (5)
> in which the pixel-wise weight w(x) = min(24, 1 + x) is taken from DGMR ... We follow DGMR and use a weight proportional to the rain rate and clip it at 24 for robustness to spuriously large values in radar observations."

> "The second part is the motion-regularization term in the form of gradient norm ...
> J_motion = Σ_{t=1}^{T} ( ‖∇v_t^1 ⊙ √w(x_t)‖_2^2 + ‖∇v_t^2 ⊙ √w(x_t)‖_2^2 ),  (6)
> ... The gradient of the motion fields ∇v is computed approximately with the Sobel filter:
> ∂1 v ≈ [[1,0,−1],[2,0,−2],[1,0,−1]] ∗ v,   ∂2 v ≈ [[1,2,1],[0,0,0],[−1,−2,−1]] ∗ v  (7)"

> "J_evolution = J_accum + λ J_motion.  (8)"

> "During training, we sample the radar fields with 256 × 256 spatial size as the input. On both the USA and China datasets, we fix input length T0 = 9 and set output length T = 20 for training and take the first 18 predicted fields for evaluation. Note that increasing T0 does not provide substantial improvements and T0 ≥ 4 is sufficient. The tradeoff hyperparameter λ is set as 1 × 10−2. We use the Adam optimizer with a batch size of 16 and an initial learning rate of 1 × 10−3, and train the evolution network for 3 × 10^5 iterations, during which we decay the learning rate to 1 × 10−4 at the 2 × 10^5th iteration."

Operator details that matter for re-implementation:

> "...we opt for the nearest interpolation in the backward semi-Lagrangian scheme for computing x'_t. Yet, the nearest interpolation is not differentiable at v1:T. We resolve this gradient difficulty by using bilinear interpolation (bili) to advect (x'_t)_bili from x''_{t−1}, v1:T, and use (x'_t)_bili to compute the accumulation loss for optimizing the motion fields. Then we use the nearest interpolation to compute x'_t ... and compute the evolved field x''_t = x'_t + s_t. After each round of the evolution operator, we detach the gradient between two consecutive time steps..."

> "We take precipitation rate instead of radar reflectivity as the unit of radar field x"

> "We cap the rain rates at the value of 128 mm h−1."

> "The spectral normalization technique is applied in every convolution layer" (of the evolution U-Net)

The data are on the 0.01° grids downscaled to half width and height, which gives about 2 km pixels. Training crops are 256×256 in time windows of "temporal size 270 min".

Note on DGMR's weight function. DGMR's own text prints the weight as "w(y) = max(y + 1, 24) ... clipped at 24", which is a typo. NowcastNet's `min(24, 1+x)` is the intended form.

### (b) Generative network, temporal discriminator and losses [P]

> "The temporal discriminator takes as input real radar observations x_{1:T} and final predicted fields x̂_{1:T} and outputs scores of how likely they are being real or fake. At its first layer, the inputs are processed by 3D convolution layers with several kernel sizes at the temporal dimension from 4 to the full horizon. Then the multiscale features are concatenated and feedforwarded to subsequent convolutional layers with spectral normalization applied in each layer."

> "J_disc = L_ce(D(x_{1:T}), 1) + L_ce(D(x̂_{1:T}), 0),  (9) ... J_adv = L_ce(D(x̂_{1:T}), 1).  (10)"

That is the non-saturating BCE GAN loss.

> "...we aggregate the k predictions x̂^{z_i} and real fields x1:T respectively by a max-pooling layer Q in the spatial dimension, with kernel size and stride set as 5 and 2, correspondingly. ... the pool regularization is defined as the weighted distance between spatial-pooled observations and the mean of k spatial-pooled predictions
> J_pool = L_wdis( Q(x_{1:T}), (1/k) Σ_i Q(x̂^{z_i}_{1:T}) ).  (11)
> J_generative = β J_adv + γ J_pool.  (12)
> We set the number of ensemble members as k = 4, adversarial loss weight β = 6 and pool-regularization weight γ = 20. Similar to the evolution network, we set input length T0 = 9 and output length T = 20. We use the Adam optimizer with a batch size of 16 and an initial learning rate of 3 × 10−5 for the nowcast encoder, the nowcast decoder and the temporal discriminator and train the generative network for 5 × 10^5 iterations."

Main text: "Learning is framed as the training of a conditional generative adversarial network, given the pre-trained evolution network".

Extended Data Fig. 1 marks the x''_{1:T} → nowcast encoder path and the evolution-conditioning (SPADE) arrows as "No gradient process". J_generative therefore does not update the evolution network.

Extended Data Fig. 1c, temporal discriminator (read from the figure):
- **Input.** Concat of x̂_{1:T} (20,H,W) and x_{−T0:0}. The figure draws the past input as (4,H,W), which means it was drawn with T0 = 4; training uses T0 = 9. So the discriminator is conditioned on past frames.
- **Three parallel first-layer branches:**
  - Conv2D, kernel (9,9), stride (2,2) → (64, H/2, W/2)
  - Conv3D, kernel (4,9,9), stride (1,2,2) → (4 ch, 21 t, H/2, W/2)
  - Conv3D, labelled kernel (4,9,9), stride (1,2,2) → (8 ch, 5 t, H/2, W/2)
- **Temporal kernel of the third branch.** The label is (4,9,9), but 24 input frames → 5 time steps implies a temporal kernel of 20, the "full horizon" in the text. **[EST]** The label is a figure typo; the kernel is 20.
- **After the branches.** Flatten & concat → (188 = 64+84+40, H/2, W/2). Then 4 "L Blocks": (128,H/4) → (256,H/8) → (512,H/16) → (512,H/16). Then BN → LeakyReLU → 3×3 conv → (1, H/16, W/16), a patch-level logit map.
- **L Block (ED Fig. 1e).** Two paths that are summed: (BN → 3×3 conv) + (BN → ReLU → 3×3 conv). The text says spectral norm is applied in each layer.
- **Noise.** z ∈ (32, H/32, W/32), drawn from N(0,1). The noise projector maps it to (256, H/8, W/8). The rewritten repo's `NowcastNet.forward` matches this.

[S] MindSpore-Earth r0.7 re-implementation (Huawei, Apache-2.0). Source code: https://gitee.com/mindspore/mindscience/raw/r0.7/MindEarth/applications/nowcasting/Nowcastnet/src/discriminator.py and https://gitee.com/mindspore/mindscience/raw/r0.7/MindEarth/applications/nowcasting/Nowcastnet/src/loss.py. Where it differs from the paper:
- **Discriminator first layer.** Three **2D** 9×9/stride-2 convs with 64/84/40 channels over the 29 stacked frames, instead of 3D convs.
- **Pool regulariser.** `nn.MaxPool2d(kernel_size=4, stride=2)`, where the paper says 5/2, and default `beta=8.`, where the paper says 6. It uses noise[...,0] for the adversarial term and four other noise draws for the pooled ensemble.
- **Evolution loss.** It uses `weights = where(x > 23, 24, x + 1)`. The distance is a mean rather than a sum, and the total is divided by t_out. Bilinear warp is used for the loss and nearest warp for propagation, with stop_gradient each step and Sobel motion regularisation. Its `custom_2d_conv_sobel` adds the same term twice, a harmless factor of 2.

Use this as a cross-check only; the paper is authoritative.

### (c) Transfer / fine-tuning protocol [P]

> "Given a pre-trained NowcastNet model, we use the objectives Jevolution and Jgenerative to fine-tune its evolution network and generative network through decoupled backpropagation, which detaches the gradients between Jevolution and Jgenerative. As the physical knowledge behind the precipitation is universal and transferable across the world, we decrease the learning rate of the evolution network as one-tenth that for the generative network to avoid forgetting of physical knowledge. We pre-train a NowcastNet model on a large-scale dataset and fine-tune it to a small-scale dataset with the Adam optimizer, but only for 2 × 10^5 iterations."

> "All deep-learning models, including NowcastNet, DGMR, PredRNN-V2 and U-Net, are trained on the USA dataset (years 2016–2020) by the Adam optimizer with a batch size of 16 for 5 × 10^5 iterations and transferred to the China dataset by fine-tuning for 2 × 10^5 iterations. ... using the same weighting scheme w(x) ... and the same sampling strategy of training data."

**Data size [P].** China composites are 3,584×3,584 at 0.01°, downscaled ×2. Training covers 1 Sep 2019 – 31 Mar 2021, with the first day of each month moved to validation. Test covers 1 Apr – 30 Jun 2021.

The number of training crops is not reported; sampling is hierarchical. The importance-sampled test sets have 96,000 crops (USA) and 40,000 (China). These are derived from "we enlarge the dataset size to 288,000 for the USA case and 120,000 for the China case, three times larger than the importance-sampled test datasets".

**[UNVERIFIED] / not stated:**
- the absolute fine-tuning learning rates (only the 1:10 ratio is given);
- whether the discriminator is re-initialised for fine-tuning;
- the LR schedule during fine-tuning;
- the value of κ used for CSI-neighbourhood in main Fig. 4. The Supplementary uses 3×3, 5×5 and 9×9.

**Evaluation details [P]:**
- Hyperparameter tuning uses the criterion (CSIN16 + CSIN32 + CSIN64)/3. For the generative network, the PSD must also be "no worse than that of pySTEPS".
- Test inputs are 512×512 for PSD. For the other metrics they are 256×256, scored on the central 64×64 cube. k = 4 members.

**Importance sampling in NowcastNet [P]:** eq. (13) Pr(x) = Σ_t ‖g(x_t)‖_1 + ε.
- Training uses g(x) = 1 − e^{−x} on valid grids and g = 0 on missing grids.
- Testing uses g(x) = x.
- Training crops are 256×256 × 270 min at offsets of 32. Test crops are 512×512.
- Sampling is "hierarchical sampling during training, by first sampling the full-frame series and then sampling the crop series".

---------------------------------------------------------------------------------------------------

## Q2. Pooled CSI (CSI-POOL4 / CSI-POOL16) as implemented

The papers say only "4×4 and 16×16 max pool" (CasCast) or "pooling scale 4×4 and 16×16 ... following DGMR" (PreDiff, DiffCast). The official code settles the details.

| Source | Pool type | Kernel | Stride | Order | Ensemble handling |
|---|---|---|---|---|---|
| CasCast, `utils/metrics.py::preprocess_pool` [P] | max (avg also computed, but the paper reports max) | 4, 16 | = kernel | pool continuous 0–255 values, then threshold ≥ t | CSI on the **ensemble MEAN** of 10 members (`models/latent_diffusion_model.py`: `data_dict['pred'] = sample_predictions.mean(dim=1)`) |
| DiffCast, `utils/metrics.py::max_pool` [P] | max (numpy reshape) | 4, 16 | = kernel | pool, then threshold ≥ t | single sample. Quirk: pads `pool − H%pool` even when divisible, which adds an all-zero row/col of blocks (affects only correct negatives) |
| PreDiff, `src/prediff/datasets/sevir/evaluation.py` (`preprocess_type="sevir_pool{s}"`) [P] | max | s | = s | pool, then threshold ≥ t | each of 8 members accumulated separately into hits/misses/FA |
| FACL, `utilspp.py::tfpn(radius)` [P] | `nn.MaxPool2d(radius)` | 4, 16 | = kernel | pool, then threshold | deterministic |
| STLDM, `utilspp.py::tfpn_pool` [P] | max | 4, 16 | **kernel//4** (1 for k=4, 4 for k=16) | **threshold, then pool** | each of 10 members accumulated (`ens_eval.py`) |
| DGMR Supp. E.3 [P] (FSS / pooled CRPS, not CSI) | avg and max | K | **⌈K/4⌉** | n/a | importance-weighted |
| NowcastNet Supp. B [P] | max | κ (3/5/9 in Supp.) | **⌊κ/2⌋** | pool, then threshold | 4 members |

Verbatim:
- DGMR E.3: "We average over all K × K neighborhoods of target grid cells ... subject to a horizontal and vertical stride of ⌈K/4⌉."
- NowcastNet Supp. B: "CSI-Neighborhood calculates the counts of hit, miss and false alarm after max pooling with kernel size κ and stride ⌊κ/2⌋."
- CasCast: "We also follow (Ravuri et al., 2021; Zhang et al., 2023) to report the CSI at 4×4 and 16×16 max pool scaling".

**Key fact [EST, exact math].** For MAX pooling with a "≥ t" threshold, threshold-then-pool equals pool-then-threshold, because max(x) ≥ t iff some x ≥ t. Order matters only for average pooling. Stride (= k vs k/4 vs k/2) and ensemble aggregation (mean vs per-member) do change the numbers. Pooled CSI is therefore not comparable across these papers.

**Local note.** `/home/tun/ecaep/nowcastnet-rewritten/nowcastnet/evaluation/metrics.py::compute_csi_neighbor` uses `MaxPool2d(kernel_size=k, stride=k//2)` with default k=2. That is NowcastNet's convention, not CasCast's.

---------------------------------------------------------------------------------------------------

## Q3. FACL and PCPSD

### FACL (Yan et al., NeurIPS 2024) [P]

Sources: paper https://arxiv.org/abs/2410.23159; code https://github.com/argenycw/FACL (MIT).

Paper eqs. (2)–(6):
- Orthonormal DFT: F = DFT(X)/√(MN).
- FAL(X, X̂) = (1/MN) Σ_pq ( |F|_pq − |F̂|_pq )²  (4)
- FCL(X, X̂) = 1 − ( ½ Σ [F F̂* + F̂ F*] ) / sqrt( Σ|F|² Σ|F̂|² )  (5)
- FACL(X, X̂, t) = FAL if p > P(t), else FCL, with p ~ U[0,1].  (6)

> "P(t) always decreases from 1 to 0 such that the model is first trained with 100% FCL ... and then the models are more frequently trained with FAL" ... "α determines the ratio of the training steps where P(t) = 0" ... "we believe setting α = 0.1 or 0.2 as a default value"

Required modifications:
> "A sigmoid layer is appended to the end of the model" (outputs in [0,1]) ... "the cosine annealing learning rate scheduler is used rather than the conventional reduce-on-plateau scheduler."

Official code, `utilspp.py::RandomScheduling`:
```python
const_step = int(total_step*const_ratio)            # const_ratio = alpha (e.g. --loss facl-0.1)
self.prob_thres = torch.linspace(1,0, int(total_step-const_step))
# every micro_batch steps: self.out = 1 if random.random() > prob else 0   (prob = prob_thres[step], last value 0 after the ramp)
def fcl(self, fft_pred, fft_truth):
    conj_pred = torch.conj(fft_pred)
    numerator = (conj_pred*fft_truth).sum().real
    denominator = torch.sqrt(((fft_truth).abs()**2).sum()*((fft_pred).abs()**2).sum())
    return 1. - numerator/denominator
def fal(self, fft_pred, fft_truth):
    return nn.MSELoss()(fft_pred.abs(), fft_truth.abs())
def forward(self, pred, gt):                         # pred: (B,T,C,H,W)
    fft_pred = torch.fft.fftn(pred, dim=[-1,-2], norm='ortho')
    fft_gt = torch.fft.fftn(gt, dim=[-1,-2], norm='ortho')
    prob = self.get_thres()
    _, _, _, H, W = pred.shape
    weight = np.sqrt(H*W)
    loss = prob*self.fal(fft_pred, fft_gt) + (1-prob) * self.fcl(fft_pred, fft_gt)
    return loss*weight
```

Code-level facts [P]:
- The FCL sums run over the WHOLE batch tensor, giving one global correlation per batch.
- The loss is multiplied by √(HW).
- `total_step = len(train_loader)*epochs/micro_batch`.
- Optimiser: AdamW (lr 1e-3, wd 0.01), cosine to 1e-6 (Table 13).
- SimVP used is **v1 (IncepU)**: hid_S 16, hid_T 256, N_S 4, N_T 8, groups 8.
  - SEVIR: 384², 13→12, batch 4, 50 epochs.
  - HKO-7: 480², 5→20, batch 4, 50k steps.

[EST, exact math] By Parseval with the unitary DFT, Σ F F̂* = Σ x x̂ for real fields. FCL computed over full spectra is therefore identical to **1 − uncentred cosine similarity in pixel space**, and needs no FFT. FAL (amplitude only) is the genuinely spectral, translation-invariant term.

Caveats seen in the code (do not copy):
- `train_sevir.py` calls `optimizer.step()` twice per batch when micro_batch=1.
- `models/simvpp.py` zero-pads the skip tensor along the flattened (B·T) axis when T_out > T_in. That misaligns skips across samples when batch > 1.

Paper limitations:
> "we assumed the data to be monotonic radar echo, which might not generalize well to multi-..." (modal inputs)

The paper also shows that BMSE (an intensity-weighted loss) beats FACL on HKO-7 CSI (Table 10; see digest S9).

### PCPSD (SDIR, ICML 2026) [P]

Sources: paper https://arxiv.org/abs/2606.02661 (§3.5–3.6); code https://github.com/RuntimeWarning/SDIR (README says MIT; no LICENSE file in the repo).

Paper:
- P(ky,kx) = |rFFT(Y ⊙ w_Hann)|² / (HW). Positive non-Nyquist frequencies are doubled.
- S(k) = mean of P over radial bin B_k, with k ∈ [0,1].
- L_pcpsd = Σ_k Ω(k,s)·(log S_pred(k) − log S_gt(k))² / Σ_k Ω(k,s)  (10)
- Ω(k,s) = (k+ϵ)^γ · {0.2 if k ≤ k_s(s); 1.0 if k > k_s(s)}, with k_s = s/W.  (11)
- L = L_base + L_res + φ(s) L_pcpsd, with φ(s) = η (s/W)², η = 0.01.  (12)
- s = ⌊W·σ⌋, σ ~ Beta(1,3) (the frequency curriculum).

Code, `model/psdloss.py`, as called from `engine.py`: `PSDLoss(nbins=64, log_spectrum=True, normalize="shape", high_freq_boost=1.0, apply_hann_window=True, apply_log1p=True, log1p_scale=50.0)`. It adds steps not in the paper:
- an x → log1p(50·x) transform before the PSD;
- each radial spectrum normalised to unit sum ("shape"), so absolute energy is not compared;
- base weight (bin_centre + 0.1)^1.0, i.e. γ = 1 and ϵ = 0.1;
- radius normalised by the max (corner) radius;
- bins at or below `s/W·nbins` get weight 0.2.

The training call is `loss = l_base + l_res + (0.01*(s/W)**2 * l_psd).mean()`. E[(s/W)²] = 0.1 under Beta(1,3), so the effective average weight is about 1e-3.

**Simplicity / safety for a deterministic backbone [EST]:**
- **FACL.** Simplest code: about 15 lines, plus an official MIT implementation and results on SimVP, ConvLSTM, PredRNN and Earthformer over SEVIR, HKO-7 and MeteoNet. But it *replaces* the pixel loss. That needs a sigmoid output on [0,1] data and drops intensity weighting; pixel CSI fell in 4/9 pairs and BMSE beat it on CSI.
- **PCPSD.** Additive to L1, phase-blind and radially averaged, so it is a weak constraint and low-risk. But it has several knobs, its published evidence is only inside SDIR's curriculum, and paper and code differ.
- **Recommendation.** Main loss: w(x)·L1 + λ·(FAL or PCPSD) as a small additive regulariser; this combination is untested in the literature [UNVERIFIED]. Run FACL-as-published only as a separate ablation row.

---------------------------------------------------------------------------------------------------

## Q4. SimVP-v2 (gSTA) in OpenSTL [P]

Repo: https://github.com/chengtan9907/OpenSTL (default branch OpenSTL-Lightning). LICENSE: **Apache-2.0**. Loss: `nn.MSELoss()` (`openstl/methods/base_method.py`).

Configs (verbatim values):
- **`configs/sevir/SimVP.py`** (SEVIR VIL 13→12, 384×384 in `dataset_constant.py`): `model_type='IncepU'` (i.e. SimVP **v1**, not gSTA), spatio_kernel_enc/dec 3, hid_S 64, hid_T 256, N_T 4, N_S 2, lr 5e-3, batch_size 8, drop_path 0.1, sched 'onecycle', warmup_epoch 0, metric_threshold 74. Epochs are not set, so the parser default of 200 applies.
- **`configs/taxibj/simvp/SimVP_gSTA.py`**: gSTA, k 3/3, hid_S 32, hid_T 256, N_T 8, N_S 2, lr 5e-4, bs 16, drop_path 0.1, cosine, warmup_epoch 5 (benchmark: 50 epochs, single GPU).
- **`configs/weather/r_5_625/SimVP_gSTA.py`**: gSTA, hid_S 32, hid_T 256, N_T 8, N_S 2, lr 5e-3, bs 16, drop_path 0.1, cosine, warmup 0.
- **`configs/weather/t2m_1_40625/SimVP_gSTA.py`** (128×256): same model, lr 5e-3, bs 4 per GPU × 4 GPUs, cosine. 50 epochs, 12.76M params, 112 GFLOPs.
- **`configs/mmnist/simvp/SimVP_gSTA.py`**: hid_S 64, hid_T 512, N_T 8, N_S 4, lr 1e-3, bs 16, onecycle.
- **Model defaults (`SimVP_Model`)**: mlp_ratio = 8, gSTA kernel 21 (decomposed). Parser defaults: Adam, wd 0, onecycle, lr 1e-3, epoch 200, fp16 False.

**Input/output lengths [P].** In `openstl/methods/simvp.py` the model always outputs T_in frames; `SimVP_Model` uses `T, C, H, W = in_shape  # T is pre_seq_length`.
- aft == pre: one pass.
- aft < pre: slice.
- aft > pre: autoregressive rollout, `d = aft//pre` full passes plus a remainder pass on the model's own outputs. For 9→20 that is 3 passes (9+9+2), and training backprops through all of them.

Equal lengths are not required, but one-shot T_in ≠ T_out needs a model edit. Precedents:
- STLDM `stldm/modules.py::SimVPV2_Model`: translator `MidMetaNet(T*hid_S, T2*hid_S*2, ...)`.
- FACL `models/simvpp.py`: translator T→T2 plus padded skips (buggy for B > 1).
- DiffCast `models/simvp/simvp_iter.py`: rollout.

**Memory [UNVERIFIED].** OpenSTL reports params, FLOPs and FPS only.

[EST] Analytic activation estimate (script: `/tmp/claude-1000/-home-tun-ecaep-nowcastnet-rewritten/f4969e02-d315-4435-bc27-fb5c6a3eac48/scratchpad/scripts/mem_est.py`). Assumptions: gSTA block ≈ 13d + 3·(8d) saved floats per translator pixel; encoder ≈ 150 and decoder ≈ 282 floats per full-res pixel per frame at hid_S 32. GiB per sample, fp32 (bf16 is roughly ×0.5–0.7). Both columns use hid_S 32, hid_T 256, N_T 8.

| Config | 256² | 512² |
|---|---|---|
| N_S 2 (OpenSTL TaxiBJ/Weather style), OpenSTL rollout 9→20 | ≈16.5 | ≈66 |
| N_S 2, one-shot 9→20 translator | ≈6.1 | ≈25 |
| N_S 4, one-shot 9→20 | **≈2.9** | **≈11.6** |
| N_S 4, rollout | ≈6.4 | ≈26 |

Conclusion [EST]: use N_S=4 with a one-shot 9→20 translator, 256² crops, bf16 autocast and batch about 4. Inference on full 512² is possible because gSTA is fully convolutional. 512² training is batch 1 at best. Measure with `torch.cuda.max_memory_allocated()`.

---------------------------------------------------------------------------------------------------

## Q5. STLDM (Foo et al., TMLR 12/2025) [P]

Sources: https://arxiv.org/abs/2512.21118 (PDF header: "Published in Transactions on Machine Learning Research (12/2025)"); https://github.com/sqfoo/stldm_official (MIT, "Copyright (c) 2025 sqfoo"); OpenReview https://openreview.net/forum?id=f4oJwXn3qg.

**Architecture/config (`stldm/config.py`, STLDM_HKO):**
- vp_param: shape_in (5,1,128,128), shape_out (20,1,128,128), hid_S 32, hid_T 512, N_S 4, N_T 8, groups 8, sigmoid.
- stldm_param: in_ch 32, chs_mult [1,2,4,8], base_ch 64, heads 4, dim_head 32, patch_size 16.
- Diffusion: timesteps 50, sampling_timesteps 20, objective 'pred_v'.
- The VAE is the SimVP encoder: 1×128×128 → 32×32×32 latent.
- The translator is gSTA SimVP-v2 in latent space, mapping T·hid_S → 2·T2·hid_S (mean and log-variance), so T_in ≠ T_out is native.

**Training [P]** (paper App. A.4 and `train.py`):
- "We trained the models for 200k training steps in total on all benchmarks with a batch size of 4. The learning rate is scheduled with a 2k steps warm-up period, followed by a Cosine Annealing Scheduler decaying from the peak learning rate of 1e−4."
- Code details: AdamW, grad-clip 1.0, fp32 (no AMP), and `--micro_batch` accumulation.
- Loss = recon (VAE MSE + 1e-6·KL) + mu_loss (MSE of the decoded deterministic forecast) + diffusion loss (15% unconditional dropout for CFG) + prior KL.
- **Stages.** The default is end-to-end ("Strategy C"). Strategies A (every part separately) and B (frozen pre-trained VAE) are reported to score about the same on skill with lower memory (Table 3). The code supports `--ae_ckpt` and `--back_ckpt` to freeze pretrained parts.
- **Inference.** DDIM 20 steps, CFG strength 1.0.

**Data/frames [P].** "To alleviate the computation cost, we downscale the spatial resolution to 128 × 128".
- HKO-7: 5 → 20 frames (6 min), train 2009–2014, test 2015.
- SEVIR: 13 → 12.
- MeteoNet: 5 → 20.
- App. D: also HKO-7 at 256×256.

**Cost [P].**
- Table 7: "STLDM from end to end 2 hours 23 minutes" per 10k steps, at 128² and batch 4, on one RTX 3090. So 200k steps ≈ 48 GPU-hours on a 3090 [EST arithmetic].
- Table 6, inference per sample on an RTX 3090: 0.55 s (128²), 0.66 s (256²), 2.41 s (512²), versus DiffCast 20.5/25.06/99.9 s.

**Weights [P].** The README links checkpoints for three configs: 3D @128, 2D-spatial @128, 3D @256, via OneDrive and Google Drive. The Drive folder "TMLR2025_STLDM" contains only `hko-7`. The first config is also on Hugging Face (needs an HF token), plus a demo Space at https://huggingface.co/spaces/sqfoo/STLDM. Only HKO-7 weights exist.

**Dependencies [P]** (`requirements.txt`): python 3.9, torch==1.12.1+cu116, torchvision 0.13.1, torchmetrics==0.11.0, lpips 0.1.4, einops, omegaconf, h5py, opencv-python 4.8, scikit-image 0.19, tensorboard 2.9, numpy 1.24, plus many unrelated jupyter pins.

**[P] HEAD is broken.** Commit f0e3d21 (2026-10-02) added `from stldm.stldm_mm import model_setup as mm_setup` to `stldm/__init__.py`, but `stldm/stldm_mm.py` is not in the repo, so `import stldm` fails. Pin 49b2348 (2026-09-21) or delete that line.

**[P] Eval.** Pooled CSI uses threshold-then-maxpool with stride k//4. The 10 members are accumulated separately.

**Changes needed for 9→20 at 256 / 512 on 12 GB [EST]:**
1. Add a new config with shape_in (9,1,H,W) and shape_out (20,1,H,W). H must be divisible by 64, because the latent is H/4 and the linear-attention patches 16/8/4/2 must divide each level. Both 256 and 512 qualify.
2. Write a dataset branch in `train.py`, which only knows sevir/meteo/hko. Scale mm/h to [0,1] to match the sigmoid output; eval clamps to [0,1].
3. Memory. `compute_loss` runs the backbone twice (the `_losses_` re-forward) and encodes about 116 / decodes about 69 frames per step. My estimate for 9→20 is ≈3.9 GiB per sample at 128², ≈16 at 256² and ≈63 at 512² (fp32). A sanity check fits: batch 4 at 128² on a 24 GB 3090. Consequences:
   - 128²: batch 2 plus micro_batch 2 should fit.
   - 256²: needs bf16 autocast, removal of the duplicate forward, gradient checkpointing and batch 1. Alternatively use Strategy A/B with a frozen pretrained VAE and translator.
   - 512² training is not feasible on 12 GB. Inference at 512² is fine.
4. Time. Expect about 2–3× the 3090 numbers on a 3060 [EST from FP32 TFLOPS 12.7 vs 35.6]. That is about 100–140 h for 200k steps at 128², so use fewer steps or the cloud L4 (decision D-16).
5. Inference. A 10-member ensemble over 1,779 test events at 512² ≈ 1779 × 10 × 2.41 s ≈ 12 h on a 3090 [EST], and more on a 3060.

---------------------------------------------------------------------------------------------------

## Q6. DGMR importance sampling [P]

Source: https://arxiv.org/abs/2104.00954 v1, Supplement A.1 and Supplementary Table 1.

> "Saturated values are computed from rain rates as x^sat_{n,c} = 1 − exp(−x_{n,c}/s), where s is a saturation constant and x_{n,c} is set to zero for masked grid cells. These are averaged, scaled and clipped to give an acceptance probability
> q_n = min( 1, q_min + (m/C) Σ_c x^sat_{n,c} ),  (6)
> where q_min is the minimum probability of inclusion and m is a multiplier controlling the overall inclusion rate." (C = T × h × w grid cells of the crop)

Supplementary Table 1:

| | s | m | q_min | T | h = w | spatial offset | random offset |
|---|---|---|---|---|---|---|---|
| Train (UK / US) | 1.0 | 0.1 | 2×10⁻⁴ | 24 (UK) / 20 (US) | 256 | 32 | yes |
| Validation | 1.0 | 2.2 (UK) / 0.2 (US) | 5×10⁻³ | | 256 | 256 | |
| Test | 10 (UK) / 30 (US) | 1.0 (UK) / 0.2 (US) | 2×10⁻⁵ (UK) / 2.5×10⁻⁴ (US) | | 512 | 64 | |

For training the paper also says:
> "...we first consider all the crops with a vertical and horizontal offsets multiple of 32. If one of those examples x_n is accepted with probability q_n ... we add uniform random offsets between 0 and 32 grid cells ... its inclusion probability is effectively q_n/32²."

> "We also explored using importance sampling weights at training time ... no significant advantage ... we did not use important weights at training time."

The resulting training set has about 1.5 million crops. Rain rates are capped at 128 mm/h, and sequences missing any frame are removed.

DGMR evaluation uses importance-weighted sums, Σ q⁻¹ S(x).

---------------------------------------------------------------------------------------------------

## Implications for our implementation [EST unless marked]

1. **NowcastNet-FT.** Implement exactly:
   - J_evo = Σ_t [L_wdis(bili) + L_wdis(nearest + s)] + 0.01·J_motion, with Sobel and √w.
   - J_gen = 6·BCE_adv + 20·L_wdis(maxpool5/2 of obs, mean of 4 pooled members).
   - Discriminator as in ED Fig. 1c, conditioned on the 9 past frames, with spectral norm.
   - Decoupled gradients; evolution LR = 0.1 × generative LR; Adam, 256² crops, mm/h capped at 128. The paper's batch is 16; on a 3060 use gradient accumulation.
   - The paper gives no absolute fine-tuning LR. Start from 3e-5 (generative) and 3e-6 (evolution).
2. **Evaluation script.** Fix one pooled-CSI definition and state it. Recommended: max pool, k ∈ {4,16}, stride = k (CasCast/PreDiff/DiffCast), with counts accumulated over the test set and per member for ensembles (not on the ensemble mean). Optionally add stride k/4 (DGMR/STLDM) as a sensitivity check. Do not copy pooled numbers across papers.
3. **Importance sampling of training crops.** Use DGMR's formula with s = 1 and q_min = 2e-4. Raise m above 0.1, or use NowcastNet-style weighted sampling, because Nha Be has far less data than DGMR's.
4. **SimVP-v2 baseline.** OpenSTL gSTA code (Apache-2.0, cite it), MSE loss, one-shot 9→20 translator (STLDM-style), N_S=4, hid_S 32–64, hid_T 256, N_T 8, Adam/AdamW with lr 1e-3 to 5e-3, cosine, 256² crops, bf16. Note that OpenSTL's own SEVIR config is IncepU (v1), not gSTA.
5. **Spectral loss for model B.** w·L1 + small-weight FAL or PCPSD. Implement FACL as published only as an ablation (sigmoid output, [0,1] scaling, α = 0.1, cosine LR). FCL = 1 − cosine similarity in pixel space.
6. **STLDM.**
   - Pin commit 49b2348.
   - Train at 128² (5→20 → 9→20 config) or 256² with bf16 and a de-duplicated forward.
   - Budget roughly 100+ h on the 3060 for 200k steps at 128², or use the L4.
   - Report 10-member ensembles and inference ≈ 2.4 s per member at 512² (3090).
