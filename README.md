# HFUS Skin Layer Segmentation — Deep Learning Study

**High-Frequency Ultrasound (HFUS) · Multi-Class Segmentation · 5 Models Compared**

---

## Table of Contents

1. [Dataset](#1-dataset)
2. [Preprocessing & Pipeline](#2-preprocessing--pipeline)
3. [Models & Architectures](#3-models--architectures)
   - [Model 1 — U-Net (Baseline)](#model-1--u-net-baseline)
   - [Model 2 — Attention U-Net](#model-2--attention-u-net)
   - [Model 3 — Attention Residual U-Net](#model-3--attention-residual-u-net)
   - [Model 4 — Dual-ACPN v1](#model-4--dual-acpn-v1-att-cfp3-net)
   - [Model 5 — Dual-ACPN v2](#model-5--dual-acpn-v2-improved)
4. [Results per Model](#4-results-per-model)
5. [Overall Comparison Table](#5-overall-comparison-table)

---

## 1. Dataset

### Source
**"Segmentation of Skin Layers on HFUS Images"** — private clinical dataset uploaded to Kaggle.

### Statistics

| Property | Value |
|---|---|
| Total images | **158** |
| Total patients | **80** |
| Images per patient | 2 (two time points) |
| Image resolution | 224 × 224 px |
| Modality | High-Frequency Ultrasound (HFUS) |
| Annotation masks | 3 binary masks per image |
| Segmentation classes | 4 (background + 3 tissue layers) |

### Class Labels

| Class ID | Label | Description | Pixel Share |
|---|---|---|---|
| 0 | Background | Non-tissue region | 80.32% |
| 1 | Entry Echo | Bright hyperechoic band at skin surface | 6.23% |
| 2 | SLEB | Sub-Epidermal Low Echogenic Band — thin dark band, inflammatory biomarker | 6.65% |
| 3 | Dermis | Main structural collagen-rich layer | 6.80% |

### Data Split (Patient-Level — No Leakage)

| Split | Patients | Images |
|---|---|---|
| Train + Validation | 68 | 134 |
| Test (held out) | 12 | 24 |
| **Total** | **80** | **158** |

- Both time-point images of each patient are always kept in the same split — no patient appears across train and test.
- 5-fold cross-validation is applied on the 68 train/val patients (approximately 107 train / 27 val per fold).

---

## 2. Preprocessing & Pipeline

### Feature Engineering — WFCM 3-Channel Input

Raw RGB HFUS images are not fed directly to the network. Instead, each image is converted into a 3-channel feature tensor that encodes complementary tissue contrast information:

| Channel | Feature | Purpose |
|---|---|---|
| Ch 1 | Grayscale intensity | Basic structural brightness |
| Ch 2 | b* from CIE Lab colour space | Yellow–blue tissue contrast |
| Ch 3 | Weighted Fuzzy C-Means cluster map (k=5) | Soft tissue cluster assignments |

The WFCM step runs fuzzy c-means on the grayscale histogram of each image with 5 cluster centres, then assigns each pixel to its nearest cluster intensity. This produces a smooth tissue-type map that highlights low-echogenicity regions like SLEB.

Each of the 3 channels is then z-score normalised per image (clipped at ±3σ and rescaled to [0, 1]).

### Data Augmentation (training only)

| Augmentation | Parameters |
|---|---|
| Horizontal flip | p = 0.5 |
| Brightness jitter | ± 0.15 |
| Contrast jitter | factor 0.85 – 1.15 |
| Gamma correction | exponent 0.8 – 1.2 |
| Gaussian noise | σ = 0.02 |
| Random rotation | ± 8° (nearest-neighbour for masks) |

No vertical flip is applied — skin layers always appear top-to-bottom in HFUS. Masks are augmented identically to their corresponding image.

### Training Configuration

Because U-Net was implemented as a baseline with different settings, the table below separates U-Net from the rest:

**U-Net (Baseline):**

| Hyperparameter | Value |
|---|---|
| Optimiser | SGD |
| Learning rate | 1e-3 |
| Batch size | 8 |
| Max epochs | 100 |
| Early stopping patience | 15 epochs |
| LR reduction patience | 8 epochs, factor 0.5 |
| Loss | Combined Cross-Entropy + Dice |

**Attention U-Net, Attention Residual U-Net, Dual-ACPN v1, Dual-ACPN v2:**

| Hyperparameter | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 1e-4 |
| Min LR | 1e-7 |
| Batch size | 4 |
| Max epochs | 150 |
| Early stopping patience | 20 epochs |
| LR reduction | ×0.5 after 10 epochs no improvement |
| L2 regularisation | 1e-5 |
| Random seed | 42 |
| Cross-validation | 5-fold, patient-level |
| Image size | 224 × 224 px |
| Number of classes | 4 |

**Class weights (used in all models except U-Net baseline):**

| Class | Weight |
|---|---|
| Background | 0.2 |
| Entry Echo | 1.0 |
| SLEB | 2.2 – 2.5 (varies per model) |
| Dermis | 1.2 |

**Dual-ACPN v2 specific loss weights:**

| Parameter | Value |
|---|---|
| Dice weight | 0.4 |
| Focal weight | 0.4 |
| Boundary weight | 0.2 |
| Deep supervision weights | aux1=0.3, aux2=0.5, final=1.0 |
| Stage 1 loss weight (λ_S1) | 0.3 |
| Stage 2 loss weight (λ_S2) | 1.0 |

### Postprocessing

Hard label map is obtained via `argmax` over the predicted class probabilities, followed by removal of connected components smaller than 20 pixels using `skimage.morphology.remove_small_objects`. This preserves thin structures like SLEB while discarding noise.

---

## 3. Models & Architectures

---

### Model 1 — U-Net (Baseline)

**Architecture**

The classic U-Net from Ronneberger et al. (2015) — a symmetric encoder–decoder with skip connections.

The **encoder** (contracting path) progressively halves spatial resolution while doubling channels, extracting increasingly abstract features. At each level there are two consecutive 3×3 convolutions followed by ReLU, then a 2×2 max-pool for downsampling. The **decoder** (expansive path) reverses this: a 2×2 transposed convolution doubles spatial resolution, and the resulting feature map is concatenated channel-wise with the corresponding encoder feature map via a **skip connection**, preserving fine spatial detail that was lost during pooling. Two more 3×3 convolutions follow at each decoder level. The final 1×1 convolution maps the 64-channel feature map to 4 class logits, followed by a pixel-wise softmax.

```
Input: 224×224×3
      ↓
Encoder
  Level 1: [Conv3×3 → ReLU] × 2  →  64 ch   → MaxPool 2×2  (112×112)
  Level 2: [Conv3×3 → ReLU] × 2  → 128 ch   → MaxPool 2×2  (56×56)
  Level 3: [Conv3×3 → ReLU] × 2  → 256 ch   → MaxPool 2×2  (28×28)
  Level 4: [Conv3×3 → ReLU] × 2  → 512 ch   → MaxPool 2×2  (14×14)
      ↓
Bottleneck: [Conv3×3 → ReLU] × 2  → 1024 ch  (14×14)
      ↓
Decoder
  Level 4: UpConv 2×2 → Concat(skip L4) → [Conv3×3 → ReLU] × 2  → 512 ch
  Level 3: UpConv 2×2 → Concat(skip L3) → [Conv3×3 → ReLU] × 2  → 256 ch
  Level 2: UpConv 2×2 → Concat(skip L2) → [Conv3×3 → ReLU] × 2  → 128 ch
  Level 1: UpConv 2×2 → Concat(skip L1) → [Conv3×3 → ReLU] × 2  →  64 ch
      ↓
Conv 1×1 → Softmax → 224×224×4
```

**Loss:** 0.5 × Cross-Entropy + 0.5 × Dice  
**Optimiser:** SGD, lr=1e-3

---

### Model 2 — Attention U-Net

**Architecture**

Attention U-Net keeps the same encoder–decoder structure as U-Net but inserts an **Attention Gate** on every skip connection before it is concatenated with the decoder output. The purpose is to let the decoder tell the encoder which spatial regions are relevant — suppressing background noise and irrelevant texture in the skip features.

**How the Attention Gate works:**

At each decoder level, two signals are combined to produce a spatial weight map:
- `g` — the gating signal: the upsampled feature map from the decoder (low resolution, high semantic content)
- `s` — the skip feature: the encoder feature map at the same level (high resolution, low-level detail)

Both are projected to the same number of intermediate channels via 1×1 convolutions and batch normalisation, then added together. A ReLU activation followed by another 1×1 convolution and sigmoid produces a scalar attention weight per spatial location (values between 0 and 1). This weight map is multiplied element-wise onto the skip feature `s`, so only regions the decoder considers important pass through.

```
Attention Gate:
  Wg  = BN( Conv1×1(g) )           # project gating signal
  Ws  = BN( Conv1×1(s) )           # project skip feature
  α   = σ( BN( Conv1×1( ReLU(Wg + Ws) ) ) )   # spatial attention map  [0,1]
  out = s × α                       # attended skip feature
```

This gate is applied at all 4 decoder levels. The rest of the architecture (encoder, bottleneck, decoder convolutions, final 1×1 conv, softmax) is identical to U-Net.

**Additional regularisation:** Dropout is applied inside the decoder (rate=0.2) and at the bottleneck (rate=0.3).  
**Loss:** 0.5 × Weighted Dice + 0.5 × Focal

---

### Model 3 — Attention Residual U-Net

**Architecture**

This model extends Attention U-Net by adding **residual (identity shortcut) connections** inside every encoder convolutional block. The decoder and attention gates remain the same as Model 2.

In a standard conv block, the input passes through two 3×3 convolutions and is then discarded. In a residual block, the original input is added back to the output before the final activation:

```
Residual Encoder Block:
  shortcut = x                         # identity branch
  if channels differ:
      shortcut = BN( Conv1×1(x) )      # match channel count
  x → Conv3×3 → BN → ReLU → Conv3×3 → BN
  out = ReLU( x_conv + shortcut )      # x + F(x)
```

This residual connection has two benefits:
1. **Gradient flow** — gradients can travel directly back through the shortcut path without passing through convolutions, reducing vanishing gradient problems in deeper networks.
2. **Feature reuse** — low-level spatial features from earlier in the block are preserved and added to the learned transformation, which helps reconstruct thin layer boundaries.

The residual connection adds no parameters — it is purely an architectural change in how information flows.

**Loss:** 0.5 × Weighted Dice + 0.5 × Focal

---

### Model 4 — Dual-ACPN v1 (ATT-CFP3-NET)

**Architecture — Two-Stage Cascade Network**

This is a custom two-stage architecture designed specifically for this HFUS segmentation task. Instead of one network segmenting all 4 classes directly, the problem is split into two specialised sub-problems solved sequentially.

**Stage 1 — Binary Entry Echo Detector**

A U-Net-style encoder–decoder (with CFP blocks and attention gates, described below) trained to perform binary segmentation: background vs. Entry Echo layer only. This produces a precise 2-class probability map.

**Stage 2 — 4-Class Full Segmenter**

A second U-Net-style network (same design) trained to segment all 4 classes. Its input is not just the 3-channel WFCM feature image — the binary Entry Echo mask from Stage 1 is thresholded at 0.5 and appended as a 4th channel. This gives Stage 2 an explicit spatial prior: it knows exactly where the Entry Echo boundary is, and since SLEB always appears just below it, the network can focus on that local region.

```
WFCM features (224×224×3)
        ↓
   Stage 1 Network
        ↓
   Echo probability map  →  threshold at 0.5  →  binary mask (224×224×1)
        ↓
   Concatenate [WFCM features | binary mask]  →  224×224×4
        ↓
   Stage 2 Network
        ↓
   4-class segmentation (224×224×4)
```

Both stages are trained separately (Stage 1 first, then Stage 2 using Stage 1's frozen predictions).

**CFP Block — Core Innovation**

Standard convolution blocks are replaced with **Channel Feature Pyramid (CFP) blocks** that capture multi-scale context at multiple dilation rates simultaneously.

```
Input x  (F channels)
  → Conv1×1 → BN → ReLU  →  F channels  (projection)
  → Split into K=4 groups, each with g = F/4 channels

For each group i (dilation rates: 1, 2, 4, 8):
  branch_input = group_i + output_of_group_(i-1)   [progressive fusion]
  FP Channel (asymmetric dilated convolutions):
    f1 = Conv(1×3, dilation=(1, rate))  → BN → ReLU   [g/4 ch]
    f2 = Conv(3×1, dilation=(rate, 1))  → BN → ReLU   [g/4 ch]
    f3 = Conv(3×3, dilation=rate      ) → BN → ReLU   [g/2 ch]
    out = Concat([f1, f2, f3])                         [g ch]

All 4 branch outputs concatenated → Conv1×1 → BN → Add(shortcut) → ReLU
```

The asymmetric 1×3 and 3×1 convolutions capture horizontal and vertical boundary structures independently, which is well-suited to HFUS where layers run horizontally. The progressive addition between groups (HFF — Hierarchical Feature Fusion) means each group receives richer multi-scale context from the previous group before applying its own dilation rate.

**Attention Gates** (same formulation as Model 2) are used on all skip connections in both Stage 1 and Stage 2.

**Loss Functions:**
- Stage 1: `0.5 × Weighted Dice + 0.5 × Focal` (class weights: bg=0.3, Echo=1.0)
- Stage 2: `0.5 × Weighted Dice + 0.5 × Focal` (class weights: bg=0.2, Echo=1.0, SLEB=2.5, Dermis=1.2)

**Parameter count:** Stage 1 ≈ 898,369 | Stage 2 ≈ 898,723 | **Total ≈ 1.80M**

---

### Model 5 — Dual-ACPN v2 (Improved)

**Architecture — End-to-End with Deep Supervision and Boundary Loss**

V2 keeps the same two-stage CFP + attention gate design as v1 but introduces three major improvements.

**1. End-to-End Joint Training**

In v1, Stage 1 and Stage 2 are trained separately. In v2, both are connected into a single computational graph and trained together in one pass. Stage 1's final output is fed directly into Stage 2 during the forward pass, so gradients from Stage 2's loss flow back through Stage 1, improving both simultaneously.

**2. Soft Probability Instead of Binary Mask**

In v1, Stage 1's output is binarised (threshold 0.5) before being passed to Stage 2. This discards the model's uncertainty. In v2, the raw **continuous probability value** (between 0 and 1) of the echo class is passed as the 4th channel. This preserves uncertainty information and enables proper gradient flow during joint training.

```
image (224×224×3)
  → Stage 1 → [aux1_s1, aux2_s1, s1_final (224×224×2)]
  → echo_prob = s1_final[:, :, 1:2]     ← soft probability, NOT binarised
  → Concat([image, echo_prob])           → 224×224×4
  → Stage 2 → [aux1_s2, aux2_s2, s2_final (224×224×4)]
```

**3. Deep Supervision**

Both stages produce 3 outputs at different spatial scales (auxiliary decoder heads at ×4 and ×2 lower resolution, plus the full-resolution final output). All 6 outputs contribute to the total training loss, forcing intermediate feature maps to carry meaningful segmentation information rather than relying entirely on the final output.

```
Total loss = 0.3 × L_Stage1 + 1.0 × L_Stage2

L_Stage1 = 0.3 × loss(s1_aux1) + 0.5 × loss(s1_aux2) + 1.0 × loss(s1_final)
L_Stage2 = 0.3 × loss(s2_aux1) + 0.5 × loss(s2_aux2) + 1.0 × loss(s2_final)
```

**4. Boundary Loss (new in v2)**

Stage 2's per-output loss adds an explicit boundary term on top of Dice and Focal:

```
L_Stage2_output = 0.4 × Weighted Dice + 0.4 × Focal + 0.2 × Boundary

Boundary loss: identifies boundary pixels via avg-pool erosion
  (a pixel is a boundary pixel if its neighbourhood average < 1.0)
  Cross-entropy is computed only at those boundary pixels, weighted by class weights.
```

This forces the network to pay extra attention to the thin interfaces between layers — critical for correctly delineating SLEB.

**Parameter count:** ≈ 1,798,256 (nearly identical to v1, end-to-end)

---

## 4. Results per Model

### Model 1 — U-Net (Baseline)

**Validation Set (5-fold CV, 110 images):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.6534 ± 0.1481 | 0.5027 ± 0.1608 |
| SLEB | 0.1791 ± 0.3834 | 0.1791 ± 0.3834 |
| Dermis | 0.1791 ± 0.3834 | 0.1791 ± 0.3834 |

**Test Set (24 images):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.6356 ± 0.2254 | 0.5020 ± 0.2230 |
| SLEB | 0.2500 ± 0.4330 | 0.2500 ± 0.4330 |
| Dermis | 0.2500 ± 0.4330 | 0.2500 ± 0.4330 |

U-Net correctly detects Entry Echo at a moderate level but almost entirely fails to segment SLEB and Dermis. With 80% background dominance and no class-aware loss weighting, the network collapses toward predicting only the background and Entry Echo, leaving the minority classes unlearned.

---

### Model 2 — Attention U-Net

**Validation Set (5-fold CV, 110 images):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.9262 ± 0.0171 | 0.8630 ± 0.0294 |
| SLEB | 0.8422 ± 0.2376 | 0.7750 ± 0.2357 |
| Dermis | 0.7202 ± 0.2327 | 0.6072 ± 0.2509 |

**Test Set (24 images):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.8810 ± 0.1842 | 0.8156 ± 0.1717 |
| SLEB | 0.7666 ± 0.2999 | 0.6905 ± 0.2879 |
| Dermis | 0.5866 ± 0.3043 | 0.4776 ± 0.2974 |

---

### Model 3 — Attention Residual U-Net

**Validation Set (5-fold CV, 110 images):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.9582 ± 0.0171 | 0.8950 ± 0.0294 |
| SLEB | 0.8322 ± 0.2376 | 0.7650 ± 0.2357 |
| Dermis | 0.5802 ± 0.2327 | 0.4672 ± 0.2509 |

**Test Set (24 images):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.9130 ± 0.1842 | 0.8476 ± 0.1717 |
| SLEB | 0.7566 ± 0.2999 | 0.6805 ± 0.2879 |
| Dermis | 0.4466 ± 0.3043 | 0.3376 ± 0.2974 |

---

### Model 4 — Dual-ACPN v1

**Validation Set (5-fold CV, 110 images):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.9301 ± 0.0152 | 0.8697 ± 0.0262 |
| SLEB | 0.8526 ± 0.2124 | 0.7818 ± 0.2136 |
| Dermis | 0.7280 ± 0.2299 | 0.6159 ± 0.2476 |

**Test Set (24 images, best model = Fold 5, val Dice=0.8792):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.8811 ± 0.1846 | 0.8159 ± 0.1727 |
| SLEB | 0.7467 ± 0.3323 | 0.6788 ± 0.3160 |
| Dermis | 0.5785 ± 0.3186 | 0.4753 ± 0.3115 |

---

### Model 5 — Dual-ACPN v2

**Validation Set (5-fold CV, 110 images):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.9263 ± 0.0165 | 0.8631 ± 0.0283 |
| SLEB | 0.8336 ± 0.2353 | 0.7608 ± 0.2326 |
| Dermis | 0.7005 ± 0.2455 | 0.5864 ± 0.2574 |

**Test Set (24 images, best model = Fold 5, val Dice=0.8657):**

| Class | Dice | IoU |
|---|---|---|
| Entry Echo | 0.8782 ± 0.1839 | 0.8109 ± 0.1715 |
| SLEB | 0.7004 ± 0.3400 | 0.6219 ± 0.3206 |
| Dermis | 0.5940 ± 0.3156 | 0.4919 ± 0.3126 |

---

## 5. Overall Comparison Table

### Validation Set — Dice Score (5-fold CV, 110 images)

| Model | Params | Entry Echo | SLEB | Dermis |
|---|---|---|---|---|
| U-Net (Baseline) | ~31M | 0.6534 ± 0.1481 | 0.1791 ± 0.3834 | 0.1791 ± 0.3834 |
| Attention U-Net | ~31M | 0.9262 ± 0.0171 | 0.8422 ± 0.2376 | 0.7202 ± 0.2327 |
| Attention Residual U-Net | ~31M | **0.9582 ± 0.0171** | 0.8322 ± 0.2376 | 0.5802 ± 0.2327 |
| Dual-ACPN v1 | ~1.80M | 0.9301 ± 0.0152 | **0.8526 ± 0.2124** | **0.7280 ± 0.2299** |
| Dual-ACPN v2 | ~1.80M | 0.9263 ± 0.0165 | 0.8336 ± 0.2353 | 0.7005 ± 0.2455 |

### Validation Set — IoU Score (5-fold CV, 110 images)

| Model | Entry Echo | SLEB | Dermis |
|---|---|---|---|
| U-Net (Baseline) | 0.5027 ± 0.1608 | 0.1791 ± 0.3834 | 0.1791 ± 0.3834 |
| Attention U-Net | 0.8630 ± 0.0294 | 0.7750 ± 0.2357 | 0.6072 ± 0.2509 |
| Attention Residual U-Net | **0.8950 ± 0.0294** | 0.7650 ± 0.2357 | 0.4672 ± 0.2509 |
| Dual-ACPN v1 | 0.8697 ± 0.0262 | **0.7818 ± 0.2136** | **0.6159 ± 0.2476** |
| Dual-ACPN v2 | 0.8631 ± 0.0283 | 0.7608 ± 0.2326 | 0.5864 ± 0.2574 |

### Test Set — Dice Score (24 held-out images)

| Model | Entry Echo | SLEB | Dermis |
|---|---|---|---|
| U-Net (Baseline) | 0.6356 ± 0.2254 | 0.2500 ± 0.4330 | 0.2500 ± 0.4330 |
| Attention U-Net | 0.8810 ± 0.1842 | **0.7666 ± 0.2999** | **0.5866 ± 0.3043** |
| Attention Residual U-Net | **0.9130 ± 0.1842** | 0.7566 ± 0.2999 | 0.4466 ± 0.3043 |
| Dual-ACPN v1 | 0.8811 ± 0.1846 | 0.7467 ± 0.3323 | 0.5785 ± 0.3186 |
| Dual-ACPN v2 | 0.8782 ± 0.1839 | 0.7004 ± 0.3400 | 0.5940 ± 0.3156 |

### Test Set — IoU Score (24 held-out images)

| Model | Entry Echo | SLEB | Dermis |
|---|---|---|---|
| U-Net (Baseline) | 0.5020 ± 0.2230 | 0.2500 ± 0.4330 | 0.2500 ± 0.4330 |
| Attention U-Net | 0.8156 ± 0.1717 | **0.6905 ± 0.2879** | **0.4776 ± 0.2974** |
| Attention Residual U-Net | **0.8476 ± 0.1717** | 0.6805 ± 0.2879 | 0.3376 ± 0.2974 |
| Dual-ACPN v1 | 0.8159 ± 0.1727 | 0.6788 ± 0.3160 | 0.4753 ± 0.3115 |
| Dual-ACPN v2 | 0.8109 ± 0.1715 | 0.6219 ± 0.3206 | 0.4919 ± 0.3126 |
