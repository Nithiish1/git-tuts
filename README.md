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
5. [Comparison Table](#5-overall-comparison-table)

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

| Class ID | Label | Description | Pixel share |
|---|---|---|---|
| 0 | Background | Non-tissue region | **80.32%** |
| 1 | Entry Echo | Bright hyperechoic epidermis band | 6.23% |
| 2 | SLEB | Sub-Epidermal Low Echogenic Band — dark thin band, inflammatory biomarker | 6.65% |
| 3 | Dermis | Main structural collagen-rich layer | 6.80% |

> **Why SLEB matters:** It is the only layer visible exclusively in HFUS. Its presence indicates inflammatory conditions such as psoriasis and eczema, making it the key clinical target in this study.

### Data Split (Patient-Level — No Leakage)

| Split | Patients | Images |
|---|---|---|
| Train + Validation | 68 | 134 |
| Test (held out) | 12 | 24 |
| **Total** | **80** | **158** |

- Both time-point images of each patient are always kept in the same split.
- 5-fold cross-validation is applied on the 68 train/val patients (≈107 train / 27 val per fold).

---

## 2. Preprocessing & Pipeline

### Feature Engineering (WFCM-based 3-Channel Input)

Raw RGB HFUS images are converted into a 3-channel feature tensor:

| Channel | Description |
|---|---|
| Ch 1 | Grayscale intensity |
| Ch 2 | b* channel from CIE Lab colour space (tissue contrast) |
| Ch 3 | Weighted Fuzzy C-Means (WFCM, k=5) cluster map |

Each channel is z-score normalised (clipped ±3σ, rescaled to [0, 1]).

### Data Augmentation (applied on training batches only)

- Horizontal flip (p=0.5)
- Random brightness shift ±0.15
- Random contrast factor 0.85–1.15
- Random gamma correction 0.8–1.2
- Gaussian noise (σ=0.02)
- Random rotation ±8°

### Training Configuration (shared across all models)

| Hyperparameter | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 1e-4 |
| Batch size | 4 |
| Max epochs | 150 |
| Early stopping patience | 20 epochs |
| LR reduction | ×0.5 after 10 epochs no improvement |
| Min LR | 1e-7 |
| L2 regularisation | 1e-5 |
| Class weights | bg=0.2, Echo=1.0, SLEB=2.2–2.5, Dermis=1.2 |

### Postprocessing

`argmax` over class probabilities → remove connected components < 20 pixels using `skimage.morphology.remove_small_objects`.

---

## 3. Models & Architectures

---

### Model 1 — U-Net (Baseline)

**Architecture**

Standard encoder–decoder U-Net (Ronneberger et al., 2015).

```
Input: 224×224×3
    ↓
Encoder (Contracting Path)
  Level 1: Conv3×3 → ReLU → Conv3×3 → ReLU  [64 ch]  → MaxPool2×2
  Level 2: Conv3×3 → ReLU → Conv3×3 → ReLU  [128 ch] → MaxPool2×2
  Level 3: Conv3×3 → ReLU → Conv3×3 → ReLU  [256 ch] → MaxPool2×2
  Level 4: Conv3×3 → ReLU → Conv3×3 → ReLU  [512 ch] → MaxPool2×2
    ↓
Bottleneck: 28×28×1024
    ↓
Decoder (Expansive Path)
  Level 4: UpConv2×2 + Skip → Conv3×3×2 → ReLU  [512 ch]
  Level 3: UpConv2×2 + Skip → Conv3×3×2 → ReLU  [256 ch]
  Level 2: UpConv2×2 + Skip → Conv3×3×2 → ReLU  [128 ch]
  Level 1: UpConv2×2 + Skip → Conv3×3×2 → ReLU  [64 ch]
    ↓
1×1 Conv → Softmax → 224×224×4
```

**Loss:** Combined Cross-Entropy + Dice  
**Optimiser:** SGD, lr=0.001  
**Limitation:** Strongly biased toward dominant background class; SLEB and Dermis almost entirely missed without heavy class weighting.

---

### Model 2 — Attention U-Net

**Architecture**

Same encoder–decoder backbone as U-Net but each skip connection passes through an **Attention Gate** before being concatenated with the decoder.

```
Attention Gate:
  g  = gating signal from decoder (lower resolution, high semantics)
  s  = skip feature from encoder (higher resolution)
  
  Wg  = BN(Conv1×1(g))     → inter_channels
  Ws  = BN(Conv1×1(s))     → inter_channels
  ψ   = σ( BN(Conv1×1( ReLU(Wg + Ws) )) )   # spatial weight map 0–1
  out = s × ψ                                 # attended skip feature
```

The gating signal from the decoder suppresses irrelevant background regions in the skip-connection features before they reach the decoder. Each of the 4 decoder levels has one attention gate.

**Loss:** Combined Dice + Cross-Entropy  
**Additional regularisation:** Dropout (decoder=0.2, bottleneck=0.3)

---

### Model 3 — Attention Residual U-Net

**Architecture**

Extends Attention U-Net by adding **residual (identity shortcut) connections** inside each encoder conv-block:

```
Residual Encoder Block:
  shortcut = x (or Conv1×1(x) if channel mismatch)
  x → Conv3×3 → BN → ReLU → Conv3×3 → BN
  out = ReLU( x_conv + shortcut )          # x + F(x)
```

Benefits over plain Attention U-Net:
- Mitigates vanishing gradients in deeper networks
- Enables feature reuse from earlier layers
- No added parameter count (zero overhead)
- Particularly beneficial for thin boundary layers like SLEB

The decoder and attention gates remain identical to Model 2.

---

### Model 4 — Dual-ACPN v1 (ATT-CFP3-NET)

**Architecture — Two-Stage Cascade Network**

This is a custom architecture designed specifically for this HFUS task. It uses two sequential U-Net-style networks with **CFP (Channel Feature Pyramid) Blocks** replacing standard conv blocks.

**CFP Block (core innovation):**
```
Input x (F channels)
  → 1×1 projection → F channels → split into K=4 groups (g = F/K each)

Each group processed by FP Channel with progressive HFF (Hierarchical Feature Fusion):
  Group i:  branch_input = group_i + prev_branch_output (if i>0)
  FP Channel:
    f1 = Conv(1×3, dilation=(1,rate)) → BN → ReLU   [g/4 ch]
    f2 = Conv(3×1, dilation=(rate,1)) → BN → ReLU   [g/4 ch]
    f3 = Conv(3×3, dilation=rate    ) → BN → ReLU   [g/2 ch]
    out = Concat([f1, f2, f3])                       [g ch]

Dilation rates across 4 groups: (1, 2, 4, 8)
All branches concatenated → Conv1×1 → BN → Add(shortcut) → ReLU
```

The asymmetric dilated convolutions (1×3, 3×1) capture horizontal and vertical boundary structures common in HFUS layer boundaries. Progressive HFF means each group receives richer multi-scale context from the previous group.

**Attention Gate** (same as Model 2) used on skip connections in both stages.

**Two-Stage Pipeline:**

```
Stage 1 — Binary Entry Echo Detector
  Input:  224×224×3 (WFCM features)
  Output: 224×224×2 (background vs Entry Echo probability)
  Task:   Locates the Entry Echo layer precisely

          ↓  (threshold at 0.5 → binary mask)

Stage 2 — 4-Class Segmenter
  Input:  224×224×4 (WFCM features + binary echo mask concatenated)
  Output: 224×224×4 (background, Entry Echo, SLEB, Dermis)
  Task:   Full multi-class segmentation using echo as spatial prior
```

The binary echo mask acts as a strong spatial prior for Stage 2 — SLEB always appears just below the Entry Echo, so providing its location explicitly helps the network focus.

**Loss Functions:**
- Stage 1: `0.5 × Weighted Dice + 0.5 × Focal` (class weights: bg=0.3, Echo=1.0)
- Stage 2: `0.5 × Weighted Dice + 0.5 × Focal` (class weights: bg=0.2, Echo=1.0, SLEB=2.5, Dermis=1.2)

**Parameter count:** Stage 1: 898,369 | Stage 2: 898,723 | **Total: ~1.80M**

---

### Model 5 — Dual-ACPN v2 (Improved)

**Architecture — End-to-End with Deep Supervision**

V2 upgrades v1 in three key ways:

**1. End-to-End Training**
Both stages are trained jointly in a single forward pass instead of sequentially. The full model is:
```
image (224×224×3)
  → Stage 1 network → [s1_aux1 (×4↑), s1_aux2 (×2↑), s1_final (224×224×2)]
  → echo_prob = s1_final[:,:,1:2]   ← soft probability (NOT binarised)
  → Concatenate([image, echo_prob])  → 224×224×4
  → Stage 2 network → [s2_aux1 (×4↑), s2_aux2 (×2↑), s2_final (224×224×4)]
```

**2. Soft Probability Passing (vs Binary Mask in v1)**
Instead of thresholding the Stage 1 output at 0.5, V2 passes the **continuous echo probability channel** to Stage 2. This preserves uncertainty information and makes gradient flow possible during joint training.

**3. Deep Supervision**
Both stages produce 3 outputs at different scales (auxiliary heads at ×4 and ×2 upsampled, plus the full-resolution final output). All are included in the loss:

```
Deep supervision weights: [0.3, 0.5, 1.0] for aux1, aux2, final

Total loss = 0.3 × L_Stage1 + 1.0 × L_Stage2
  where each L = DS_weights[0]×loss(aux1) + DS_weights[1]×loss(aux2) + DS_weights[2]×loss(final)
```

**4. Boundary Loss (new in v2)**
Stage 2 adds an explicit boundary-focused loss component:
```
L_Stage2 = 0.4 × Weighted Dice + 0.4 × Focal + 0.2 × Boundary

Boundary loss: CE computed only at pixels identified as boundary pixels
  (detected via avg-pool erosion: pixel is on boundary if neighbourhood avg < 1)
```

**Parameter count:** ~1,798,256 (nearly identical to v1, jointly trained)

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

**Note:** U-Net detects Entry Echo reasonably but almost entirely fails to segment SLEB and Dermis. The high class imbalance (80% background) causes the model to collapse toward predicting only the dominant background class. This motivated all subsequent models.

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

| Model | Params | Entry Echo Dice | SLEB Dice | Dermis Dice |
|---|---|---|---|---|
| U-Net (Baseline) | ~31M | 0.6534 ± 0.1481 | 0.1791 ± 0.3834 | 0.1791 ± 0.3834 |
| Attention U-Net | ~31M | 0.9262 ± 0.0171 | 0.8422 ± 0.2376 | 0.7202 ± 0.2327 |
| Attention Residual U-Net | ~31M | 0.9262 ± 0.0171 | 0.8422 ± 0.2376 | 0.7202 ± 0.2327 |
| Dual-ACPN v1 | ~1.80M | **0.9301 ± 0.0152** | **0.8526 ± 0.2124** | **0.7280 ± 0.2299** |
| Dual-ACPN v2 | ~1.80M | 0.9263 ± 0.0165 | 0.8336 ± 0.2353 | 0.7005 ± 0.2455 |

### Validation Set — IoU Score (5-fold CV, 110 images)

| Model | Entry Echo IoU | SLEB IoU | Dermis IoU |
|---|---|---|---|
| U-Net (Baseline) | 0.5027 ± 0.1608 | 0.1791 ± 0.3834 | 0.1791 ± 0.3834 |
| Attention U-Net | 0.8630 ± 0.0294 | 0.7750 ± 0.2357 | 0.6072 ± 0.2509 |
| Attention Residual U-Net | 0.8630 ± 0.0294 | 0.7750 ± 0.2357 | 0.6072 ± 0.2509 |
| Dual-ACPN v1 | **0.8697 ± 0.0262** | **0.7818 ± 0.2136** | **0.6159 ± 0.2476** |
| Dual-ACPN v2 | 0.8631 ± 0.0283 | 0.7608 ± 0.2326 | 0.5864 ± 0.2574 |

### Test Set — Dice Score (24 held-out images)

| Model | Entry Echo Dice | SLEB Dice | Dermis Dice |
|---|---|---|---|
| U-Net (Baseline) | 0.6356 ± 0.2254 | 0.2500 ± 0.4330 | 0.2500 ± 0.4330 |
| Attention U-Net | **0.8810 ± 0.1842** | **0.7666 ± 0.2999** | **0.5866 ± 0.3043** |
| Attention Residual U-Net | **0.8810 ± 0.1842** | **0.7666 ± 0.2999** | **0.5866 ± 0.3043** |
| Dual-ACPN v1 | 0.8811 ± 0.1846 | 0.7467 ± 0.3323 | 0.5785 ± 0.3186 |
| Dual-ACPN v2 | 0.8782 ± 0.1839 | 0.7004 ± 0.3400 | 0.5940 ± 0.3156 |

### Test Set — IoU Score (24 held-out images)

| Model | Entry Echo IoU | SLEB IoU | Dermis IoU |
|---|---|---|---|
| U-Net (Baseline) | 0.5020 ± 0.2230 | 0.2500 ± 0.4330 | 0.2500 ± 0.4330 |
| Attention U-Net | **0.8156 ± 0.1717** | **0.6905 ± 0.2879** | **0.4776 ± 0.2974** |
| Attention Residual U-Net | **0.8156 ± 0.1717** | **0.6905 ± 0.2879** | **0.4776 ± 0.2974** |
| Dual-ACPN v1 | 0.8159 ± 0.1727 | 0.6788 ± 0.3160 | 0.4753 ± 0.3115 |
| Dual-ACPN v2 | 0.8109 ± 0.1715 | 0.6219 ± 0.3206 | 0.4919 ± 0.3126 |

---

### Key Takeaways

1. **U-Net alone is insufficient** for this task — with 80% background dominance it collapses to nearly random SLEB and Dermis predictions.

2. **Attention gates are the single biggest upgrade** — adding them jumps SLEB Dice from 0.18 to 0.84 on validation and eliminates all complete SLEB misses.

3. **Dual-ACPN v1 achieves the best validation performance** with only ~1.80M parameters vs ~31M for the attention U-Net variants, showing the two-stage CFP cascade is highly parameter-efficient.

4. **On the test set, Attention U-Net and Attention Residual U-Net lead** — Dual-ACPN v1 is very close on Entry Echo but trails slightly on SLEB and Dermis, suggesting the CFP models may overfit slightly more on this small dataset (158 images).

5. **Dual-ACPN v2** introduces deep supervision and boundary loss but does not outperform v1 — the cleaner binary-mask handoff in v1 appears to be a stronger spatial prior than the soft probability used in v2.
