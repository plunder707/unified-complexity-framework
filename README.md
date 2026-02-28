# Unified Complexity Framework (UCF) v2

**A model-agnostic measure of sample complexity for curriculum learning.**

Each data sample gets assigned a complex number Φ(x) whose **magnitude |Φ|** quantifies how informationally complex that sample is, and whose **phase arg(Φ)** identifies *what kind* of complexity it has. Sort your training set by |Φ| and you have a principled curriculum.

> **Author:** Andrew Scott Gracey — Independent Researcher
> **Paper:** *Unified Complexity Framework: A Cross-Domain Approach to Data Complexity and Curriculum Learning* — [arXiv link coming]
> **License:** AGPL-3.0. Commercial licensing: bigpunk2@gmail.com

---

## The formula

$$\Phi(x) = w_N \cdot N \cdot e^{i\theta_N} \;+\; w_A \cdot A \cdot e^{i\theta_A} \;+\; w_f \cdot D_f \cdot e^{i\theta_f} \;+\; \varepsilon$$

Three domain-adaptive components, assembled as a **vector sum in the complex plane**:

| Component | Measures | Domain-specific measure |
|-----------|----------|------------------------|
| **N** (global signal) | How large / intense is this sample? | IQR-scaled norm (tabular, time series) · standard norm (images, text) |
| **A** (local density) | How typical is this sample? | `exp(−d)` where d = PCA-projected distance from dataset center |
| **D_f** (multiscale) | What self-similar structure does it have? | Participation ratio (tabular) · Hurst exponent (time series) · Box-counting dim (images) · Lempel-Ziv compression (text) |
| **ε** (uncertainty) | Do the three components agree? | Coefficient of variation across [N, A, D_f] |

**Why complex numbers?** Two samples can have identical |Φ| but different phases — they are equally complex, but for structurally different reasons. A financial time series and an ECG signal may have the same complexity magnitude but completely different phase signatures, reflecting different underlying structure. Treating them identically loses information that a good curriculum can exploit.

**Why a vector sum?** In the first version, N was a real scalar addition, so it always pushed Φ rightward regardless of its character. Now each component contributes at its own angle, and the components can reinforce or partially cancel depending on whether the sample is complex in consistent or contradictory ways.

---

## Quickstart

```bash
pip install -r requirements.txt
python3 smoke_test.py
```

Expected output (all 6 tests should pass with checks):

```
========================================================
UCF v2 — Smoke Test
========================================================

[1] Tabular domain  (6 numeric features)
  ✓  outlier |Φ| > near-mean |Φ|
       low-complexity |Φ| = 1.8691   high-complexity |Φ| = 2.7086
       components:  N=3.655  A=0.026  D_f=0.955  ε=0.996

[2] Time series domain  (140 timesteps)
  ✓  trending signal |Φ| > stationary noise |Φ|
       low-complexity |Φ| = 1.3954   high-complexity |Φ| = 2.5841
       Hurst: stationary=0.539  trending=0.959

[3] Images domain  (28×28 pixels)
  ✓  noise image |Φ| > blank image |Φ|
       low-complexity |Φ| = 1.1512   high-complexity |Φ| = 1.2923

[4] Text domain  (TF-IDF + raw text, Lempel-Ziv compression)
       simple   |Φ|=0.8233  compression=0.049
       simple   |Φ|=0.8239  compression=0.053
       complex  |Φ|=0.9437  compression=0.158
       complex  |Φ|=1.2126  compression=0.152
  ✓  complex text |Φ| > repetitive text |Φ|

[5] sort_by_complexity  (tabular, easy→hard and hard→easy)
  ✓  easy→hard: first |Φ|=0.028  last |Φ|=1.665  (ascending)
       hard→easy: first |Φ|=1.665  last |Φ|=0.028  (descending)

[6] fit_weights  (learn optimal component weights from outcomes)
  ✓  N=6.163  A=0.731  fractal=0.000

========================================================
All 6 tests passed ✓
UCF v2 is working correctly across all 4 domains.
========================================================
```

---

## Usage

### Tabular data

```python
import numpy as np
import ucf_v2 as ucf

X_train = np.load("my_features.npy")   # shape (n_samples, n_features)

engine = ucf.UCFv2(config=ucf.UCFConfig(domain="tabular"))
engine.fit(X_train)

# Sort training set for curriculum learning
indices, results = engine.sort_by_complexity(X_train, strategy="easy_to_hard")
X_curriculum = X_train[indices]
```

### Time series

```python
engine = ucf.UCFv2(config=ucf.UCFConfig(domain="time_series"))
engine.fit(X_train)   # X_train shape: (n_samples, n_timesteps)

# Inspect per-sample complexity
for i in range(len(X_train)):
    r = engine.compute(X_train[i])
    print(f"sample {i}: |Φ|={r.magnitude:.3f}  Hurst={r.components['hurst']:.3f}")
```

### Images (greyscale or RGB, any size)

```python
engine = ucf.UCFv2(config=ucf.UCFConfig(domain="images"))
engine.fit(X_train.reshape(n, -1))

r = engine.compute(img_28x28)        # 2D array or flat 784-vector
print(r.magnitude, r.phase)
```

### Text (recommended: TF-IDF + raw strings)

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vect = TfidfVectorizer(max_features=200)
X_tfidf = vect.fit_transform(texts_train).toarray()

engine = ucf.UCFv2(config=ucf.UCFConfig(domain="text", use_raw_text=True))
engine.fit(X_tfidf, texts=texts_train)

# Sort: hard-to-easy is best for text (information-dense docs first)
indices, _ = engine.sort_by_complexity(
    X_tfidf, texts=texts_train, strategy="hard_to_easy"
)
```

### Learn optimal weights from your own experiment outcomes

```python
# accuracy_improvements: shape (n_samples,) — how much each sample helped training
weights = engine.fit_weights(X_train, accuracy_improvements)
print(weights)   # {'N': 0.82, 'A': 1.41, 'fractal': 0.77}
```

---

## Domain-specific measures (what changed in v2)

UCF v1 used rotation-dependent gradient direction for images and raw embedding geometry for text. Both had fundamental flaws:

| Domain | v1 measure | Problem | v2 measure | Why it works |
|--------|-----------|---------|------------|-------------|
| **Images** | Circular mean of gradient directions | Rotation-dependent — rotating an image 45° changed its phase arbitrarily | 2D DCT energy fraction (low vs high frequencies) | Rotation-invariant; directly captures spatial frequency complexity |
| **Text** | Embedding effective rank | Depends on which embedding model you use | zlib compression ratio | Model-agnostic; grounded in Lempel-Ziv theorem (converges to entropy rate) |
| **Time series** | Raw signal statistics | No long-range structure | Hurst exponent via R/S analysis | Captures multi-scale memory structure; H > 0.5 = persistent, H < 0.5 = mean-reverting |
| **Tabular** | Raw norm | No dataset context | Participation ratio (PR) | PR = (Σλ)²/Σλ² — measures effective dimensionality via eigenvalues |

---

## What this is and isn't

**UCF measures intrinsic data complexity.** It is domain-agnostic (same formula, different D_f measures) and model-agnostic (no neural network required).

**UCF is not a guarantee of curriculum improvement.** Whether sorting by |Φ| improves training depends on the model architecture and training regime. The benefit is strongest with:
- Larger models that can exploit curriculum structure
- Tasks where the model operates in a "medium difficulty" zone
- Training designs that don't re-expose all data identically each epoch

**Domain-specific ordering heuristics** from the original 62-dataset study (v1):
- Tabular: `easy_to_hard` (typical samples first, outliers last)
- Time series: `easy_to_hard` (structured signals before chaotic ones)
- Text: `hard_to_easy` (information-dense documents provide richer signal early)
- Images: `easy_to_hard` weakly preferred; `phase_ascending` for fine-grained control

These are empirical heuristics, not guarantees.

---

## UCFResult fields

```python
r = engine.compute(x)

r.magnitude    # |Φ| — total complexity scalar
r.phase        # arg(Φ) — complexity character (radians)
r.epsilon      # ε — uncertainty / component disagreement
r.N_vec        # complex vector contribution from N component
r.A_vec        # complex vector contribution from A component
r.F_vec        # complex vector contribution from D_f component
r.components   # dict with all intermediate values:
               # N, theta_N, A, theta_A, D_f, theta_f,
               # hurst (time series), box_dim (images),
               # intrinsic_dim (tabular), compression (text/raw)
```

---

## UCFConfig parameters

```python
ucf.UCFConfig(
    domain             = "tabular",  # tabular | time_series | images | text
    weights            = {"N": 1.0, "A": 1.0, "fractal": 1.0},  # component weights
    use_raw_text       = False,      # True: use zlib compression; False: embedding geometry
    hurst_min_length   = 20,         # min timesteps for reliable Hurst estimation
    box_count_scales   = 15,         # number of box sizes for image box-counting (5–30)
    dct_low_freq_fraction = 0.1,     # fraction of DCT grid treated as "low frequency"
)
```

---

## Requirements

- Python 3.9+
- numpy, scipy, scikit-learn, matplotlib (see `requirements.txt`)
- No GPU needed. No external data downloads.

---

## Citation

```bibtex
@misc{gracey2026ucf,
  title   = {Unified Complexity Framework: A Cross-Domain Approach to
             Data Complexity and Curriculum Learning},
  author  = {Gracey, Andrew Scott},
  year    = {2026},
  note    = {Independent research. arXiv preprint [link TBD]},
  url     = {https://github.com/AndrewGracey/unified-complexity-framework}
}
```

## License

AGPL-3.0. Free for open-source use. Commercial licensing: bigpunk2@gmail.com
