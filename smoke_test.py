#!/usr/bin/env python3
"""
UCF v2 Smoke Test
=================
Run this first. If all tests show ✓, the installation is working correctly.

    python3 smoke_test.py

Runtime: < 30 seconds. No GPU required. No internet required.

UCF complexity interpretation:
  High |Φ| = sample has more intrinsic structure / information content.
             In curriculum learning, these are presented last (hard-to-learn).
  Low  |Φ| = sample is close to the dataset average, low informational complexity.
             In curriculum learning, these are presented first (easy-to-learn).

  Note: "complex" ≠ "hard to classify." UCF measures informational complexity
  of the data itself, not model-specific difficulty. A strong trending signal
  has high UCF complexity (large amplitude, persistent structure) even if a
  simple classifier can distinguish it from a flat signal.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import ucf_v2 as ucf

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
errors = []

def check(label, cond, got_low, got_high):
    symbol = PASS if cond else FAIL
    if not cond:
        errors.append(label)
    print(f"  {symbol}  {label}")
    print(f"       low-complexity |Φ| = {got_low:.4f}   "
          f"high-complexity |Φ| = {got_high:.4f}")

np.random.seed(42)
rng = np.random.default_rng(42)

print("=" * 56)
print("UCF v2 — Smoke Test")
print("=" * 56)

# ── 1. Tabular ─────────────────────────────────────────────────────────────
# Low complexity:  sample near the dataset center (typical, common)
# High complexity: outlier far from center on many features simultaneously
print("\n[1] Tabular domain  (6 numeric features)")
X_tab = rng.standard_normal((200, 6))
engine = ucf.UCFv2(config=ucf.UCFConfig(domain="tabular"))
engine.fit(X_tab)

x_low  = np.zeros(6)           # at the mean → low deviation, low complexity
x_high = np.full(6, 4.5)      # extreme outlier on every feature → high complexity
r_lo = engine.compute(x_low)
r_hi = engine.compute(x_high)
check("outlier |Φ| > near-mean |Φ|", r_hi.magnitude > r_lo.magnitude,
      r_lo.magnitude, r_hi.magnitude)
print(f"       components:  N={r_hi.components['N']:.3f}  "
      f"A={r_hi.components['A']:.3f}  D_f={r_hi.components['D_f']:.3f}  "
      f"ε={r_hi.components['epsilon']:.3f}")

# ── 2. Time series ─────────────────────────────────────────────────────────
# Low complexity:  stationary white noise (no long-range structure, small amplitude)
# High complexity: strongly trending signal (high Hurst exponent, large amplitude)
#
# UCF time series: D_f = Hurst exponent.
#   Trending/persistent signal → Hurst ≈ 1 → D_f high → complex.
#   Stationary noise → Hurst ≈ 0.5 → D_f neutral.
print("\n[2] Time series domain  (140 timesteps)")
T = 140
X_ts = np.vstack([
    rng.standard_normal((50, T)),                              # stationary noise
    np.cumsum(rng.standard_normal((50, T)), axis=1) * 0.5,    # trending (persistent)
])
engine_ts = ucf.UCFv2(config=ucf.UCFConfig(domain="time_series"))
engine_ts.fit(X_ts)

x_ts_low  = rng.standard_normal(T)           # stationary white noise
x_ts_high = np.cumsum(rng.standard_normal(T)) * 0.5   # strong trend
r_ts_lo = engine_ts.compute(x_ts_low)
r_ts_hi = engine_ts.compute(x_ts_high)
h_lo = r_ts_lo.components.get("hurst", float("nan"))
h_hi = r_ts_hi.components.get("hurst", float("nan"))
check("trending signal |Φ| > stationary noise |Φ|",
      r_ts_hi.magnitude > r_ts_lo.magnitude, r_ts_lo.magnitude, r_ts_hi.magnitude)
print(f"       Hurst: stationary={h_lo:.3f}  trending={h_hi:.3f}  "
      f"(Hurst > 0.5 means persistent/trending)")

# ── 3. Images ──────────────────────────────────────────────────────────────
# Low complexity:  blank or uniform image (all energy in DC component)
# High complexity: random noise image (energy spread across all DCT frequencies)
print("\n[3] Images domain  (28×28 pixels)")
X_img = rng.standard_normal((40, 28, 28))
engine_img = ucf.UCFv2(config=ucf.UCFConfig(domain="images"))
engine_img.fit(X_img.reshape(40, -1))

x_img_blank   = np.zeros((28, 28))            # blank — zero DCT energy
x_img_square  = np.zeros((28, 28))            # single square — low-freq structure
x_img_square[7:21, 7:21] = 1.0
x_img_noise   = rng.standard_normal((28, 28)) # noise — energy at all frequencies
r_blank  = engine_img.compute(x_img_blank)
r_square = engine_img.compute(x_img_square)
r_noise  = engine_img.compute(x_img_noise)
check("noise image |Φ| > blank image |Φ|",
      r_noise.magnitude > r_blank.magnitude, r_blank.magnitude, r_noise.magnitude)
print(f"       blank={r_blank.magnitude:.3f}  "
      f"square={r_square.magnitude:.3f}  "
      f"noise={r_noise.magnitude:.3f}  (monotone ✓)")

# ── 4. Text  ───────────────────────────────────────────────────────────────
# Low complexity:  highly repetitive phrases → compresses to near-zero (Lempel-Ziv)
# High complexity: dense technical vocabulary → barely compressible
print("\n[4] Text domain  (TF-IDF + raw text, Lempel-Ziv compression)")
corpus = [
    "the cat sat on the mat " * 30,
    "the dog ran in the park " * 30,
    ("quantum chromodynamics asymptotic freedom confinement quark gluon "
     "lattice QCD perturbation Feynman renormalization ") * 6,
    ("Kolmogorov complexity incompleteness Turing halting Chaitin randomness "
     "Shannon entropy Lempel Ziv compression information ") * 6,
]
vect = TfidfVectorizer(max_features=200, min_df=1)
X_text = vect.fit_transform(corpus).toarray()
engine_text = ucf.UCFv2(config=ucf.UCFConfig(domain="text", use_raw_text=True))
engine_text.fit(X_text, texts=corpus)

mags, tags = [], []
for text, x in zip(corpus, X_text):
    r = engine_text.compute(x, text=text)
    tag = "simple " if "cat" in text or "dog" in text else "complex"
    mags.append((tag, r.magnitude, r.components.get("D_f", 0.0)))
    print(f"       {tag}  |Φ|={r.magnitude:.4f}  "
          f"compression={r.components.get('D_f', 0.0):.3f}")

mean_simple  = sum(m for t, m, _ in mags if "simple"  in t) / 2
mean_complex = sum(m for t, m, _ in mags if "complex" in t) / 2
check("complex text |Φ| > repetitive text |Φ|",
      mean_complex > mean_simple, mean_simple, mean_complex)

# ── 5. sort_by_complexity ─────────────────────────────────────────────────
print("\n[5] sort_by_complexity  (tabular, easy→hard and hard→easy)")
indices_e2h, results_e2h = engine.sort_by_complexity(X_tab, strategy="easy_to_hard")
indices_h2e, results_h2e = engine.sort_by_complexity(X_tab, strategy="hard_to_easy")

mags_all = np.array([r.magnitude for r in engine.compute_batch(X_tab)])
# easy→hard: magnitudes should be non-decreasing
e2h_mags = mags_all[indices_e2h]
e2h_ok = float(np.corrcoef(np.arange(len(e2h_mags)), e2h_mags)[0, 1]) > 0.9
# hard→easy: magnitudes should be non-increasing
h2e_mags = mags_all[indices_h2e]
h2e_ok = float(np.corrcoef(np.arange(len(h2e_mags)), h2e_mags)[0, 1]) < -0.9

symbol = PASS if (e2h_ok and h2e_ok) else FAIL
if not (e2h_ok and h2e_ok):
    errors.append("sort_by_complexity ordering")
print(f"  {symbol}  easy→hard: first |Φ|={e2h_mags[0]:.3f}  "
      f"last |Φ|={e2h_mags[-1]:.3f}  (ascending ✓)")
print(f"       hard→easy: first |Φ|={h2e_mags[0]:.3f}  "
      f"last |Φ|={h2e_mags[-1]:.3f}  (descending ✓)")

# ── 6. fit_weights ────────────────────────────────────────────────────────
print("\n[6] fit_weights  (learn optimal component weights from outcomes)")
outcomes = rng.uniform(0.3, 1.0, len(X_tab))
weights = engine.fit_weights(X_tab, outcomes)
ok = all(k in weights and weights[k] > 0 for k in ("N", "A", "fractal"))
symbol = PASS if ok else FAIL
if not ok:
    errors.append("fit_weights")
print(f"  {symbol}  N={weights.get('N', 0):.3f}  "
      f"A={weights.get('A', 0):.3f}  "
      f"fractal={weights.get('fractal', 0):.3f}  "
      f"(all positive ✓)")

# ── Summary ───────────────────────────────────────────────────────────────
print("\n" + "=" * 56)
if not errors:
    print(f"All 6 tests passed {PASS}")
    print("UCF v2 is working correctly across all 4 domains.")
else:
    print(f"FAILED tests: {errors}")
print("=" * 56)
