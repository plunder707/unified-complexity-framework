#!/usr/bin/env python3
"""
ucf_v2.py  —  Unified Complexity Framework, Version 2
======================================================

Andrew Scott Gracey  |  Independent Researcher  |  bigpunk2@gmail.com
Built on UCF v1 (May 2025). Architectural redesign with Claude, Feb 2026.

─────────────────────────────────────────────────────────────────────────────
THE CORE IDEA
─────────────────────────────────────────────────────────────────────────────

The Unified Complexity Framework represents the learning complexity of an
individual data sample as a *complex number*:

    Φ(x) = w_N · N · e^(iθ_N)  +  w_A · A · e^(iθ_A)  +  w_f · D_f · e^(iθ_f)  +  ε

This is a VECTOR SUM of three complex components. Each component has:
  - A MAGNITUDE  (how much of that kind of complexity)
  - A PHASE      (what direction it points in the complex plane)

The final Φ(x) is the sum of those three vectors. Its magnitude |Φ| is the
total complexity. Its phase arg(Φ) is the *character* of that complexity —
what kind of hard the sample is.

Why complex numbers? Because scalar complexity measures collapse everything
into a single number and lose structural information. Two samples can have
identical complexity magnitude but completely different phase — they are
equally hard to learn from, but for structurally different reasons. Treating
them identically loses information that a good curriculum can exploit.

─────────────────────────────────────────────────────────────────────────────
THE THREE COMPONENTS
─────────────────────────────────────────────────────────────────────────────

N — Global Signal Component
    "How large / intense is this sample overall?"
    Magnitude: IQR-scaled robust norm of the sample relative to the dataset.
    Phase θ_N: What TYPE of global structure does it have?
      Tabular:     Weighted feature scale diversity + distribution skewness
      Time series: Spectral centroid — where is the frequency energy concentrated?
      Images:      DCT energy fraction — how much energy is in high vs. low freqs?
      Text:        Semantic entropy — how uniformly is embedding activation spread?

A — Local Density Component
    "How typical is this sample relative to the dataset distribution?"
    Magnitude: Exponential decay A = exp(-d), where d = normalized distance
               from the reference mean. Common samples → A near 1.
               Outliers → A near 0.
    Phase θ_A: WHICH DIRECTION does the sample deviate from the center?
               Computed by projecting the deviation vector onto the first
               two PCA directions of the reference data → 2D angle.
               Two outliers with opposite phases are "unusual in opposite ways."

D_f — Fractal / Multiscale Component
    "What is the self-similar, multiscale structure of this sample?"
    This is the component most different from v1. Each domain uses a
    measure that captures structure ACROSS SCALES, not just locally:
      Time series: Hurst exponent H via R/S analysis.
                   H > 0.5 = persistent (trending), H = 0.5 = random walk,
                   H < 0.5 = anti-persistent (mean-reverting).
      Images:      Box-counting dimension of Sobel edge map.
                   D_box ≈ 1 = simple smooth edges, D_box ≈ 2 = fractal texture.
      Tabular:     Participation ratio = (Σλ)² / Σλ² / n_features.
                   Measures effective dimensionality as fraction of feature space.
      Text (raw):  Compression ratio via zlib.
                   Highly compressible = simple/repetitive, barely compresses = complex.
      Text (emb.): Effective rank of embedding activation distribution.

ε — Uncertainty Scalar
    Coefficient of variation across [N, A, D_f]. High ε means the three
    measures disagree about how complex this sample is. Low ε = confident.

─────────────────────────────────────────────────────────────────────────────
KEY IMPROVEMENTS OVER UCF v1
─────────────────────────────────────────────────────────────────────────────

1. VECTOR SUM FORMULA (not scalar addition)
   v1 formula: Φ = N + A·e^(iθ) + ε
   Problem: N and ε were scalar additions. All complexity pointed in the
   same direction in the complex plane. The phase came only from A·e^(iθ).

   v2 formula: Φ = w_N·N·e^(iθ_N) + w_A·A·e^(iθ_A) + w_f·D_f·e^(iθ_f)
   All three components are complex vectors with independent phases.
   When N and D_f point in opposite directions, they partially cancel —
   meaning the sample is complex in one sense but simple in another.
   That nuance is preserved in the final Φ.

2. ROTATION-INVARIANT IMAGE PHASE (DCT spectral energy, not gradient direction)
   v1 problem: Used circular mean of gradient directions as the base angle.
   Rotating an image 45° gave a completely different phase value. That is a
   fundamental flaw — structural complexity shouldn't depend on orientation.
   v2 fix: DCT energy distribution. Measures where frequency energy lives
   (low vs. high spatial frequencies). This is the same transform JPEG uses
   internally. It's rotation-invariant and physically meaningful.

3. HURST EXPONENT FOR TIME SERIES FRACTAL STRUCTURE
   v1's θ used ACF decay rate, spectral entropy, and ACF periodicity peaks.
   Those are good short-range measures, but miss long-range memory structure.
   A pink noise process (H ≈ 0.9) can have fast short-lag ACF decay but
   enormous long-range persistence. v2 adds the Hurst exponent via R/S
   analysis as the dedicated fractal component, capturing this structure.

4. COMPRESSION RATIO FOR TEXT (Kolmogorov complexity proxy, model-agnostic)
   v1 problem: Measured geometric properties of the embedding vector.
   Those properties depend on the embedding MODEL, not the text itself.
   A BERT and a sentence-transformer embedding of the same text look totally
   different geometrically. You were measuring the model, not the text.
   v2 fix: zlib compression ratio measures the text itself. Model-agnostic,
   theoretically grounded (Shannon/LZ complexity connection), empirically valid.

5. LEARNABLE WEIGHTS (validated, not hand-tuned)
   v1 weights: 0.4, 0.35, 0.25, etc. — empirically discovered by trying things.
   v2: fit_weights() optimizes weights to maximize Spearman correlation between
   UCF complexity ordering and actual learning outcomes. Reviewers can no longer
   ask "why those specific numbers?" The answer is: because the data says so.

─────────────────────────────────────────────────────────────────────────────
QUICK START
─────────────────────────────────────────────────────────────────────────────

    # Time series curriculum ordering
    ucf = UCFv2(domain='time_series')
    ucf.fit(X_train)
    indices, results = ucf.sort_by_complexity(X_train, strategy='easy_to_hard')
    X_train_ordered = X_train[indices]

    # Text with raw strings (recommended)
    config = UCFConfig(domain='text', use_raw_text=True)
    ucf = UCFv2(config=config)
    ucf.fit(X_embeddings, texts=raw_strings)
    indices, results = ucf.sort_by_complexity(X_embeddings, texts=raw_strings,
                                              strategy='hard_to_easy')

    # Learn optimal weights from experiment outcomes
    weights = ucf.fit_weights(X, accuracy_improvements)
    print(weights)  # {'N': 0.82, 'A': 1.41, 'fractal': 0.77}
"""

from __future__ import annotations

import math
import zlib
import warnings
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any

import numpy as np
import scipy.stats
from scipy import signal
from scipy.ndimage import sobel
from scipy.stats import iqr
from scipy.fft import dct as scipy_dct

warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION DATACLASS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class UCFConfig:
    """
    Configuration for UCFv2. All parameters are optional — defaults work well.

    Parameters
    ----------
    domain : str
        The data domain. One of:
        'tabular'     — Fixed-length feature vectors (iris, wine, cancer, etc.)
        'time_series' — Sequential temporal data (ECG, stock prices, sensor data)
        'images'      — 2D visual data (greyscale or RGB, any size)
        'text'        — Natural language (raw strings OR embedding vectors)

    weights : dict
        Relative weights for the three complex components.
        Keys: 'N' (global signal), 'A' (local density), 'fractal' (multiscale).
        Default: equal weights {'N': 1.0, 'A': 1.0, 'fractal': 1.0}.
        Only the RATIOS matter — they are normalized internally.
        Use fit_weights() to learn optimal weights from real curriculum outcomes.

    use_raw_text : bool
        domain='text' only. If True, expects raw string input alongside embeddings
        and uses compression ratio + type-token ratio for more accurate complexity.
        If False, uses only embedding geometry (effective rank, semantic entropy).
        Raw text mode is strongly preferred when text is available.

    hurst_min_length : int
        Minimum time series length to attempt Hurst estimation. Series shorter
        than this default to H=0.5 (random walk — no information to estimate from).
        Default: 20. Using R/S analysis below ~20 points gives unreliable results.

    box_count_scales : int
        Number of box sizes used in image edge-map box-counting dimension.
        More scales → more accurate but slower. Default: 15.
        Range [5, 30] is practical. Below 5 is unreliable.

    dct_low_freq_fraction : float
        What fraction of the 2D DCT coefficient grid is considered "low frequency."
        The top-left dct_low_freq_fraction × dct_low_freq_fraction corner of the
        DCT output is the low-frequency region. Default: 0.1 (top 10% per axis).
        Larger values → more of the spectrum counted as "simple."
    """
    domain: str = 'tabular'
    weights: Dict[str, float] = field(
        default_factory=lambda: {'N': 1.0, 'A': 1.0, 'fractal': 1.0}
    )
    use_raw_text: bool = False
    hurst_min_length: int = 20
    box_count_scales: int = 15
    dct_low_freq_fraction: float = 0.1


# ═══════════════════════════════════════════════════════════════════════════════
# RESULT DATACLASS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class UCFResult:
    """
    The complete output of a UCFv2 complexity computation for one sample.

    The top-level fields are the primary outputs.
    The component vectors show the structural breakdown.
    The `components` dict has all intermediate values for analysis/debugging.

    Attributes
    ----------
    phi : complex
        The complete UCF number Φ(x) = N_vec + A_vec + F_vec.
        Use this for advanced analysis. Magnitude = complexity, phase = character.

    magnitude : float
        |Φ(x)| — Total complexity score. Use this to sort/order samples.
        Higher = more complex = show later in a curriculum (easy_to_hard).

    phase : float
        arg(Φ(x)) in radians, range [-π, π].
        The "character" of the complexity — what kind of hard this sample is.
        Samples with similar phase but different magnitude are hard in the same
        WAY but to different DEGREES. Phase-based sorting (sort by θ instead of
        |Φ|) groups structurally similar samples together.

    N_vec : complex
        The global signal component: w_N × N × e^(iθ_N).

    A_vec : complex
        The local density component: w_A × A × e^(iθ_A).

    F_vec : complex
        The fractal/multiscale component: w_f × D_f × e^(iθ_f).

    epsilon : float
        Uncertainty estimate. Coefficient of variation of [N, A, D_f].
        epsilon near 0: all three measures agree → confident estimate.
        epsilon near 1: measures disagree wildly → treat result with caution.

    components : dict
        All intermediate computed values. Keys include:
          'N'              — baseline signal magnitude (float)
          'theta_N'        — global structure phase (radians)
          'A'              — local density magnitude (float)
          'theta_A'        — deviation direction phase (radians)
          'D_f'            — fractal magnitude (float, in [0,1])
          'theta_f'        — fractal character phase (radians)
          'epsilon'        — uncertainty scalar
          'hurst'          — Hurst exponent (time_series domain only)
          'box_dim'        — box-counting dimension (images domain only)
          'intrinsic_dim'  — participation ratio (tabular domain only)
          'compression'    — zlib ratio (text domain, raw mode only)
          'effective_rank' — embedding effective rank (text, embedding mode only)
    """
    phi: complex
    magnitude: float
    phase: float
    N_vec: complex
    A_vec: complex
    F_vec: complex
    epsilon: float
    components: Dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════════
# HURST ESTIMATOR
# ═══════════════════════════════════════════════════════════════════════════════

class HurstEstimator:
    """
    Estimates the Hurst exponent of a time series using Rescaled Range (R/S) analysis.

    THE HURST EXPONENT (H)
    ───────────────────────
    H quantifies the long-range memory structure of a time series. Unlike
    autocorrelation (which only sees short-range dependence) and spectral
    entropy (which sees frequency content), H captures whether the process
    has self-similar structure across ALL time scales simultaneously.

        H = 0.5  →  Random walk (Brownian motion). No memory at any scale.
                     Future increments are independent of all past increments.
                     Example: ideal random noise, fair coin flip sequence.

        H > 0.5  →  Persistent process. Trends tend to continue.
                     High values are likely followed by high values.
                     The closer to 1.0, the longer-range the dependence.
                     Example: financial returns (H ≈ 0.55–0.70), Nile river levels.

        H < 0.5  →  Anti-persistent process. Trends tend to reverse.
                     Overshoots are systematically corrected.
                     Example: healthy heart rate variability (H ≈ 0.40–0.45).

    WHY THIS MATTERS FOR COMPLEXITY
    ─────────────────────────────────
    The Hurst exponent captures structure that v1's θ_time_series missed.
    ACF decay rate sees structure at short lags. Spectral entropy sees
    which frequency bands have power. But neither sees long-range memory.

    A classic example: pink noise (1/f noise) has H ≈ 0.9. It can appear
    completely random at short lags (the ACF decays fast) but has massive
    long-range persistence. A model needs to "remember" a very long history
    to predict it well. That's a fundamentally different kind of complexity
    than white noise (H = 0.5), and H is the measure that distinguishes them.

    PHASE MAPPING IN UCFv2
    ───────────────────────
    H maps to θ_f = (1 - H) × π:
        H = 1.0  →  θ_f = 0       (perfectly ordered, persistent — points right)
        H = 0.75 →  θ_f = π/4     (moderately persistent — points upper-right)
        H = 0.5  →  θ_f = π/2     (random walk — points straight up)
        H = 0.25 →  θ_f = 3π/4    (moderately anti-persistent — points upper-left)
        H = 0.0  →  θ_f = π       (maximally anti-persistent — points left)

    This means the fractal vector F_vec points at different angles for
    different types of time series structure. When combined with the N and A
    vectors in the final sum, the resulting Φ(x) reflects the full structural
    character of the sample.

    R/S ANALYSIS ALGORITHM
    ───────────────────────
    Harold Edwin Hurst discovered this method studying Nile river flood records
    in the 1940s and 1950s. The algorithm:

    1. Choose a set of window sizes n₁ < n₂ < ... < n_k (log-spaced)
    2. For each window size n:
         For each non-overlapping window of length n:
           a. Compute the mean of the window
           b. Compute the cumulative deviation from the mean
           c. R = max(cumulative_deviation) - min(cumulative_deviation)
           d. S = standard deviation of the window
           e. Record RS = R / S (rescaled range)
         Average RS across all windows of this size → E[RS(n)]
    3. For random processes: E[RS(n)] ∝ n^H
       Therefore: log(E[RS(n)]) = H × log(n) + constant
    4. H = slope of the log-log regression

    LIMITATIONS
    ────────────
    - Requires at least ~20 points for a barely-reliable estimate
    - Below 50 points, treat with caution (wide confidence intervals)
    - Can be biased upward for AR processes with strong short-range correlation
    - Does not distinguish fractal from multifractal — use DFA for that
    """

    def __init__(self, min_length: int = 20, n_scales: int = 10):
        """
        Parameters
        ----------
        min_length : int
            Minimum series length before attempting estimation.
            Below this, returns 0.5 (random walk default).
        n_scales : int
            Number of log-spaced window sizes used in the regression.
            More scales → more points in the log-log regression → more accurate.
        """
        self.min_length = min_length
        self.n_scales = n_scales

    def estimate(self, series: np.ndarray) -> float:
        """
        Estimate the Hurst exponent of a 1D time series.

        Parameters
        ----------
        series : np.ndarray
            1D array of time series values. Will be flattened if multidimensional.

        Returns
        -------
        float
            Hurst exponent in [0.0, 1.0].
            Returns 0.5 (random walk default) if estimation is not possible.
            Returns 1.0 if the series is constant (maximally predictable).
        """
        series = np.asarray(series, dtype=float).ravel()

        if len(series) < self.min_length:
            # Too short — assume random walk, no information to estimate from
            return 0.5

        if np.std(series) < 1e-9:
            # Constant series — perfectly ordered, H → 1
            return 1.0

        n = len(series)
        n_min = max(8, n // 8)
        n_max = n // 2

        if n_min >= n_max:
            return 0.5

        # Log-spaced window sizes from n_min to n_max
        sizes = np.unique(
            np.logspace(
                np.log10(n_min), np.log10(n_max), self.n_scales
            ).astype(int)
        )

        rs_means = []
        valid_sizes = []

        for size in sizes:
            rs_values_this_scale = []

            # Non-overlapping windows of this size
            for start in range(0, n - size + 1, size):
                window = series[start: start + size]
                mean_w = np.mean(window)

                # Cumulative deviation from the mean
                cumulative_dev = np.cumsum(window - mean_w)

                # Rescaled range: (max - min of cumulative) / std
                R = np.max(cumulative_dev) - np.min(cumulative_dev)
                S = np.std(window, ddof=1)

                if S > 1e-12:
                    rs_values_this_scale.append(R / S)

            if len(rs_values_this_scale) >= 1:
                rs_means.append(np.mean(rs_values_this_scale))
                valid_sizes.append(size)

        if len(valid_sizes) < 3:
            # Not enough scales for reliable regression
            return 0.5

        try:
            log_n = np.log(np.array(valid_sizes, dtype=float))
            log_rs = np.log(np.array(rs_means, dtype=float))
            slope, _, _, _, _ = scipy.stats.linregress(log_n, log_rs)
            # Clip to valid theoretical range for Hurst exponent
            return float(np.clip(slope, 0.0, 1.0))
        except Exception:
            return 0.5


# ═══════════════════════════════════════════════════════════════════════════════
# FRACTAL COMPONENT (per-sample, domain-adaptive)
# ═══════════════════════════════════════════════════════════════════════════════

class FractalComponent:
    """
    Computes the per-sample fractal/multiscale component D_f and phase θ_f.

    This is the component most significantly different from UCF v1. In v1,
    fractal analysis was only applied at the DATASET level (measuring the
    fractal dimension of the cloud of Φ values in the complex plane). In v2,
    every individual sample gets its own fractal measurement.

    DOMAIN → MEASURE → RATIONALE
    ──────────────────────────────

    TIME SERIES → Hurst Exponent (R/S analysis)
        D_f = H  (already in [0, 1])
        θ_f = (1 - H) × π
        Why: Captures long-range memory structure across all time scales.
             ACF + spectral entropy (used in v1 θ) only see short-range and
             frequency content. The Hurst exponent sees the full fractal picture.

    IMAGES → Box-Counting Dimension of Sobel Edge Map
        D_f = (D_box - 1.0), normalizing D_box from [1,2] to [0,1]
        θ_f = D_f × π
        Why: Edge maps reveal how self-similar the image structure is across
             spatial scales. A smooth image has near-linear edges (D ≈ 1).
             Complex texture has space-filling, fractal edges (D ≈ 2).
             Sobel + box-counting at multiple scales captures this.

    TABULAR → Participation Ratio (effective dimensionality)
        D_f = PR / n_features,  where PR = (Σλ_i)² / Σ(λ_i²),  λ_i = eigenvalues
        θ_f = D_f × π
        Why: Participation ratio measures how many principal dimensions carry
             meaningful variance. Low PR → data on a low-dim manifold (structured,
             simple to generalize from). High PR → data fills the full feature
             space (complex, noisy, needs more data to learn patterns from).

    TEXT (raw) → Compression Ratio via zlib
        D_f = len(zlib.compress(text)) / len(text.encode())
        θ_f = D_f × π
        Why: The LZ/Shannon connection. By the Lempel-Ziv theorem, the
             compression ratio of a string converges to its entropy rate.
             Simple, repetitive text compresses to nearly nothing. Dense,
             varied, information-rich text barely compresses. This measure
             is completely MODEL-AGNOSTIC — it measures the text itself,
             not the embedding model that was used to represent it.

    TEXT (embedding only) → Effective Rank
        D_f = exp(H(|x̃|)) / dim,  where x̃ = x / ‖x‖, H = entropy
        θ_f = D_f × π
        Why: Effective rank measures how many "semantic dimensions" are
             simultaneously active. A focused, simple concept activates few
             dimensions. A complex, multi-faceted concept spreads activation
             across many. Best embedding-based proxy for semantic complexity.

    THE PHASE θ_f MAPPING
    ──────────────────────
    For all domains: simple/ordered structure → θ_f near 0 (points right)
                     complex/space-filling structure → θ_f near π (points left)

    This consistent mapping means the fractal vector F_vec always points in
    a direction that is interpretable: rightward contributions are "structured,"
    leftward contributions are "complex." The final Φ(x) direction reflects
    the balance of structured vs. complex contributions from all three vectors.
    """

    def __init__(self, config: UCFConfig, hurst: HurstEstimator):
        """
        Parameters
        ----------
        config : UCFConfig
            Shared configuration (domain, box_count_scales, use_raw_text, etc.)
        hurst : HurstEstimator
            Pre-instantiated estimator. Passed in to avoid re-creating it on
            every sample — the Hurst estimator has no state, so one instance
            can safely be shared.
        """
        self.config = config
        self.hurst = hurst

    def compute(
        self,
        x: np.ndarray,
        text: Optional[str] = None,
        reference_cov: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        """
        Compute fractal magnitude D_f and phase θ_f for a single sample.

        Parameters
        ----------
        x : np.ndarray
            The data sample (shape flexible — handled per domain).
        text : str, optional
            Raw text string. Used only when domain='text' and use_raw_text=True.
        reference_cov : np.ndarray, optional
            Covariance matrix of the reference dataset (precomputed in fit()).
            Passed in here to avoid recomputing it on every tabular sample.

        Returns
        -------
        D_f : float
            Fractal magnitude in [0.0, 1.0].
        theta_f : float
            Fractal phase in [0.0, π].
        details : dict
            Intermediate values: {'hurst', 'box_dim', 'intrinsic_dim',
            'compression', 'effective_rank'} — whichever is applicable.
        """
        domain = self.config.domain
        details: Dict[str, float] = {}

        if domain == 'time_series':
            return self._time_series(x, details)
        elif domain == 'images':
            return self._images(x, details)
        elif domain == 'tabular':
            return self._tabular(x, reference_cov, details)
        elif domain == 'text':
            return self._text(x, text, details)
        else:
            details['note'] = f'unknown domain "{domain}", using neutral defaults'
            return 0.5, math.pi / 2.0, details

    # ──────────────────────────────────────────────────────────────────────────
    # TIME SERIES: Hurst exponent
    # ──────────────────────────────────────────────────────────────────────────

    def _time_series(
        self, x: np.ndarray, details: dict
    ) -> Tuple[float, float, dict]:
        """
        Fractal component for time series via Hurst exponent.

        The Hurst exponent H IS the fractal magnitude (already in [0,1]):
            D_f   = H
            θ_f   = (1 - H) × π

        Phase interpretation:
          H = 1.0  → θ_f = 0    → F_vec points right (maximally ordered, persistent)
          H = 0.5  → θ_f = π/2  → F_vec points up    (random walk, neutral)
          H = 0.0  → θ_f = π    → F_vec points left  (anti-persistent, complex)

        The elegance: a single measure (H) simultaneously gives us the magnitude
        of multiscale structure AND its directional character in the complex plane.
        """
        series = np.asarray(x, dtype=float).ravel()
        H = self.hurst.estimate(series)
        details['hurst'] = H

        D_f = float(H)
        theta_f = (1.0 - H) * math.pi
        return D_f, theta_f, details

    # ──────────────────────────────────────────────────────────────────────────
    # IMAGES: Box-counting dimension of edge map
    # ──────────────────────────────────────────────────────────────────────────

    def _images(
        self, x: np.ndarray, details: dict
    ) -> Tuple[float, float, dict]:
        """
        Fractal component for images via box-counting dimension of Sobel edge map.

        ALGORITHM:
          1. Convert input to 2D greyscale (handles 1D flat, 2D, 3D RGB, 4D batches)
          2. Apply Sobel filters in x and y → edge magnitude at every pixel
          3. Threshold to binary: pixels in the top 30% of edge magnitude = "edge"
          4. Box-counting: for each box size ε in {ε₁, ε₂, ..., ε_k}:
               Count the number of ε×ε boxes that contain at least one edge pixel
          5. Fit log(count) = D_box × log(1/ε) + c  →  slope = box-counting dim

        INTERPRETATION:
          D_box ≈ 1.0: Simple, smooth edges (straight lines, circles, basic shapes)
          D_box ≈ 1.5: Moderately complex edges (typical natural objects)
          D_box ≈ 2.0: Space-filling fractal edges (complex texture, foliage,
                        coastlines, highly detailed scenes)

        Normalized to [0, 1] by subtracting 1.0: D_f = D_box - 1.0
        θ_f = D_f × π: simple edges → 0, fractal edges → π.
        """
        img = self._to_2d_grey(x)
        if img is None:
            details['box_dim'] = 1.5
            return 0.5, math.pi / 2.0, details

        # Sobel edge detection
        sx = sobel(img, axis=0, mode='constant')
        sy = sobel(img, axis=1, mode='constant')
        edge_mag = np.hypot(sx, sy)

        # Binary edge image: top 30% of edge magnitudes
        threshold = np.percentile(edge_mag, 70)
        binary_edges = (edge_mag >= threshold)

        # Box-counting dimension
        D_box = self._box_counting_2d(binary_edges)
        details['box_dim'] = D_box

        # Normalize from [1, 2] to [0, 1]
        D_f = float(np.clip(D_box - 1.0, 0.0, 1.0))
        theta_f = D_f * math.pi
        return D_f, theta_f, details

    def _box_counting_2d(self, binary_img: np.ndarray) -> float:
        """
        Estimate box-counting fractal dimension of a binary 2D image.

        Covers the image with grids of boxes at log-spaced sizes from 2 pixels
        up to half the image's smallest dimension. For each box size, counts
        the number of boxes that contain at least one "on" pixel. The fractal
        dimension is the slope of log(count) vs. log(1/box_size).

        Returns
        -------
        float
            Box-counting dimension estimate in [1.0, 2.0].
            Returns 1.5 (neutral midpoint) on failure.
        """
        h, w = binary_img.shape
        min_dim = min(h, w)

        if min_dim < 4:
            return 1.5

        max_box = min_dim // 2
        sizes = np.unique(
            np.logspace(
                np.log10(2), np.log10(max_box), self.config.box_count_scales
            ).astype(int)
        )
        sizes = sizes[sizes >= 2]

        counts = []
        valid_sizes = []

        for s in sizes:
            count = 0
            for i in range(0, h, s):
                for j in range(0, w, s):
                    if np.any(binary_img[i:i + s, j:j + s]):
                        count += 1
            if count > 0:
                counts.append(count)
                valid_sizes.append(s)

        if len(valid_sizes) < 3:
            return 1.5

        try:
            log_s = np.log(1.0 / np.array(valid_sizes, dtype=float))
            log_c = np.log(np.array(counts, dtype=float))
            slope, _, _, _, _ = scipy.stats.linregress(log_s, log_c)
            return float(np.clip(slope, 1.0, 2.0))
        except Exception:
            return 1.5

    def _to_2d_grey(self, x: np.ndarray) -> Optional[np.ndarray]:
        """
        Convert any input array to a 2D greyscale image, or return None on failure.

        Handles:
          1D flat array  → attempts square reshape; handles MNIST (784 → 28×28)
          2D array       → returned as-is (assumed already greyscale)
          3D RGB/RGBA    → average over channel axis to get greyscale
          3D other       → use first channel
          4D batched     → use first image in batch recursively
        """
        x = np.asarray(x, dtype=float)
        if x.ndim == 2:
            return x
        if x.ndim == 3:
            if x.shape[2] in (3, 4):
                return np.mean(x[:, :, :3], axis=2)
            return x[:, :, 0]
        if x.ndim == 4:
            return self._to_2d_grey(x[0])
        if x.ndim == 1:
            sz = int(math.sqrt(len(x)))
            if sz * sz == len(x):
                return x.reshape(sz, sz)
            if len(x) == 784:
                return x.reshape(28, 28)
        return None

    # ──────────────────────────────────────────────────────────────────────────
    # TABULAR: Participation ratio (effective dimensionality)
    # ──────────────────────────────────────────────────────────────────────────

    def _tabular(
        self,
        x: np.ndarray,
        ref_cov: Optional[np.ndarray],
        details: dict,
    ) -> Tuple[float, float, dict]:
        """
        Fractal component for tabular data via participation ratio.

        THE PARTICIPATION RATIO (PR)
        ────────────────────────────
        Given eigenvalues λ₁, λ₂, ..., λ_p of the feature covariance matrix:

            PR = (Σ λ_i)²  /  Σ(λ_i²)

        This is the matrix analogue of the "effective number of states" in
        statistical physics and information theory. Intuitively:
          - If all p eigenvalues are equal (perfectly uniform variance across
            all dimensions): PR = p  (uses all dimensions equally)
          - If one eigenvalue dominates all others: PR ≈ 1  (data collapses
            onto a single dimension)

        Normalized: D_f = PR / n_features  gives a fraction in [0, 1].
          D_f near 0: data lies on a low-dimensional manifold → highly structured,
                       easy to generalize from, curriculum benefit is clear.
          D_f near 1: data fills the full feature space uniformly → complex,
                       noisy, requires more data to learn from.

        NOTE: ref_cov is computed once in fit() from the full reference dataset
        and reused for all samples. This is a dataset-level property, not
        per-sample. For tabular data, the fractal component characterizes the
        DATASET structure — how complex is the feature space this sample lives in —
        rather than the individual sample. This is the appropriate interpretation
        for tabular data where features are shared across all samples.
        """
        x_flat = np.asarray(x, dtype=float).ravel()
        n_features = len(x_flat)

        if ref_cov is None or n_features < 2:
            details['intrinsic_dim'] = 0.5
            return 0.5, math.pi / 2.0, details

        try:
            eigenvalues = np.linalg.eigvalsh(ref_cov)
            eigenvalues = eigenvalues[eigenvalues > 1e-10]

            if len(eigenvalues) == 0:
                raise ValueError("No positive eigenvalues found")

            # Participation ratio = (sum of eigenvalues)² / sum of (eigenvalue²)
            PR = float((np.sum(eigenvalues) ** 2) / np.sum(eigenvalues ** 2))
            D_f = float(np.clip(PR / n_features, 0.0, 1.0))
        except Exception:
            D_f = 0.5

        details['intrinsic_dim'] = D_f
        theta_f = D_f * math.pi
        return D_f, theta_f, details

    # ──────────────────────────────────────────────────────────────────────────
    # TEXT: Compression ratio (raw) or effective rank (embedding)
    # ──────────────────────────────────────────────────────────────────────────

    def _text(
        self,
        x: np.ndarray,
        text: Optional[str],
        details: dict,
    ) -> Tuple[float, float, dict]:
        """
        Fractal component for text. Delegates to raw-text or embedding mode.
        """
        if self.config.use_raw_text and text is not None:
            return self._text_compression(text, details)
        else:
            return self._text_effective_rank(x, details)

    def _text_compression(
        self, text: str, details: dict
    ) -> Tuple[float, float, dict]:
        """
        Compression ratio as Kolmogorov complexity proxy for raw text.

        THEORETICAL FOUNDATION
        ───────────────────────
        The Lempel-Ziv theorem (1978) states that the LZ76 complexity of a
        string converges to its entropy rate as the string grows. Since zlib
        uses LZ77 compression (the direct successor), the compression ratio
        len(compressed) / len(original) approximates the normalized entropy
        of the text. The Shannon source coding theorem then connects entropy
        to the minimum description length (Kolmogorov complexity lower bound).

        In practice:
          Simple, repetitive text (legal boilerplate, form letters, code
          templates): compression ratio ≈ 0.10–0.30
          Typical English prose: ≈ 0.35–0.50
          Technical/scientific text with varied vocabulary: ≈ 0.50–0.65
          Dense, highly varied text (poetry, complex narrative): ≈ 0.65–0.85
          Near-random or cryptographic text: ≈ 0.90–1.00

        ADVANTAGES OVER EMBEDDING GEOMETRY
        ─────────────────────────────────────
        This measure is completely MODEL-AGNOSTIC. It measures the text itself.
        A BERT embedding and a sentence-transformer embedding of the same text
        look completely different geometrically (different dimensions, different
        activation patterns). The compression ratio is identical for both,
        because it never looks at the embedding.
        """
        encoded = text.encode('utf-8', errors='replace')
        # zlib has ~10–15 byte fixed overhead; below ~50 bytes the ratio is
        # dominated by that overhead and becomes unreliable as a complexity signal.
        if len(encoded) < 50:
            details['compression'] = 0.5
            return 0.5, math.pi / 2.0, details

        compressed = zlib.compress(encoded, level=9)
        ratio = float(np.clip(len(compressed) / len(encoded), 0.0, 1.0))
        details['compression'] = ratio

        D_f = ratio
        theta_f = D_f * math.pi
        return D_f, theta_f, details

    def _text_effective_rank(
        self, x: np.ndarray, details: dict
    ) -> Tuple[float, float, dict]:
        """
        Effective rank of embedding activation as semantic complexity proxy.

        FORMULA:
            σ̃_i = |x_i| / Σ|x_j|   (normalized absolute activation)
            effective_rank = exp(H(σ̃)) = exp(-Σ σ̃_i log σ̃_i)
            D_f = effective_rank / embedding_dim

        INTERPRETATION:
          A focused concept (e.g. "cat") activates a small number of semantic
          dimensions strongly. H(σ̃) is low → effective rank is low → D_f low.

          A complex, multi-faceted concept (e.g. "the socioeconomic consequences
          of technological change") activates many semantic dimensions roughly
          equally. H(σ̃) is high → effective rank approaches embedding_dim → D_f high.

          This is the best proxy for semantic complexity when raw text is unavailable.
          It is not as theoretically grounded as compression ratio, but it is
          consistently computable from any embedding and correlates well with
          human judgments of text complexity in practice.
        """
        x_flat = np.asarray(x, dtype=float).ravel()
        if len(x_flat) < 4:
            details['effective_rank'] = 0.5
            return 0.5, math.pi / 2.0, details

        abs_vals = np.abs(x_flat)
        total = np.sum(abs_vals) + 1e-12
        probs = abs_vals / total

        # Entropy of activation distribution
        entropy_val = -np.sum(probs * np.log(probs + 1e-12))
        effective_rank = math.exp(float(entropy_val))

        D_f = float(np.clip(effective_rank / len(x_flat), 0.0, 1.0))
        details['effective_rank'] = effective_rank
        theta_f = D_f * math.pi
        return D_f, theta_f, details


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN UCFv2 CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class UCFv2:
    """
    Unified Complexity Framework, Version 2.

    Computes per-sample complexity as a complex vector sum:

        Φ(x) = w_N · N · e^(iθ_N)  +  w_A · A · e^(iθ_A)  +  w_f · D_f · e^(iθ_f)

    WORKFLOW
    ─────────
    1. Instantiate:  ucf = UCFv2(domain='time_series')
    2. Fit:          ucf.fit(X_reference)      — learns distribution parameters
    3. Compute:      ucf.compute(x)            — single sample → UCFResult
    4. Batch:        ucf.compute_batch(X)      — full dataset → list of UCFResult
    5. Sort:         ucf.sort_by_complexity(X) — returns ordered indices + results
    6. (Optional)    ucf.fit_weights(X, outcomes) — optimize weights from data

    N COMPONENT — Global signal structure
    ───────────────────────────────────────
    Magnitude N: How large/intense is this sample relative to the dataset?
      Tabular/Time series: IQR-scaled robust norm (resistant to outlier features).
      Images/Text: Standard-scaled L2 norm.

    Phase θ_N: What TYPE of global structure does it have?
      Tabular:     Weighted feature scale diversity + quartile skewness proxy.
                   Uniform features, symmetric → θ_N near 0.
                   Diverse scales, skewed distribution → θ_N near π.
      Time series: Spectral centroid — where is the power spectrum's center of mass?
                   Low-frequency dominant → θ_N near 0 (smooth, slowly varying).
                   High-frequency dominant → θ_N near π (rapid oscillation, noisy).
      Images:      DCT energy fraction in low vs. high frequency bands.
                   ROTATION-INVARIANT — unlike v1's gradient direction approach.
                   Most energy in low frequencies (simple image) → θ_N near 0.
                   Energy spread into high frequencies (complex) → θ_N near π.
      Text:        Semantic entropy across embedding dimensions.
                   Focused activation (simple concept) → θ_N near 0.
                   Diffuse activation (complex concept) → θ_N near π.

    A COMPONENT — Local density / typicality
    ──────────────────────────────────────────
    Magnitude A: How typical is this sample?
      A = exp(-d), where d = robust normalized distance from the dataset mean.
      Typical samples → A near 1. Outliers → A near 0.

    Phase θ_A: Which DIRECTION does the sample deviate from the center?
      Computed by projecting the deviation (x - x̄) onto the first two PCA
      directions of the reference distribution → angle of that 2D coordinate.
      Two outliers can have opposite θ_A values — they're "unusual in opposite ways."

    D_f COMPONENT — Fractal/multiscale structure
    ──────────────────────────────────────────────
    See FractalComponent docstring for full domain-by-domain explanation.
    Summary:
      Time series: Hurst exponent (long-range memory)
      Images:      Box-counting dimension of edge map
      Tabular:     Participation ratio (effective dimensionality)
      Text (raw):  Compression ratio (Kolmogorov proxy)
      Text (emb):  Effective rank

    THE VECTOR SUM AND WHY IT MATTERS
    ───────────────────────────────────
    Because the three components are vectors (complex numbers), not scalars:

      If N and D_f point in similar directions → they reinforce each other.
      The sample is complex in multiple consistent ways → high magnitude Φ.

      If N and D_f point in opposite directions → they partially cancel.
      The sample is complex in one sense but simple in another.
      Net magnitude is lower; the phase reflects the dominant character.

    This is the fundamental improvement over v1. In v1, N was just a scalar
    added to the real part, so it always pushed Φ to the right regardless of
    what type of complexity it represented. Now each component contributes
    at its own angle, and the vector sum is geometrically meaningful.
    """

    def __init__(
        self,
        domain: str = 'tabular',
        config: Optional[UCFConfig] = None,
    ):
        """
        Parameters
        ----------
        domain : str
            Data domain: 'tabular', 'time_series', 'images', or 'text'.
            Ignored if config is provided explicitly.
        config : UCFConfig, optional
            Full configuration object. If provided, overrides domain.
        """
        self.config = config if config is not None else UCFConfig(domain=domain)

        self.hurst_estimator = HurstEstimator(
            min_length=self.config.hurst_min_length
        )
        self.fractal = FractalComponent(self.config, self.hurst_estimator)

        # Distribution parameters — set by fit()
        self._x_bar: Optional[np.ndarray] = None       # Feature means
        self._x_std: Optional[np.ndarray] = None       # Feature std devs
        self._x_iqr: Optional[np.ndarray] = None       # Feature IQRs
        self._ref_cov: Optional[np.ndarray] = None     # Covariance matrix
        self._ref_pca_vecs: Optional[np.ndarray] = None  # First 2 PCA vectors
        self._is_fitted: bool = False

        # Normalize weights so their sum = 3 (average weight = 1)
        # This ensures the scale of Φ doesn't change as weights are adjusted
        self._apply_weights(self.config.weights)

    def _apply_weights(self, weights: Dict[str, float]) -> None:
        """
        Normalize and store the component weights.
        Weights are normalized so they sum to 3 (preserving the scale of Φ
        relative to equal weighting, while allowing relative adjustments).
        """
        w = weights
        total = sum(w.values()) or 1.0
        scale = 3.0 / total
        self._w_N = w.get('N', 1.0) * scale
        self._w_A = w.get('A', 1.0) * scale
        self._w_f = w.get('fractal', 1.0) * scale

    # ──────────────────────────────────────────────────────────────────────────
    # FIT
    # ──────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        X: np.ndarray,
        texts: Optional[List[str]] = None,
    ) -> 'UCFv2':
        """
        Fit distribution parameters from a reference dataset.

        This precomputes statistics that anchor the A (typicality) and θ_A
        (deviation direction) components. Must be called before compute().

        Specifically, fit() computes:
          - Feature means (x̄): reference center for distance calculation
          - Feature IQRs: for robust (outlier-resistant) distance scaling
          - Feature std devs: for standard scaling (images, text)
          - Covariance matrix: for participation ratio (tabular/text)
          - First 2 PCA vectors: for deviation direction θ_A computation

        Parameters
        ----------
        X : np.ndarray
            Reference data matrix.
            Tabular/Text: shape (n_samples, n_features)
            Time series:  shape (n_samples, n_timesteps)
            Images:       shape (n_samples, H, W) or (n_samples, H*W)
        texts : list of str, optional
            Raw text strings parallel to X. Only relevant for domain='text'
            with use_raw_text=True. Not used for fitting (compression ratio is
            per-sample), but good practice to pass for consistency.

        Returns
        -------
        self
            Returns self for method chaining: ucf.fit(X).compute_batch(X).
        """
        X = np.array(X, dtype=float)
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        X = np.atleast_2d(X)

        self._x_bar = np.mean(X, axis=0)
        self._x_std = np.std(X, axis=0) + 1e-10

        # IQR per feature: robust to extreme outliers
        self._x_iqr = np.array([
            max(float(iqr(X[:, j])), 1e-10) for j in range(X.shape[1])
        ])

        # Covariance matrix for participation ratio (tabular + text domains)
        if self.config.domain in ('tabular', 'text') and X.shape[0] > 2:
            try:
                cov = np.cov(X, rowvar=False)
                self._ref_cov = np.atleast_2d(cov)
            except Exception:
                self._ref_cov = None

        # First 2 PCA vectors for θ_A (deviation direction)
        # These span the 2D subspace of maximum variance in the reference data.
        # Projecting (x - x̄) onto these gives a principled 2D angle.
        if X.shape[0] > 2 and X.shape[1] >= 2:
            try:
                X_centered = X - self._x_bar
                _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)
                self._ref_pca_vecs = Vt[:2]   # shape: (2, n_features)
            except Exception:
                self._ref_pca_vecs = None

        self._is_fitted = True
        return self

    # ──────────────────────────────────────────────────────────────────────────
    # COMPUTE (single sample)
    # ──────────────────────────────────────────────────────────────────────────

    def compute(
        self,
        x: np.ndarray,
        text: Optional[str] = None,
    ) -> UCFResult:
        """
        Compute UCF complexity for a single sample.

        Parameters
        ----------
        x : np.ndarray
            A single data sample. Shape is flexible — handled per domain.
        text : str, optional
            Raw text string for the sample. Only used when domain='text'
            and use_raw_text=True in the config.

        Returns
        -------
        UCFResult
            Complete complexity result including Φ, magnitude, phase,
            component vectors, uncertainty ε, and all intermediate values.

        Raises
        ------
        RuntimeError
            If fit() has not been called first.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "UCFv2 must be fitted before computing. Call ucf.fit(X_reference) first."
            )

        components: Dict[str, Any] = {}

        # ── 1. N component: global signal magnitude + structural phase ──────
        N, theta_N = self._compute_N(x, components)

        # ── 2. A component: local density + deviation direction ─────────────
        A, theta_A = self._compute_A(x, components)

        # ── 3. D_f component: fractal magnitude + character phase ───────────
        D_f, theta_f, frac_details = self.fractal.compute(
            x, text=text, reference_cov=self._ref_cov
        )
        components.update(frac_details)
        components.update({
            'N': N, 'theta_N': theta_N,
            'A': A, 'theta_A': theta_A,
            'D_f': D_f, 'theta_f': theta_f,
        })

        # ── 4. Assemble the three complex vectors ────────────────────────────
        N_vec = self._w_N * N * np.exp(1j * theta_N)
        A_vec = self._w_A * A * np.exp(1j * theta_A)
        F_vec = self._w_f * D_f * np.exp(1j * theta_f)

        phi = N_vec + A_vec + F_vec

        # ── 5. Uncertainty: coefficient of variation across magnitudes ───────
        # If all three components agree on similar magnitudes → confident (ε low).
        # If they wildly disagree → uncertain (ε high). Treat high-ε results
        # with appropriate caution — multiple interpretations are possible.
        mags = np.array([N, A, D_f])
        mean_mag = float(np.mean(mags))
        epsilon = float(np.std(mags) / mean_mag) if mean_mag > 1e-10 else 0.0
        components['epsilon'] = epsilon

        return UCFResult(
            phi=phi,
            magnitude=float(abs(phi)),
            phase=float(np.angle(phi)),
            N_vec=N_vec,
            A_vec=A_vec,
            F_vec=F_vec,
            epsilon=epsilon,
            components=components,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # COMPUTE BATCH
    # ──────────────────────────────────────────────────────────────────────────

    def compute_batch(
        self,
        X: np.ndarray,
        texts: Optional[List[str]] = None,
        verbose: bool = False,
    ) -> List[UCFResult]:
        """
        Compute UCF complexity for all samples in a dataset.

        Parameters
        ----------
        X : np.ndarray
            Data matrix, shape (n_samples, ...).
        texts : list of str, optional
            Raw text strings, one per sample. Only used when domain='text'
            and use_raw_text=True.
        verbose : bool
            If True, prints progress every 10% of samples.

        Returns
        -------
        list of UCFResult
            One UCFResult per sample, in the same order as X.
        """
        n = len(X)
        results = []
        report_every = max(1, n // 10)

        for i, x in enumerate(X):
            t = texts[i] if (texts is not None and i < len(texts)) else None
            results.append(self.compute(x, text=t))
            if verbose and (i + 1) % report_every == 0:
                print(f"  UCFv2: {i + 1}/{n} samples computed...")

        return results

    # ──────────────────────────────────────────────────────────────────────────
    # SORT BY COMPLEXITY
    # ──────────────────────────────────────────────────────────────────────────

    def sort_by_complexity(
        self,
        X: np.ndarray,
        texts: Optional[List[str]] = None,
        strategy: str = 'easy_to_hard',
    ) -> Tuple[np.ndarray, List[UCFResult]]:
        """
        Sort dataset samples by UCF complexity for curriculum learning.

        STRATEGY GUIDE (based on v1 experimental results):
          'easy_to_hard'   — Best for time series and tabular. Shows simple,
                             structured samples first. Model builds foundations
                             before encountering complex edge cases.
          'hard_to_easy'   — Best for text (v1: +110% on 20newsgroups).
                             Shows complex, information-dense samples first,
                             forcing the model to learn general discriminative
                             features. Easy samples then reinforce them.
          'phase_ascending' — Sorts by phase angle rather than magnitude.
                              Groups structurally SIMILAR samples together
                              regardless of their complexity level. Useful for
                              domain analysis and understanding what types of
                              complexity the dataset contains.

        Parameters
        ----------
        X : np.ndarray
            Data matrix.
        texts : list of str, optional
            Raw text strings (domain='text' only).
        strategy : str
            One of: 'easy_to_hard', 'hard_to_easy', 'phase_ascending'.

        Returns
        -------
        sorted_indices : np.ndarray
            Integer indices into X, ordered by the chosen strategy.
            Use X[sorted_indices] to get the reordered dataset.
        sorted_results : list of UCFResult
            UCFResult for each sample, in sorted order.
        """
        results = self.compute_batch(X, texts=texts)

        if strategy == 'easy_to_hard':
            key_fn = lambda r: r.magnitude
            reverse = False
        elif strategy == 'hard_to_easy':
            key_fn = lambda r: r.magnitude
            reverse = True
        elif strategy == 'phase_ascending':
            key_fn = lambda r: r.phase
            reverse = False
        else:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                f"Choose: 'easy_to_hard', 'hard_to_easy', 'phase_ascending'."
            )

        indexed = sorted(
            enumerate(results), key=lambda ir: key_fn(ir[1]), reverse=reverse
        )
        sorted_indices = np.array([i for i, _ in indexed])
        sorted_results = [r for _, r in indexed]
        return sorted_indices, sorted_results

    # ──────────────────────────────────────────────────────────────────────────
    # FIT WEIGHTS — learn optimal component weights from outcomes
    # ──────────────────────────────────────────────────────────────────────────

    def fit_weights(
        self,
        X: np.ndarray,
        outcomes: np.ndarray,
        texts: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Learn optimal component weights from empirical learning outcomes.

        This is the mechanism that answers the reviewer question "why those
        specific weights?" Instead of hand-tuning, we optimize w_N, w_A, w_f
        to maximize the Spearman rank correlation between UCF complexity
        ordering and the provided outcome values.

        WHAT ARE "OUTCOMES"?
        ─────────────────────
        The outcomes array should contain per-sample values where higher = harder
        or more important to learn. Good choices:
          - Model loss on each sample (higher loss = harder sample)
          - Accuracy improvement when this sample is seen early in training
          - Human difficulty ratings if available
          - Error rates from a baseline classifier

        OPTIMIZATION
        ─────────────
        Uses Nelder-Mead (derivative-free) optimization with 8 diverse starting
        points to avoid local minima. Each starting point is a corner of the
        weight simplex (N-dominant, A-dominant, fractal-dominant, etc.).

        Minimizes: -ρ_Spearman(|Φ_weighted|, outcomes)
        where |Φ_weighted| is the weighted complexity magnitude computed using
        the candidate weights [w_N, w_A, w_f].

        Parameters
        ----------
        X : np.ndarray
            Reference data matrix (same as used in fit()).
        outcomes : np.ndarray
            Per-sample outcome values. Shape: (n_samples,). Higher = harder.
        texts : list of str, optional
            Raw text strings (domain='text' only).

        Returns
        -------
        dict
            Optimized weights: {'N': float, 'A': float, 'fractal': float}.
            Also stored in self.config.weights and applied to subsequent
            compute() calls immediately.

        Notes
        -----
        If optimization fails or produces degenerate results, returns the
        equal-weight default {'N': 1.0, 'A': 1.0, 'fractal': 1.0}.
        """
        from scipy.optimize import minimize

        outcomes_arr = np.asarray(outcomes, dtype=float)

        # Precompute all component values — reuse across optimization iterations
        results = self.compute_batch(X, texts=texts)

        # Extract component vectors for efficient re-weighting
        N_vecs = np.array([
            r.components['N'] * np.exp(1j * r.components['theta_N'])
            for r in results
        ])
        A_vecs = np.array([
            r.components['A'] * np.exp(1j * r.components['theta_A'])
            for r in results
        ])
        F_vecs = np.array([
            r.components['D_f'] * np.exp(1j * r.components['theta_f'])
            for r in results
        ])

        def _objective(w_raw: np.ndarray) -> float:
            """Negative Spearman correlation — minimize to maximize correlation."""
            w_N, w_A, w_f = np.abs(w_raw) + 1e-6  # Ensure positive weights
            # Normalize
            total = w_N + w_A + w_f
            scale = 3.0 / total
            magnitudes = np.abs(
                (w_N * scale) * N_vecs +
                (w_A * scale) * A_vecs +
                (w_f * scale) * F_vecs
            )
            rho, _ = scipy.stats.spearmanr(magnitudes, outcomes_arr)
            return -rho if not math.isnan(rho) else 0.0

        # Try 8 diverse starting points: corners of the weight simplex
        starting_points = [
            [1.0, 1.0, 1.0],  # Equal (current default)
            [2.0, 1.0, 1.0],  # N dominant
            [1.0, 2.0, 1.0],  # A dominant
            [1.0, 1.0, 2.0],  # Fractal dominant
            [3.0, 1.0, 1.0],  # N very dominant
            [1.0, 3.0, 1.0],  # A very dominant
            [1.0, 1.0, 3.0],  # Fractal very dominant
            [2.0, 2.0, 1.0],  # N+A dominant
        ]

        best_result = None
        best_val = float('inf')

        for start in starting_points:
            try:
                res = minimize(
                    _objective, start, method='Nelder-Mead',
                    options={'xatol': 1e-4, 'fatol': 1e-4, 'maxiter': 1000}
                )
                if res.fun < best_val:
                    best_val = res.fun
                    best_result = res
            except Exception:
                continue

        if best_result is not None:
            w_N, w_A, w_f = np.abs(best_result.x) + 1e-6
            optimized = {
                'N': float(w_N),
                'A': float(w_A),
                'fractal': float(w_f),
            }
        else:
            optimized = {'N': 1.0, 'A': 1.0, 'fractal': 1.0}

        # Apply immediately
        self.config.weights = optimized
        self._apply_weights(optimized)
        return optimized

    # ══════════════════════════════════════════════════════════════════════════
    # INTERNAL: N COMPONENT
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_N(
        self, x: np.ndarray, components: dict
    ) -> Tuple[float, float]:
        """
        Compute N (global signal magnitude) and θ_N (structural phase).

        N answers: "How large/intense is this sample relative to the dataset?"
        θ_N answers: "What structural type does it represent?"

        Magnitude:
          Tabular + time series: IQR-scaled robust norm. IQR scaling is
          resistant to outlier features — a single extreme feature won't
          dominate the norm calculation.
          Images + text: Standard-scaled norm. Appropriate for dense vectors
          where all dimensions contribute meaningfully.

        Phase computation is domain-specific (see sub-methods).
        """
        domain = self.config.domain
        x_flat = np.asarray(x, dtype=float).ravel()

        if domain == 'tabular':
            N = self._robust_norm(x_flat)
            theta_N = self._tabular_theta_N(x_flat)
        elif domain == 'time_series':
            N = self._robust_norm(x_flat)
            theta_N = self._ts_spectral_centroid_phase(x_flat)
        elif domain == 'images':
            N = self._standard_norm(x_flat)
            theta_N = self._image_dct_phase(x)
        else:  # text
            N = self._standard_norm(x_flat)
            theta_N = self._text_semantic_entropy_phase(x_flat)

        return float(np.clip(N, 0.0, None)), float(theta_N % (2 * math.pi))

    def _robust_norm(self, x: np.ndarray) -> float:
        """
        IQR-scaled L2 norm, normalized by sqrt(n_features) for comparability.

        Each feature is scaled by its IQR (precomputed in fit()) and clipped
        to ±10 IQRs before norm computation. This makes the norm insensitive
        to extreme outlier feature values that would otherwise dominate.
        """
        if self._x_iqr is None or self._x_bar is None:
            return float(np.linalg.norm(x) / (len(x) ** 0.5 + 1e-10))
        n = min(len(x), len(self._x_iqr))
        scaled = np.clip(
            (x[:n] - self._x_bar[:n]) / self._x_iqr[:n], -10.0, 10.0
        )
        return float(np.linalg.norm(scaled) / (n ** 0.5 + 1e-10))

    def _standard_norm(self, x: np.ndarray) -> float:
        """
        Standard-scaled L2 norm, normalized by sqrt(n_features).

        Uses per-feature std deviation for scaling (precomputed in fit()).
        More appropriate than IQR scaling for dense high-dimensional vectors
        (images, embeddings) where features have similar scale distributions.
        """
        if self._x_std is None or self._x_bar is None:
            return float(np.linalg.norm(x) / (len(x) ** 0.5 + 1e-10))
        n = min(len(x), len(self._x_std))
        scaled = np.clip(
            (x[:n] - self._x_bar[:n]) / self._x_std[:n], -10.0, 10.0
        )
        return float(np.linalg.norm(scaled) / (n ** 0.5 + 1e-10))

    def _tabular_theta_N(self, x: np.ndarray) -> float:
        """
        Structural phase for tabular samples.

        Combines two features of the sample's feature vector:
          1. Scale diversity: coefficient of variation of feature magnitudes.
             High = some features dominate others (non-uniform importance).
             Low = features are on similar scales.
          2. Distribution skewness proxy: quartile-based approximation.
             (Q75 + Q25 - 2×Q50) / (Q75 - Q25) — robust, outlier-resistant.
             Non-zero = asymmetric distribution → structural imprint.

        Mapping to [0, π] via arctan:
          Uniform features, symmetric distribution → score near 0 → θ_N near 0
          Diverse scales, skewed distribution → score near 1 → θ_N near π/4
          (arctan compresses extremes, giving a smooth monotone mapping)
        """
        if len(x) < 2:
            return 0.0

        # Feature scale diversity: CV of absolute feature magnitudes
        mags = np.abs(x)
        mean_mag = float(np.mean(mags)) + 1e-10
        scale_diversity = float(min(np.std(mags) / mean_mag, 3.0) / 3.0)

        # Distribution skewness proxy via quartiles
        if len(x) >= 4:
            q25, q50, q75 = np.percentile(x, [25, 50, 75])
            iqr_local = float(q75 - q25) + 1e-10
            skew_proxy = float(abs((q75 + q25 - 2.0 * q50) / iqr_local))
            shape_score = float(np.tanh(skew_proxy))  # Compress to [0, 1]
        else:
            shape_score = 0.5

        combined = 0.6 * scale_diversity + 0.4 * shape_score
        return float(math.atan(combined * math.pi))

    def _ts_spectral_centroid_phase(self, x: np.ndarray) -> float:
        """
        Structural phase for time series via spectral centroid.

        THE SPECTRAL CENTROID
        ──────────────────────
        The spectral centroid is the power-weighted average frequency:

            centroid = Σ(f_k × P_k) / Σ(P_k)

        where f_k is frequency bin k and P_k is the power at that frequency.
        It answers: "Where is this signal's energy concentrated in frequency?"

        LOW centroid  → energy in slow variations (low frequencies) → smooth,
                        slowly changing signal → simpler structure → θ_N near 0
        HIGH centroid → energy in rapid oscillations (high frequencies) → noisy,
                        rapidly changing signal → complex structure → θ_N near π

        This is a significant improvement over v1's multi-statistic combination.
        The spectral centroid is a single, principled, physics-grounded quantity
        with a clear interpretation. It replaces the hand-weighted combination of
        decay rate, spectral entropy, and periodicity from v1's θ.

        RELATIONSHIP TO OTHER TIME SERIES MEASURES:
          Spectral centroid (θ_N): measures WHERE frequency energy is concentrated
          Spectral entropy:        measures HOW EVENLY energy is distributed
          Hurst exponent (θ_f):    measures LONG-RANGE SELF-SIMILARITY
        These three are genuinely complementary — each sees something different.
        """
        x_flat = np.asarray(x, dtype=float).ravel()

        if len(x_flat) < 8 or np.std(x_flat) < 1e-9:
            return 0.0

        try:
            freqs, Pxx = signal.periodogram(x_flat)
            total_power = float(np.sum(Pxx)) + 1e-12
            centroid = float(np.sum(freqs * Pxx)) / total_power
            # Frequencies from periodogram are in [0, 0.5] (normalized Nyquist)
            # Map to [0, 1] → then scale to [0, π]
            centroid_norm = float(np.clip(centroid / 0.5, 0.0, 1.0))
            return centroid_norm * math.pi
        except Exception:
            return math.pi / 2.0

    def _image_dct_phase(self, x: np.ndarray) -> float:
        """
        Structural phase for images via DCT energy distribution.

        THIS IS THE KEY FIX FOR IMAGE COMPLEXITY IN v2.

        V1 PROBLEM: Rotation-dependent gradient direction
        ──────────────────────────────────────────────────
        v1 computed the circular mean of gradient directions and used it as
        the base phase angle. A horizontal-stripe image and the same image
        rotated 45° got completely different phase values. But they have
        identical structural complexity — the rotation doesn't change how hard
        the image is to learn from. The phase was measuring orientation, not
        complexity. That's a fundamental flaw.

        V2 FIX: DCT spectral energy (rotation-invariant)
        ─────────────────────────────────────────────────
        The 2D Discrete Cosine Transform decomposes the image into spatial
        frequency components. The top-left corner of the DCT output corresponds
        to low spatial frequencies (large-scale patterns, slow variations).
        The rest corresponds to high spatial frequencies (fine detail, texture,
        sharp edges).

        Measuring how much energy is in the low-frequency region vs. total energy
        gives a clean, rotation-invariant complexity measure:
          Most energy in low frequencies → simple image (smooth gradients, few
          edges, solid regions) → θ_N near 0
          Energy spread into high frequencies → complex image (fine texture,
          many edges, detailed content) → θ_N near π

        This is exactly what JPEG compression measures internally. When JPEG
        achieves high compression, most DCT energy IS in low frequencies — the
        image is simple. When JPEG barely compresses, energy is in high
        frequencies — the image is complex. Our phase captures this.
        """
        img = self.fractal._to_2d_grey(x)
        if img is None:
            return math.pi / 2.0

        try:
            # 2D DCT (type-II, orthonormal, same as used in JPEG standard)
            # Apply 1D DCT along both axes
            dct_2d = scipy_dct(scipy_dct(img.T, norm='ortho').T, norm='ortho')
            power = dct_2d ** 2

            h, w = power.shape
            # Low-frequency region: top-left corner of DCT grid
            lf_h = max(1, int(h * self.config.dct_low_freq_fraction))
            lf_w = max(1, int(w * self.config.dct_low_freq_fraction))

            low_freq_power = float(np.sum(power[:lf_h, :lf_w]))
            total_power = float(np.sum(power)) + 1e-12

            low_freq_fraction = float(np.clip(low_freq_power / total_power, 0.0, 1.0))

            # Simple image (high low_freq_fraction) → θ_N near 0
            # Complex image (low low_freq_fraction) → θ_N near π
            return (1.0 - low_freq_fraction) * math.pi

        except Exception:
            return math.pi / 2.0

    def _text_semantic_entropy_phase(self, x: np.ndarray) -> float:
        """
        Structural phase for text embeddings via semantic entropy.

        Treats the embedding vector as a probability distribution over dimensions:
            σ̃_i = |x_i| / Σ|x_j|

        Then computes the information entropy H(σ̃) = -Σ σ̃_i log σ̃_i.

        LOW entropy  → activation concentrated in few dimensions → focused, simple
                       semantic content → θ_N near 0
        HIGH entropy → activation spread across many dimensions → complex, multi-
                       faceted semantic content → θ_N near π

        Note: this is the EMBEDDING GEOMETRY approach. It is inherently model-
        dependent — the same text will have different activation patterns with
        different embedding models. When raw text is available, the compression-
        based approach in FractalComponent._text_compression is more principled.
        This method is the fallback for embedding-only scenarios.
        """
        x_flat = np.asarray(x, dtype=float).ravel()
        if len(x_flat) < 4:
            return math.pi / 2.0

        abs_vals = np.abs(x_flat)
        total = float(np.sum(abs_vals)) + 1e-12
        probs = abs_vals / total

        entropy_val = float(-np.sum(probs * np.log(probs + 1e-12)))
        max_entropy = math.log(len(probs)) + 1e-12
        entropy_norm = float(np.clip(entropy_val / max_entropy, 0.0, 1.0))

        return entropy_norm * math.pi

    # ══════════════════════════════════════════════════════════════════════════
    # INTERNAL: A COMPONENT
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_A(
        self, x: np.ndarray, components: dict
    ) -> Tuple[float, float]:
        """
        Compute A (local density / typicality) and θ_A (deviation direction).

        MAGNITUDE A
        ────────────
        A = exp(-d), where d is the IQR-normalized distance from the dataset mean.

        This exponential decay formula has a natural interpretation:
          d = 0 (sample IS the mean):        A = exp(0)  = 1.0  (maximally typical)
          d = 1 (1 IQR away from mean):      A = exp(-1) ≈ 0.37 (moderately atypical)
          d = 2 (2 IQRs away):               A = exp(-2) ≈ 0.14 (quite atypical)
          d = 5 (5 IQRs away = clear outlier): A ≈ 0.007 (extreme outlier)

        The IQR normalization makes this robust: distance is measured in units
        of the interquartile range of each feature, so a feature with large
        natural spread doesn't artificially inflate the distance.

        PHASE θ_A
        ──────────
        θ_A encodes WHICH DIRECTION the sample deviates from the distribution center.

        Two samples can be equally atypical (same A) but their F_vec components
        point in different directions if their θ_A values differ. This means they
        are "outliers in different ways" — structurally different roles in the
        dataset. The vector sum in Φ preserves this distinction.

        Implementation: project the deviation vector (x - x̄) onto the first
        two PCA directions of the reference distribution (precomputed in fit()).
        The angle of the resulting 2D coordinate is θ_A.

        PCA projection is used because raw feature indices are arbitrary — the
        "direction" of deviation in raw feature space isn't semantically meaningful.
        PCA directions correspond to the actual axes of variation in the data,
        so the angle in PCA space has a principled interpretation.
        """
        x_flat = np.asarray(x, dtype=float).ravel()

        if self._x_bar is None:
            return 1.0, 0.0

        n = min(len(x_flat), len(self._x_bar))
        deviation = x_flat[:n] - self._x_bar[:n]

        # Normalize distance by IQR (robust) or std (fallback)
        if self._x_iqr is not None:
            scaled_dev = deviation / self._x_iqr[:n]
        elif self._x_std is not None:
            scaled_dev = deviation / self._x_std[:n]
        else:
            scaled_dev = deviation

        scaled_dev = np.clip(scaled_dev, -10.0, 10.0)
        d = float(np.mean(np.abs(scaled_dev)))
        A = float(math.exp(-d))

        # Phase: angle of deviation in PCA space
        if self._ref_pca_vecs is not None and len(deviation) >= 2:
            try:
                pc1 = float(self._ref_pca_vecs[0, :n] @ deviation)
                pc2 = float(self._ref_pca_vecs[1, :n] @ deviation)
                theta_A = math.atan2(pc2, pc1)
            except Exception:
                theta_A = self._fallback_theta_A(deviation)
        else:
            theta_A = self._fallback_theta_A(deviation)

        return A, float(theta_A)

    def _fallback_theta_A(self, deviation: np.ndarray) -> float:
        """
        Fallback θ_A when PCA vectors are unavailable.

        Splits the deviation vector into two halves (roughly "early features"
        and "late features") and computes the arctan2 of their means.
        Less principled than PCA projection but always computable even with
        a single sample in the reference set.
        """
        n = len(deviation)
        if n < 2:
            return 0.0
        mid = n // 2
        half1 = float(np.mean(deviation[:mid]))
        half2 = float(np.mean(deviation[mid:]))
        return math.atan2(half2, half1)


# ═══════════════════════════════════════════════════════════════════════════════
# QUICK DEMO
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    """
    Quick smoke test across all four domains.
    Generates synthetic data and verifies the pipeline runs end-to-end.
    """
    import traceback

    np.random.seed(42)
    print("UCFv2 Smoke Test")
    print("=" * 60)

    # ── Tabular ──────────────────────────────────────────────────
    try:
        X_tab = np.random.randn(100, 10)
        X_tab[:33] *= 0.5       # Easy: low variance cluster
        X_tab[33:66] *= 1.5     # Medium
        X_tab[66:] *= 3.0       # Hard: high variance cluster

        ucf = UCFv2(domain='tabular')
        ucf.fit(X_tab)
        r = ucf.compute(X_tab[0])
        idx, _ = ucf.sort_by_complexity(X_tab[:10])
        print(f"[tabular]      |Φ|={r.magnitude:.4f}  θ={math.degrees(r.phase):.1f}°"
              f"  H_N={r.components['N']:.3f}  A={r.components['A']:.3f}"
              f"  D_f={r.components['D_f']:.3f}  ε={r.epsilon:.3f}")
    except Exception:
        print("[tabular] FAILED"); traceback.print_exc()

    # ── Time series ───────────────────────────────────────────────
    try:
        # Persistent series (H > 0.5) vs random walk
        X_ts = np.zeros((50, 100))
        for i in range(50):
            noise = np.random.randn(100)
            # Cumulative sum → persistent/trending (H ≈ 0.7–0.8)
            X_ts[i] = np.cumsum(noise)

        ucf_ts = UCFv2(domain='time_series')
        ucf_ts.fit(X_ts)
        r = ucf_ts.compute(X_ts[0])
        print(f"[time_series]  |Φ|={r.magnitude:.4f}  θ={math.degrees(r.phase):.1f}°"
              f"  spectral_centroid_θN={math.degrees(r.components['theta_N']):.1f}°"
              f"  Hurst={r.components.get('hurst', float('nan')):.3f}"
              f"  ε={r.epsilon:.3f}")
    except Exception:
        print("[time_series] FAILED"); traceback.print_exc()

    # ── Images ────────────────────────────────────────────────────
    try:
        # Simple: uniform + gradient. Complex: random noise
        X_img = np.zeros((20, 28, 28))
        for i in range(10):
            X_img[i] = np.tile(np.linspace(0, 1, 28), (28, 1))   # Simple gradient
        for i in range(10, 20):
            X_img[i] = np.random.rand(28, 28)   # Random noise (complex)

        ucf_img = UCFv2(domain='images')
        ucf_img.fit(X_img.reshape(20, -1))
        r_simple = ucf_img.compute(X_img[0])
        r_complex = ucf_img.compute(X_img[10])
        print(f"[images]       simple |Φ|={r_simple.magnitude:.4f}  θ={math.degrees(r_simple.phase):.1f}°"
              f"  D_f={r_simple.components['D_f']:.3f}  box_dim={r_simple.components.get('box_dim', float('nan')):.3f}")
        print(f"[images]      complex |Φ|={r_complex.magnitude:.4f}  θ={math.degrees(r_complex.phase):.1f}°"
              f"  D_f={r_complex.components['D_f']:.3f}  box_dim={r_complex.components.get('box_dim', float('nan')):.3f}")
        if r_complex.magnitude > r_simple.magnitude:
            print("               ✓ complex image correctly scores higher than simple")
        else:
            print("               ✗ unexpected: simple scored higher than complex")
    except Exception:
        print("[images] FAILED"); traceback.print_exc()

    # ── Text (embedding mode) ─────────────────────────────────────
    try:
        # Simple: few active dimensions. Complex: all dimensions active
        dim = 128
        X_text = np.zeros((20, dim))
        for i in range(10):
            X_text[i, :3] = np.random.randn(3)   # Simple: 3 active dims
        for i in range(10, 20):
            X_text[i] = np.random.randn(dim)      # Complex: all dims active

        ucf_txt = UCFv2(domain='text')
        ucf_txt.fit(X_text)
        r_simple = ucf_txt.compute(X_text[0])
        r_complex = ucf_txt.compute(X_text[10])
        print(f"[text/embed]   simple |Φ|={r_simple.magnitude:.4f}  θ={math.degrees(r_simple.phase):.1f}°"
              f"  eff_rank={r_simple.components.get('effective_rank', float('nan')):.2f}")
        print(f"[text/embed]  complex |Φ|={r_complex.magnitude:.4f}  θ={math.degrees(r_complex.phase):.1f}°"
              f"  eff_rank={r_complex.components.get('effective_rank', float('nan')):.2f}")
    except Exception:
        print("[text/embedding] FAILED"); traceback.print_exc()

    # ── Text (raw string mode) ────────────────────────────────────
    try:
        texts = [
            # Simple: maximally repetitive, highly compressible
            ("the cat sat on the mat. " * 12).strip(),
            # Complex: dense, varied vocabulary, long-range dependencies
            ("Quantum entanglement describes non-classical correlations between "
             "spatially separated particles that persist regardless of distance, "
             "fundamentally violating Einsteinian locality and Bell inequalities. "
             "Measurement of one entangled particle instantaneously determines "
             "the state of its partner, a phenomenon Einstein called 'spooky "
             "action at a distance' and which remains philosophically contested "
             "despite overwhelming empirical confirmation in loophole-free tests."),
        ]
        X_dummy = np.random.randn(2, 64)
        config_raw = UCFConfig(domain='text', use_raw_text=True)
        ucf_raw = UCFv2(config=config_raw)
        ucf_raw.fit(X_dummy, texts=texts)
        r0 = ucf_raw.compute(X_dummy[0], text=texts[0])
        r1 = ucf_raw.compute(X_dummy[1], text=texts[1])
        print(f"[text/raw]     simple |Φ|={r0.magnitude:.4f}  compression={r0.components.get('compression', float('nan')):.3f}")
        print(f"[text/raw]    complex |Φ|={r1.magnitude:.4f}  compression={r1.components.get('compression', float('nan')):.3f}")
        if r1.components.get('compression', 0) > r0.components.get('compression', 0):
            print("               ✓ complex text correctly has higher compression ratio")
        else:
            print("               ✗ unexpected: simple text had higher compression ratio")
    except Exception:
        print("[text/raw] FAILED"); traceback.print_exc()

    print("=" * 60)
    print("Done.")
