"""Estimate the readout phase that gives the largest measured ODMR contrast."""
import math
from collections import namedtuple

import numpy as np
from scipy.stats import binom


DelayEstimate = namedtuple('DelayEstimate', 'delay_ns resolution_ns significance polarity')


def estimate_odmr_delay(phase_counts, bin_ns, first_bin_offset_ns=0., max_delay_ns=None):
    """Fit an equal-exposure phase histogram from complete microwave cycles.

    Bin zero starts first_bin_offset_ns after the rising MW control edge. Bin
    width and delay are in ns. An optional first axis holds complete blocks.
    A negative polarity means less light with the MW on. Delay is defined in
    [0, half a cycle). It includes the spin and optical response at the chosen
    modulation rate. It is not a measurement of cable delay alone.

    resolution_ns includes the phase-bin width and the span of shifts consistent
    with the observed contrast (95% simultaneous Poisson counting criterion).
    significance is the raw on/off difference in shot-noise standard deviations.
    """
    data = np.asarray(phase_counts)
    if (data.ndim not in (1, 2) or data.shape[-1] < 8 or data.shape[-1] % 2 or
            not np.issubdtype(data.dtype, np.number) or not np.isrealobj(data) or
            not np.all(np.isfinite(data)) or np.any(data < 0) or
            np.any(data != np.floor(data))):
        raise ValueError('Use whole photon counts in an even number of phase bins (at least 8).')
    if not (np.isfinite(bin_ns) and bin_ns > 0 and np.isfinite(first_bin_offset_ns)):
        raise ValueError('Invalid phase-bin width or starting phase.')
    counts = data.astype(float)
    if counts.ndim == 2:
        counts = counts.sum(axis=0)
    size = counts.size
    half = size // 2
    period = bin_ns * size
    if max_delay_ns is None:
        max_delay_ns = period / 2.
    if not np.isfinite(max_delay_ns) or max_delay_ns < 0:
        raise ValueError('The maximum allowed delay must be finite and nonnegative.')

    # Try each possible start of the darker half. Both MW edges contribute.
    # Prefix sums keep this linear even for traces with thousands of phase bins.
    prefix = np.r_[0., np.cumsum(np.tile(counts, 3))]
    indices = np.arange(size)
    windows = prefix[indices + half] - prefix[indices]
    best = int(windows.argmin())
    total = counts.sum()
    if total == 0 or size * binom.cdf(windows[best], total, 0.5) >= 0.01:
        raise ValueError('No clear ODMR modulation. Use a stronger resonance or collect more photons.')

    # To compare a candidate with the best window, shared bins cancel. With
    # equal expected light in their two unique parts, each photon in those
    # parts has probability 1/2 of falling in either. Correct for searching
    # over all ordered pairs of phases, since the best was selected from data.
    anchor = size + best
    steps = (indices - best) % size
    forward = steps <= half
    distance = np.minimum(steps, size - steps)
    best_start = np.where(forward, anchor, anchor + half - distance)
    other_start = np.where(forward, anchor + half, anchor - distance)
    best_only = prefix[best_start + distance] - prefix[best_start]
    other_only = prefix[other_start + distance] - prefix[other_start]
    p = binom.cdf(best_only, best_only + other_only, 0.5)
    plausible = p >= 0.05 / (size * (size - 1))
    signed_steps = (indices - best + half) % size - half
    span = np.ptp(signed_steps[plausible]) * bin_ns
    resolution = float(max(bin_ns, span))
    if resolution >= period / 4.:
        raise ValueError('The ODMR phase is too broad to set a delay. Collect more photons.')

    phases = (first_bin_offset_ns + bin_ns * indices) % period
    delays = phases % (period / 2.)
    allowed = plausible & (delays <= max_delay_ns)
    if not allowed.any():
        raise ValueError('The ODMR delay is outside the range for these acquisition settings.')
    # Near a half-period boundary, positive and negative contrast can imply
    # very different delays. A known bound on the physical delay can resolve it.
    if np.ptp(delays[allowed]) > period / 4.:
        raise ValueError('Both signs of ODMR contrast fit near the phase boundary. '
                         'Limit the delay range or collect more photons.')
    pick = int(np.argmin(np.where(allowed, windows, np.inf)))
    polarity = -1 if phases[pick] < period / 2. else 1
    significance = (total - 2 * windows[pick]) / math.sqrt(total)
    return DelayEstimate(float(delays[pick]), resolution, float(significance), polarity)
