"""Clock and flag timing for photon-counting ODMR. Durations use board ticks."""

import math
from collections import namedtuple


# One full pair must fit in one bounded NI read.
MAX_SAMPLES_PER_HALF = 4096
NI_TIMEBASE_HZ = 100000000
Timing = namedtuple('Timing', 'acquisition_hz frequency_hz samples_per_half delay_ns '
                              'half_ticks clock_hz marker_ticks delay_ticks sample_ticks min_ticks')


def select_lockin_divisor(acquisition_hz, requested_hz):
    """Select the nearest allowed frequency. A tie goes to the slower frequency."""
    if not all(math.isfinite(f) and f > 0 for f in (acquisition_hz, requested_hz)):
        raise ValueError('Acquisition and lock-in rates must be positive and finite.')
    fastest = acquisition_hz / 2.
    if requested_hz >= fastest:
        return 1
    if requested_hz <= fastest / MAX_SAMPLES_PER_HALF:
        return MAX_SAMPLES_PER_HALF
    lower = int(fastest / requested_hz)
    midpoint = (fastest / lower + fastest / (lower + 1)) / 2.
    return lower if requested_hz > midpoint else lower + 1


def make_timing(clock_hz, min_ticks, acquisition_hz, requested_hz, delay_ns=800, shared_mw=False):
    """Use whole clock ticks. Delay moves the readout windows with the signal."""
    k = select_lockin_divisor(acquisition_hz, requested_hz)
    if not math.isfinite(clock_hz) or clock_hz <= 0 or min_ticks < 1:
        raise ValueError('Invalid PulseBlaster clock or minimum instruction length.')
    if not math.isfinite(delay_ns) or delay_ns < 0:
        raise ValueError('Readout delay must be finite and nonnegative.')
    sample_ticks = int(math.ceil(clock_hz / acquisition_hz))
    delay_ticks = int(round(delay_ns * 1e-9 * clock_hz))
    if shared_mw:
        # Both boards must be able to generate the nominal sample period exactly.
        common_hz = math.gcd(int(clock_hz), NI_TIMEBASE_HZ)
        pb_per_tick = int(clock_hz) // common_hz
        sample_ticks = int(math.ceil(common_hz / acquisition_hz)) * pb_per_tick
        min_delay = int(math.ceil(2 * common_hz / NI_TIMEBASE_HZ))
        delay_ticks = max(min_delay, int(round(delay_ns * 1e-9 * common_hz))) * pb_per_tick
        period = sample_ticks / clock_hz
        # Each finite NI train must finish before the next MW trigger. Budget
        # two ticks high, four ticks for resync/rearm, and the combined clock
        # tolerance (PulseBlaster 100 ppm, PCIe-6323 50 ppm) over one cycle.
        available = period - delay_ticks / clock_hz - 6. / NI_TIMEBASE_HZ
        if available <= 151e-6 * 2 * k * period:
            raise ValueError('Too little time to rearm the shared MW trigger. Use fewer '
                             'samples per half-cycle, a shorter delay, or the separate marker.')
    if not shared_mw and delay_ns and delay_ticks < min_ticks:
        raise ValueError('The readout delay is shorter than one PulseBlaster instruction.')
    # A 100 ns marker is easily resolved by the NI input with its filter off.
    marker_ticks = max(min_ticks, int(math.ceil(clock_hz * 1e-7)))
    if sample_ticks - (0 if shared_mw else delay_ticks) - marker_ticks < min_ticks:
        raise ValueError('The delay and marker need more time. Lower the acquisition rate.')
    if sample_ticks >= 2**32:
        raise ValueError('Acquisition period exceeds the PulseBlaster instruction limit.')
    actual_hz = clock_hz / sample_ticks
    return Timing(actual_hz, actual_hz / (2 * k), k, delay_ticks * 1e9 / clock_hz,
                  k * sample_ticks, clock_hz, marker_ticks, delay_ticks, sample_ticks,
                  min_ticks)


def lockin_program(timing, n_pairs, laser, mw, marker, static_mask=0, shared_mw=False):
    """Build a finite acquisition and an idle tail. Nested loops bound program size."""
    if int(n_pairs) != n_pairs or not 1 <= n_pairs < 2**20:
        raise ValueError('PulseBlaster needs 1 to 1048575 pairs per block.')
    channels = (laser, mw) if shared_mw else (laser, mw, marker)
    if len(set(channels)) != len(channels) or not all(
            isinstance(ch, int) and 0 <= ch < 21 for ch in channels):
        raise ValueError('Use distinct PulseBlaster outputs in the range 0 to 20.')
    high = 0 if shared_mw else 1 << marker
    idle = (static_mask | (1 << laser)) & ~(1 << mw | high)
    delay = 0 if shared_mw else timing.delay_ticks
    width = timing.marker_ticks
    rest = timing.sample_ticks - delay - width
    k = timing.samples_per_half
    # Instructions contain a flag mask, length, opcode, and loop count/address.
    # Give PFI9 a defined low level before the first rising MW edge.
    lead = width if shared_mw else timing.min_ticks
    words = [[idle, lead, 'CONTINUE', 0]]

    def add_sample(flags):
        if delay:
            words.append([flags, delay, 'CONTINUE', 0])
        words.extend(([flags | high, width, 'CONTINUE', 0], [flags, rest, 'CONTINUE', 0]))

    first = len(words)
    for flags in (idle | (1 << mw), idle):
        add_sample(flags)
        # Reserve the first and last sample for the outer on/off pair loop.
        if k > 2:
            inner = len(words)
            add_sample(flags)
            if k > 3:
                words[inner][2:] = ['LOOP', k - 2]
                words[-1][2:] = ['END_LOOP', inner]
        if k > 1:
            add_sample(flags)
    if n_pairs > 1:
        words[first][2:] = ['LOOP', int(n_pairs)]
        words[-1][2:] = ['END_LOOP', first]
    # The last OFF window closes one delay after the last full sample.
    if shared_mw:
        # The last rising edge starts a final burst. NI latches just its first
        # sample to close the last OFF window. Keep MW high past that sample.
        words.append([idle | (1 << mw), timing.delay_ticks + width, 'CONTINUE', 0])
    else:
        if delay:
            words.append([idle, delay, 'CONTINUE', 0])
        words.append([idle | high, width, 'CONTINUE', 0])
    # Park laser high and marker low while the PC reads counts.
    words.append([idle, timing.min_ticks, 'BRANCH', len(words)])
    return words
