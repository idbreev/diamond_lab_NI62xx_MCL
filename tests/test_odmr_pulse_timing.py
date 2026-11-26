"""Check every sample edge, including the first and last, without a board."""
import unittest

from hardware.spincore.odmr_timing import lockin_program, make_timing, select_lockin_divisor


def play(words):
    """Interpret the small subset of SpinAPI instructions used by the lock-in."""
    pc = 0
    ticks = 0
    loops = {}
    while True:
        flags, length, op, data = words[pc]
        yield ticks, flags
        ticks += length
        if op == 'BRANCH':
            assert data == pc
            return
        if op == 'LOOP':
            loops.setdefault(pc, data)
        if op == 'END_LOOP':
            loops[data] -= 1
            if loops[data]:
                pc = data
                continue
            del loops[data]
        pc += 1


class TestOdmrTiming(unittest.TestCase):
    def test_clock_selection(self):
        self.assertEqual(select_lockin_divisor(200, 130), 1)
        self.assertEqual(select_lockin_divisor(200, 75), 2)
        self.assertEqual(select_lockin_divisor(200, 40), 3)
        self.assertEqual(select_lockin_divisor(200, 1e-5), 4096)
        t = make_timing(300e6, 5, 99999, 40000, 800)
        self.assertLessEqual(t.acquisition_hz, 99999)
        self.assertEqual(t.acquisition_hz, 300e6 / 3001)
        self.assertEqual(t.frequency_hz, t.acquisition_hz / (2 * t.samples_per_half))
        with self.assertRaises(ValueError):
            make_timing(300e6, 5, 2e6, 1e6)

    def test_mw_control_provides_one_start_per_pair_and_one_closing_edge(self):
        for rate, k in ((20000., 1), (100000., 7), (2e6, 32)):
            t = make_timing(300e6, 5, rate, rate / (2*k), 0, shared_mw=True)
            self.assertEqual(t.delay_ns, 20.)
            self.assertAlmostEqual(t.sample_ticks * 1e8 / t.clock_hz, round(1e8 / rate))
            for n in (1, 3):
                program = lockin_program(t, n, 0, 1, 3, static_mask=16, shared_mw=True)
                events = list(play(program))
                self.assertTrue(all(flags & 8 == 0 for _, flags in events))
                self.assertTrue(all(flags & 17 == 17 for _, flags in events))
                edges = [tick for i, (tick, flag) in enumerate(events)
                         if i and flag & 2 and not (events[i-1][1] & 2)]
                self.assertEqual(len(edges), n + 1)
                self.assertTrue(all(b-a == 2*t.half_ticks for a, b in zip(edges, edges[1:])))
                self.assertEqual(events[-1][1], 17)
                self.assertGreaterEqual(events[-1][0] - edges[-1], t.delay_ticks)
        with self.assertRaisesRegex(ValueError, 'rearm'):
            make_timing(300e6, 5, 2e6, 2e6/8192., 0, shared_mw=True)

    def test_edges_and_flags(self):
        for k in (1, 2, 3, 4, 17, 4096):
            for n in (1, 3):
                for delay in (0, 800):
                    t = make_timing(300e6, 5, 20000, 10000 / k, delay)
                    words = lockin_program(t, n, 0, 1, 3, static_mask=16)
                    self.assertLess(len(words), 24)
                    self.assertTrue(all(w[1] >= 5 for w in words))
                    events = list(play(words))
                    self.assertTrue(all(flags & 17 == 17 for _, flags in events))
                    marker_times = [tick for tick, flags in events if flags & 8]
                    expected = [t.min_ticks + t.delay_ticks + i * t.sample_ticks
                                for i in range(2 * n * k + 1)]
                    self.assertEqual(marker_times, expected)
                    switches = [i for i, (tick, flags) in enumerate(events) if i > 0 and
                                (flags ^ events[i-1][1]) & 2]
                    self.assertEqual([events[i][0] for i in switches],
                                     [t.min_ticks + j*t.half_ticks for j in range(2*n)])
                    self.assertEqual(events[-1][1], 17)


if __name__ == '__main__':
    unittest.main()
