"""The reference cache must not mix CFG halves, paired targets, masks, or updates."""

import unittest

import torch

from repro.paired_cache import ReferenceCache, edited_cross, edited_self
from repro.paired_fast import cross_attention, self_attention, _sdpa


class PairedCache(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3025)
        self.full = [torch.randn(12, 3, 64, 8) for _ in range(3)]
        # Both arms in a fixed slot share their normal and normal text.
        for x in self.full:
            x[3] = x[0]
            x[9] = x[6]
        self.select = [0, 2, 5, 6, 8, 11]
        self.short = [x[self.select] for x in self.full]
        self.s = 8**-0.5
        self.t = torch.rand(2, 1, 1, 64) < 0.19
        self.t[1] = True
        self.r = torch.arange(64)[None, None, None, :] < torch.tensor([5, 9])[:, None, None, None]

    def check_attention(self, early):
        q, k, v = self.full
        tg = self.t.transpose(-1, -2) if early else (torch.rand(2, 1, 64, 1) < 0.45)
        expected = self_attention(q, k, v, self.s, early, self.r, self.t, tg)[self.select]
        ids = [1, 4, 7, 10]
        if early:
            x = _sdpa(q[ids], k[ids], v[ids], self.s, self.r.repeat(2, 1, 1, 1))
            source = x.unflatten(0, (2, 2)).transpose(0, 1)
            keep = None
        else:
            source = torch.zeros(2, 16, 2, 2, 3, 8)
            for i, n in enumerate((5, 9)):
                idx = [1 + 3 * i, 7 + 3 * i]
                source[i, :n] = torch.stack([k[idx], v[idx]])[:, :, :, :n].permute(3, 0, 1, 2, 4)
            keep = self.r[..., :16]
        y = edited_self(*self.short, self.s, early, self.t, tg, source, keep)
        torch.testing.assert_close(y, expected, rtol=2e-5, atol=2e-6)

    def test_nearest_reference_may_be_empty(self):
        self.r[0] = False
        self.check_attention(True)

    def test_compact_padded_key_value(self):
        self.check_attention(False)

    def test_target_only_text_gain(self):
        gain = torch.ones((2, 1, 64, 64))
        gain[0, :, :11, 3] = 100
        gain[1, :, 14:, 6:9] = 100
        y = edited_cross(*self.short, self.s, gain)
        expected = cross_attention(*self.full, self.s, gain)[self.select]
        torch.testing.assert_close(y, expected, rtol=2e-5, atol=2e-6)

    def test_reference_cache_budget_and_eviction(self):
        cache = ReferenceCache(8 / 2**30)

        def frame():
            return [{3: torch.ones(1, dtype=torch.float32)}]

        first = cache.get("a", frame)
        cache.get("b", frame)
        self.assertIs(cache.get("a", frame), first)
        cache.get("c", frame)
        self.assertEqual((cache.hits, cache.misses, cache.bytes), (1, 3, 8))
        self.assertEqual(list(cache.entries), ["a", "c"])
        cache.get("oversize", lambda: [{4: torch.ones(3)}])
        self.assertLessEqual(cache.bytes, cache.limit)
        self.assertNotIn("oversize", cache.entries)
