"""Fused inference must agree with the published branch order, masking, and CFG gain."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

import torch
from triag.mca_p2p import McaControlReplace
from repro.paired_fast import self_attention, cross_attention, gates, _sdpa
from repro.pair_replay import within_tolerance


class FusedAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(606)
        self.h = 2
        self.d = 8
        self.scale = self.d**-0.5
        self.source = (torch.rand(2, 1, 32, 32) > 0.8).float()
        self.source[0, :, ::4, ::4] = 0  # empty only after nearest-neighbor projection
        self.target = (torch.rand(2, 1, 32, 32) > 0.86).float()
        self.eq = torch.ones(2, 13)
        self.eq[0, 3] = 100
        self.eq[1, 7:10] = 100
        self.level = gates(self.source, self.target, self.eq)[64]

    def native(self, q, k, v, step, cross):
        result = torch.empty_like(q)
        for i in range(2):
            slots = [3 * i + j for j in range(3)] + [6 + 3 * i + j for j in range(3)]
            with redirect_stdout(StringIO()):
                editor = McaControlReplace(
                    [],
                    None,
                    [0, 1, 2, 3],
                    0.1,
                    (0.4, 0.8),
                    self.eq[i : i + 1],
                    start_step=4,
                    end_step=50,
                    start_layer=9,
                    end_layer=16,
                    mask_s=self.source[i, 0],
                    mask_t=self.target[i, 0],
                )
            editor.cur_step = step
            editor.cur_att_layer = 2 * 11 + int(cross)
            x, y, z = [t[slots].flatten(0, 1) for t in (q, k, v)]
            sim = (x @ y.transpose(-1, -2)) * self.scale
            out = editor.forward(x, y, z, sim, sim.softmax(-1), cross, "up", self.h, scale=self.scale)
            result[slots] = out.view(6, 64, self.h, self.d).transpose(1, 2)
        return result

    def test_early_and_decoder_with_two_unrelated_masks(self):
        q, k, v = [torch.randn(12, self.h, 64, self.d) for _ in range(3)]
        src, pool, tgt, area, _ = self.level
        for early in (False, True):
            output = self_attention(
                q,
                k,
                v,
                self.scale,
                early,
                src if early else pool,
                tgt,
                tgt.transpose(-1, -2) if early else area,
            )
            ref = self.native(q, k, v, 2 if early else 36, False)
            torch.testing.assert_close(output, ref, rtol=2e-5, atol=2e-6)

    def test_gain_changes_only_conditional_target_of_its_own_item(self):
        q = torch.randn(12, self.h, 64, self.d)
        k, v = [torch.randn(12, self.h, 13, self.d) for _ in range(2)]
        expected = self.native(q, k, v, 20, True)
        y = cross_attention(q, k, v, self.scale, self.level[-1])
        torch.testing.assert_close(y, expected, rtol=2e-5, atol=2e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA smoke")
    def test_masked_sdpa_alias_matches_stock_cuda(self):
        for n, d in ((64, 160), (256, 160), (1024, 80), (4096, 40)):
            q, k, v = [
                torch.randn(4, n, 8, d, dtype=torch.half, device="cuda").transpose(1, 2)
                for _ in range(3)
            ]
            mask = torch.rand(4, 1, 1, n, device="cuda") > 0.8
            bias = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(~mask, -torch.inf)
            expected = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, scale=0.17
            )
            output = _sdpa(q, k, v, 0.17, mask)
            torch.testing.assert_close(expected, output, rtol=0, atol=0)

    def test_small_defect_drift_is_not_hidden_by_background(self):
        self.assertTrue(within_tolerance(dict(mae=0.1, inside=0.5, p99=1)))
        self.assertFalse(within_tolerance(dict(mae=0.01, inside=10, p99=0)))
        self.assertFalse(within_tolerance(dict(mae=0.01, inside=0.5, p99=4)))


if __name__ == "__main__":
    unittest.main()
