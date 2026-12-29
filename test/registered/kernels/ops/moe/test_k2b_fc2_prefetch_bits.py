"""K2b (mk-2) MXFP8 decode MoE: the bit-exact fc2_prefetch switches against the served value 4.

  | 256    moek-1 C1: FC2 run-ahead (SGLANG_MOEK_C1)
  | 32768  moek-2 T1: n_tok-guarded MXFP8 FC1 epilogue (SGLANG_MOEK2_T1)

Random MXFP8 experts at GLM-5.4's TP16 (I 128) and TP8 (I 256) shapes. Per case: every arm's outputs equal arm 4
bitwise in eager mode, eager repeats are stable, and a CUDA-graph replay equals eager. Then the env gates in
flashinfer_trtllm (off -> 4, C1 -> 260, T1 -> 32772, both -> 33028) and the set_internal_state keys.
Adapted from moek-1's check_c1.py (campaign)."""

import os
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=600, stage="base-b", runner_config="1-gpu-small")

E, TOPK, H = 256, 8, 6144
SERVED, C1, T1 = 4, 256, 32768
# (I, arms): TP16 every combination, TP8 the T1 arm (C1 alone was checked on v7.6c, moek-1 check_c1).
ARMS = {128: (SERVED | T1, SERVED | C1 | T1), 256: (SERVED | T1,)}
ROWS = {128: (1, 2, 3, 5, 6, 8, 9, 12, 16), 256: (4, 8, 12, 16)}


def _supported():
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 10


class TestK2bFc2PrefetchBits(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = torch.device("cuda")
        cls.g = torch.Generator(device=cls.dev)

    def _e4m3(self, shape, seed):
        self.g.manual_seed(seed)
        return torch.randn(shape, generator=self.g, device=self.dev).to(torch.float8_e4m3fn)

    def _sf(self, shape, seed):
        self.g.manual_seed(seed)
        return torch.randint(118, 125, shape, generator=self.g, device=self.dev).to(torch.uint8)

    def _weights(self, inter, s):
        return (
            self._e4m3((E, 2 * inter, H), s + 1),
            self._sf((E, 2 * inter, H // 32), s + 3),
            self._e4m3((E, H, inter), s + 2),
            self._sf((E, H, inter // 32), s + 4),
            self._e4m3((2 * inter, H), s + 5),
            self._sf((2 * inter, H // 32), s + 7),
            self._e4m3((H, inter), s + 6),
            self._sf((H, inter // 32), s + 8),
        )

    @staticmethod
    def _run(x, gate, bias, w, pf):
        from sglang.kernels.ops.moe import fp8_block_decode_moe as m

        return m.fp8_block_decode_moe_router_k2b(
            x, gate, bias, *w, top_k=TOPK, renormalize=True, routed_scaling_factor=2.5,
            apply_scale=True, fc2_prefetch=pf,
        )

    def _eager(self, x, gate, bias, w, pf):
        outs = []
        for _ in range(3):
            o = self._run(x, gate, bias, w, pf)
            torch.cuda.synchronize()
            outs.append([t.clone() for t in o])
        stable = all(torch.equal(a, b) for o in outs[1:] for a, b in zip(outs[0], o))
        return outs[0], stable

    def _graph(self, x, gate, bias, w, pf):
        xs = x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._run(xs, gate, bias, w, pf)  # JIT outside the capture
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            o = self._run(xs, gate, bias, w, pf)
        res = []
        for _ in range(2):
            gr.replay()
            torch.cuda.synchronize()
            res.append([t.clone() for t in o])
        return res

    @unittest.skipUnless(_supported(), "requires an SM100-family GPU")
    def test_bits_are_exact(self):
        bad = []
        for inter, arms in ARMS.items():
            w = self._weights(inter, 110)
            for rows in ROWS[inter]:
                self.g.manual_seed(11 + rows)
                gate = (torch.randn(E, H, generator=self.g, device=self.dev) * 0.02).to(torch.bfloat16)
                bias = (torch.randn(E, generator=self.g, device=self.dev) * 0.01).float()
                x = torch.randn(rows, H, generator=self.g, device=self.dev).to(torch.bfloat16)
                ref, ref_stable = self._eager(x, gate, bias, w, SERVED)
                if not ref_stable:
                    bad.append((inter, rows, SERVED, "eager repeat"))
                for pf in arms:
                    got, stable = self._eager(x, gate, bias, w, pf)
                    eq = [torch.equal(a, b) for a, b in zip(ref, got)]
                    geq = all(torch.equal(a, b) for o in self._graph(x, gate, bias, w, pf) for a, b in zip(got, o))
                    print(f"[k2b-bits] I {inter} rows {rows:2d} pf {pf}: =={SERVED} {eq} eager-repeat {stable} "
                          f"graph==eager {geq}", flush=True)
                    if not (all(eq) and stable and geq):
                        bad.append((inter, rows, pf, eq, stable, geq))
        self.assertEqual(bad, [])

    def test_env_gates(self):
        # the quantization package first, as a server imports it (flashinfer_trtllm alone is circular)
        import sglang.srt.layers.quantization  # noqa: F401
        from sglang.srt.environ import envs
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as ft

        got = {}
        for c1 in (0, 1):
            for t1 in (0, 1):
                with envs.SGLANG_MOEK_C1.override(c1), envs.SGLANG_MOEK2_T1.override(t1):
                    got[(c1, t1)] = ft._moek_c1_fc2_prefetch()
        self.assertEqual(
            got,
            {(0, 0): SERVED, (1, 0): SERVED | C1, (0, 1): SERVED | T1, (1, 1): SERVED | C1 | T1},
        )
        src = open(
            os.path.join(
                os.path.dirname(ft.__file__), "../../../managers/scheduler_components/internal_state.py"
            )
        ).read()
        self.assertIn('"moek_c1": _UpdateHandler(self._validate_moek_c1, self._apply_moek_c1)', src)
        self.assertIn('"moek2_t1": _UpdateHandler(self._validate_moek_c1, self._apply_moek2_t1)', src)


if __name__ == "__main__":
    unittest.main()
