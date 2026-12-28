"""CPU checks of the GLM-5.4 front-unit binding (SGLANG_GLM54_MEGA_FRONT): which slots
it takes, what it hands the kernel, and that its weight blobs are packed once per
physical layer outside stream capture, with the kernel and its launch faked."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia import glm_loop_front_binding as fb
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.quantization.mxfp8_input import attach_mxfp8_input
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

E4M3 = torch.float8_e4m3fn
BF16 = torch.bfloat16


class _FakeFront:
    GRID = 152
    N_COUNTERS = 37
    COUNTER_WORDS = 130
    N_STAMPS = 16

    def __init__(self):
        self.packed = []

    def pack_front_weights(self, w1, s1, w3, s3, w_kc):
        self.packed.append((w1, s1, w3, s3, w_kc))
        return torch.zeros(self.GRID, 8, dtype=torch.uint8)


def _mx_linear(n, k):
    qm = SimpleNamespace(
        mxfp8_dense_backend=SimpleNamespace(
            is_flashinfer_cutlass=lambda: True, is_flashinfer_cutedsl=lambda: False
        ),
        use_marlin=False,
        use_mxfp8=True,
    )
    return SimpleNamespace(
        weight=torch.zeros(n, k, dtype=E4M3),
        weight_scale_inv=torch.zeros(n, k // 32, dtype=torch.uint8),
        quant_method=qm,
    )


def _norm(size):
    norm = RMSNorm(size, eps=1e-5)
    norm.weight = torch.nn.Parameter(torch.ones(size, dtype=BF16), requires_grad=False)
    return norm


def _rotary():
    rot = MRotaryEmbedding.__new__(MRotaryEmbedding)
    torch.nn.Module.__init__(rot)
    rot.cos_sin_cache = torch.zeros(4096, 64, dtype=torch.float32)
    rot.axis_map = torch.tensor([0, 1, 2, 0] * 8)
    rot.is_neox_style = False
    rot.rotary_dim = rot.head_size = 64
    return rot


def _attn(heads=8, skip_topk=True, layer_id=5, qkv_a=None):
    return SimpleNamespace(
        num_local_heads=heads,
        attn_mqa=SimpleNamespace(tp_q_head_num=heads, layer_id=layer_id),
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=192,
        dcp_size=1,
        q_a_norm_mxfp8=True,
        is_nextn=False,
        loop_query_buffer=None,
        fused_qkv_a_proj_with_mqa=qkv_a or _mx_linear(2624, 6144),
        q_b_proj=_mx_linear(heads * 256, 2048),
        w_kc=torch.zeros(heads, 512, 192, dtype=BF16).transpose(1, 2),
        q_a_layernorm=_norm(2048),
        kv_a_layernorm=_norm(512),
        rotary_emb=_rotary(),
        should_run_indexer=lambda prev=None: not skip_topk,
    )


def _hidden(rows):
    h = torch.zeros(rows, 6144, dtype=BF16)
    attach_mxfp8_input(
        h,
        Mxfp8SwizzledInput(
            torch.zeros(rows, 6144, dtype=E4M3),
            torch.zeros(128 * 192, dtype=torch.uint8),
        ),
    )
    return h


def _batch(verify=True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: not verify, is_target_verify=lambda: verify
        )
    )


def _backend():
    be = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    be.kv_fp8_cast_on_write = True
    be.hisparse_coordinator = None
    return be


class TestGlmLoopFrontBinding(CustomTestCase):
    def setUp(self):
        self.front = _FakeFront()
        self.launches = []
        self.kv = torch.zeros(1000, 1, 656, dtype=torch.uint8)
        self.split_ok = True

        def row_write(backend, *, layer, forward_batch, rows, nope_dim, rope_dim, device):
            return SimpleNamespace(
                kv_buffer=self.kv,
                loc=torch.arange(rows, dtype=torch.int64),
                reserved_skip_index=999,
            )

        self.patches = [
            patch.object(fb, "_front_module", return_value=self.front),
            patch.object(fb, "_in_capture_mode", return_value=True),
            patch.object(fb, "_capturing", return_value=False),
            patch.object(fb, "_sm_count", return_value=152),
            patch.object(fb, "_kernel", return_value="kern"),
            patch.object(
                fb, "_launch", side_effect=lambda k, a: self.launches.append((k, a))
            ),
            patch.object(
                dsa_loop, "split_prep_applies", side_effect=lambda *a, **k: self.split_ok
            ),
            patch.object(dsa_loop, "_plain_row_write", side_effect=row_write),
        ]
        for p in self.patches:
            p.start()
        fb._blobs.clear()
        fb._scratch.clear()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        fb._blobs.clear()
        fb._scratch.clear()

    def _prepare(self, attn=None, rows=6, verify=True, hidden=None, positions=None):
        attn = attn or _attn()
        return fb.prepare(
            attn,
            _hidden(rows) if hidden is None else hidden,
            torch.zeros(3, 16, dtype=torch.int64) if positions is None else positions,
            _batch(verify),
            torch.zeros(rows, 2048, dtype=torch.int32),
            backend=_backend(),
        )

    def test_off_by_default(self):
        with envs.SGLANG_GLM54_MEGA_FRONT.override(0):
            self.assertIsNone(self._prepare())
        self.assertEqual(self.launches, [])

    def test_engaged_outputs_and_args(self):
        attn = _attn()
        with envs.SGLANG_GLM54_MEGA_FRONT.override(1):
            res = self._prepare(attn, rows=6)
        self.assertIsNotNone(res)
        q_nope_out, q_pe = res
        self.assertEqual(tuple(q_nope_out.shape), (6, 8, 512))
        self.assertEqual(tuple(q_pe.shape), (6, 8, 64))
        self.assertTrue(q_nope_out.is_contiguous() and q_pe.is_contiguous())
        (kern, args), = self.launches
        self.assertEqual(kern, "kern")
        self.assertEqual(len(args), 20)
        self.assertEqual(args[9], ("i32", 6))  # rows
        self.assertEqual(args[12], ("i32", 656))  # KV row stride in bytes
        self.assertEqual(args[14], ("i64", 999))  # skip_loc
        self.assertEqual(args[16], ("i32", 16))  # positions row stride
        self.assertIs(args[3], attn.q_a_layernorm.weight)
        self.assertIs(args[10], attn.kv_a_layernorm.weight)
        self.assertEqual(args[11].dtype, torch.uint8)
        self.assertEqual(args[11].data_ptr(), self.kv.data_ptr())
        self.assertIs(args[17], attn.rotary_emb.cos_sin_cache)
        self.assertEqual(args[17].dtype, BF16)  # matched to bf16 like stock prep
        self.assertEqual(args[6].data_ptr(), q_nope_out.data_ptr())
        self.assertEqual(args[19].data_ptr(), q_pe.data_ptr())
        self.assertEqual(int(args[7].numel()), 130)  # counters: COUNTER_WORDS
        w1, s1, w3, s3, w_kc = self.front.packed[0]
        self.assertEqual(w1.dtype, torch.uint8)
        self.assertEqual(tuple(w1.shape), (2624, 6144))
        self.assertEqual(tuple(s1.shape), (2624, 192))
        self.assertEqual(tuple(w3.shape), (2048, 2048))
        self.assertEqual(tuple(s3.shape), (2048, 64))
        self.assertIs(w_kc, attn.w_kc)

    def test_blob_packed_once_per_layer_weights(self):
        shared = _mx_linear(2624, 6144)
        a = _attn(qkv_a=shared)
        with envs.SGLANG_GLM54_MEGA_FRONT.override(1):
            self.assertIsNotNone(self._prepare(a, rows=1, verify=False))
            self.assertIsNotNone(self._prepare(a, rows=6))
            self.assertIsNotNone(self._prepare(_attn(), rows=6))
        self.assertEqual(len(self.front.packed), 2)
        self.assertEqual(len(fb._scratch), 1)  # one scratch set per (device, heads)

    def test_capture_without_blob_declines(self):
        with envs.SGLANG_GLM54_MEGA_FRONT.override(1), patch.object(
            fb, "_capturing", return_value=True
        ):
            self.assertIsNone(self._prepare())
        self.assertEqual(self.launches, [])
        self.assertEqual(self.front.packed, [])

    def test_declines(self):
        plain = torch.zeros(6, 6144, dtype=BF16)
        shuffled = _mx_linear(2624, 6144)
        shuffled.weight_scale_inv_shuffled = shuffled.weight_scale_inv
        cases = {
            "indexer slot": dict(attn=_attn(skip_topk=False)),
            "9 rows": dict(rows=9),
            "64 heads": dict(attn=_attn(heads=64)),
            "bf16 hidden": dict(hidden=plain),
            "shuffled weight": dict(attn=_attn(qkv_a=shuffled)),
            "int32 positions": dict(positions=torch.zeros(3, 16, dtype=torch.int32)),
        }
        with envs.SGLANG_GLM54_MEGA_FRONT.override(1):
            for name, kw in cases.items():
                with self.subTest(name):
                    self.assertIsNone(self._prepare(**kw))
            nextn = _attn()
            nextn.is_nextn = True
            self.assertIsNone(self._prepare(nextn))
            self.split_ok = False
            self.assertIsNone(self._prepare())
            self.split_ok = True
            with patch.object(fb, "_in_capture_mode", return_value=False):
                self.assertIsNone(self._prepare())  # eager stays stock
            with patch.object(fb, "_sm_count", return_value=148):
                self.assertIsNone(self._prepare())
        self.assertEqual(self.launches, [])


if __name__ == "__main__":
    unittest.main()
