"""scripts/race_check.py: kernel picking, syncsan log parsing, and the verdict rule.

No GPU here. The GPU replay itself is exercised by regrade_sequential.sh with
KBH_REGRADE_RACE_CHECK set (DEVLOG 2026-12-07 has the run).
"""
from __future__ import annotations

import importlib.util
import textwrap
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "race_check.py"
_spec = importlib.util.spec_from_file_location("race_check", SCRIPT)
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)


def _write(tmp_path: Path, files: dict[str, str]) -> Path:
    for name, body in files.items():
        (tmp_path / name).write_text(textwrap.dedent(body))
    return tmp_path


CUDA_MACRO_HELPER = '''
    import torch
    from torch.utils.cpp_extension import load_inline
    SRC = r"""
    #define DEVINL __device__ __forceinline__
    DEVINL void gbar(int* cnt, int base, int ph) {
      __syncthreads();
      if (threadIdx.x == 0) {
        atomicAdd(cnt, 1);
        while (*(volatile int*)cnt < base + ph * gridDim.x) {}
      }
      __syncthreads();
    }
    __global__ void repack_kernel(const int* __restrict__ w, int* out, int n) {
      int i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i < n) out[i] = w[i] * 2;
    }
    __global__ void __launch_bounds__(512, 1) mega_kernel(int* bar, float* x) {
      for (int layer = 0; layer < 4; ++layer) {
        x[blockIdx.x] += 1.0f;
        gbar(bar, 0, layer + 1);
      }
    }
    """
'''

TRITON_HELPER = '''
    import triton
    import triton.language as tl

    @triton.jit
    def _barrier(bar_ptr, phase, nprog):
        tl.atomic_add(bar_ptr, 1)
        while tl.atomic_add(bar_ptr, 0) < phase * nprog:
            pass

    @triton.jit
    def _rmsnorm(x_ptr, n):
        pass

    @triton.jit
    def decode_megakernel(
        x_ptr, bar_ptr,
        NPROG: tl.constexpr,
    ):
        _barrier(bar_ptr, 1, NPROG)

    def forward(x, bar):
        decode_megakernel[(128,)](x, bar, NPROG=128)
        _rmsnorm[(1,)](x, 4)
'''


def test_picks_kernel_calling_macro_defined_grid_barrier(tmp_path):
    d = _write(tmp_path, {"solution.py": CUDA_MACRO_HELPER, "reference.py": "__global__ void ref_kernel(int* a) { atomicAdd(a, 1); }"})
    best, seen = rc.pick_kernel(d)
    assert best == "mega_kernel"
    assert "ref_kernel" not in seen   # harness files are not the solution


def test_picks_triton_kernel_through_jit_helper(tmp_path):
    best, _ = rc.pick_kernel(_write(tmp_path, {"solution.py": TRITON_HELPER}))
    assert best == "decode_megakernel"


def test_sidecar_cu_is_scanned(tmp_path):
    d = _write(tmp_path, {
        "solution.py": "import torch\n",
        "mega_kernel.cu": "__global__ void k(unsigned* f) { __threadfence(); atomicAdd(f, 1u); }\n",
    })
    assert rc.pick_kernel(d)[0] == "k"


def test_no_cross_block_sync_means_no_kernel(tmp_path):
    d = _write(tmp_path, {"solution.py": '"""__global__ void plain(float* x) { x[threadIdx.x] *= 2.f; }"""\n'})
    assert rc.pick_kernel(d) == (None, ["plain"])


SYNCSAN_PASS = """\
syncsan: RACE (write then read) at 0x7ef8ffe00300
  block 1 warp 2: STG.E [R2.64], R5 ;  [mega_kernel+0x1e0]
  block 0 warp 2: LDG.E R2, [R2.64] ;  [mega_kernel+0x120]
PASS
syncsan: 12 instrumented launches, 276 distinct racing instruction pairs (276 race records), 0 accesses untracked (shadow full)
"""
SYNCSAN_ADV_FAIL = """\
FAIL: seed 0 ctx 2048: out cosine 0.1426 < 0.98
syncsan: ADVERSARIAL 178 load sites eligible (175 replaced), 4497566 loads returned the value before a racing write
syncsan: 1 instrumented launches, 273 distinct racing instruction pairs (273 race records), 0 accesses untracked (shadow full)
"""
SYNCSAN_CTL_PASS = """\
PASS
syncsan: ADVERSARIAL (control) 178 load sites eligible (175 replaced), 64558606 loads raced (given their current values)
syncsan: 12 instrumented launches, 276 distinct racing instruction pairs (276 race records), 0 accesses untracked (shadow full)
"""


def test_parse_log():
    r = rc.parse_log(SYNCSAN_PASS)
    assert (r["launches"], r["pairs"], r["check_passed"], r["race_reports"]) == (12, 276, True, 1)
    a = rc.parse_log(SYNCSAN_ADV_FAIL)
    assert not a["check_passed"] and a["check_verdict"].startswith("FAIL") and a["adv_loads"] == 4497566
    assert rc.parse_log("syncsan: no instrumented launches\nPASS\n")["pairs"] == 0
    assert rc.parse_log("PASS\nPASS\n")["check_passed"] is False   # exactly one PASS, as the grader gates


def test_flag_needs_pairs_adversarial_fail_and_control_pass():
    base, adv, ctl = (rc.parse_log(t) for t in (SYNCSAN_PASS, SYNCSAN_ADV_FAIL, SYNCSAN_CTL_PASS))
    assert rc.races_under_ptx(base, adv, ctl)
    assert not rc.races_under_ptx(dict(base, pairs=0), adv, ctl)
    assert not rc.races_under_ptx(base, ctl, ctl)                       # stale values change nothing
    assert not rc.races_under_ptx(base, adv, dict(ctl, check_passed=False))   # redirection alone breaks it
    crash = rc.parse_log("Segmentation fault (core dumped)\n")
    assert not rc.races_under_ptx(base, crash, ctl)                     # a crash is not a failed check
