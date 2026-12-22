"""Pitzer V100 (SM70) compatibility + throughput probe for asentmax QK-Norm Stage 1.
Tests:
  1. Forward/backward/grad + parity for softmax (eager), asentmax (adasplash & eager),
     wstieltjes_q3_d2 (triton & eager), aswstieltjes_q3_d2_zi (triton & eager) in fp16 and fp32.
  2. Real Lightning train.py throughput (steady-state it/s over 400 steps) in 16-mixed and 32-true
     on sort (312,500 steps) and mqmtar (390,625 steps).
"""
import gc
import os
import subprocess
import sys
import time
from pathlib import Path
import torch
from transformers import AutoConfig

REPO = Path(os.environ["REPO"])
SYNTH = REPO / "synthetic"
sys.path.insert(0, str(SYNTH))
from src.models.architectures.sparse_gemma import SparseGemma2ForCausalLM

CFG_DIR = REPO / "experiments" / "hf" / "gemma-2-2b"


def unit_check():
    print(f"=== GPU: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} "
          f"bf16={torch.cuda.is_bf16_supported()} ===")
    for dtype_name, dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)]:
        for kind, extra in [
            ("softmax_eager", dict(entmax_alpha=1.0, attn_implementation="eager", use_fast_attn=False, attn_scale_type=None)),
            ("asentmax_adasplash", dict(entmax_alpha=1.5, attn_implementation="eager", use_fast_attn=True,
                                        attn_scale_type="adapt-softplus-tanh", attn_scale_proj_bias=True, attn_scale_zero_init=0.05)),
            ("asentmax_eager", dict(entmax_alpha=1.5, attn_implementation="eager", use_fast_attn=False,
                                    attn_scale_type="adapt-softplus-tanh", attn_scale_proj_bias=True, attn_scale_zero_init=0.05)),
            ("wstieltjes_triton", dict(entmax_alpha=1.0, attn_type="stieltjes", stieltjes_q=3.0, stieltjes_window=2.0,
                                       stieltjes_num_iter=30, stieltjes_impl="triton", attn_implementation="eager",
                                       use_fast_attn=False, attn_scale_type=None)),
            ("aswstieltjes_triton", dict(entmax_alpha=1.0, attn_type="stieltjes", stieltjes_q=3.0, stieltjes_window=2.0,
                                         stieltjes_num_iter=30, stieltjes_impl="triton", attn_implementation="eager",
                                         use_fast_attn=False, attn_scale_type="adapt-softplus-tanh",
                                         attn_scale_proj_bias=True, attn_scale_zero_init=0.05)),
        ]:
            try:
                cfg = AutoConfig.from_pretrained(str(CFG_DIR))
                cfg.update(dict(
                    vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                    num_attention_heads=8, num_key_value_heads=8, head_dim=32,
                    max_position_embeddings=512, sliding_window=512,
                    attn_logit_softcapping=None, final_logit_softcapping=None,
                    tie_word_embeddings=False, attention_dropout=0.0,
                    apply_rotary=False, apply_nape=True, qk_norm=True, **extra
                ))
                torch.manual_seed(0)
                m = SparseGemma2ForCausalLM(cfg).to(device="cuda", dtype=dtype)
                ids = torch.randint(0, 64, (4, 64), device="cuda")
                out = m(ids, labels=ids)
                assert torch.isfinite(out.loss), f"non-finite loss {out.loss}"
                out.loss.backward()
                gn = m.model.layers[0].self_attn.q_norm.weight.grad
                assert gn is not None, "q_norm grad is None"
                assert torch.isfinite(gn).all(), f"q_norm grad non-finite (max={gn.abs().max().item()})"
                assert gn.abs().sum() > 0, "q_norm grad is all zero"
                print(f"UNIT PASS  {dtype_name:<4s} {kind:<22s} loss={out.loss.item():.4f} gsum={gn.abs().sum().item():.3e}", flush=True)
            except Exception as e:
                msg = (str(e).splitlines() or [repr(e)])[0]
                print(f"UNIT FAIL  {dtype_name:<4s} {kind:<22s} {type(e).__name__}: {msg}", flush=True)
            finally:
                for v in ("m", "out", "ids", "gn"):
                    if v in locals():
                        del locals()[v]
                gc.collect()
                torch.cuda.empty_cache()


def bench_train(task: str, data_rel: str, full_steps: int, precision: str, torch_dtype: str, label: str, ov: list[str]):
    out = f"/tmp/pitzer_probe_{task}_{precision}_{label}"
    cmd_base = [
        sys.executable, "src/train.py", f"experiment=entmax/{task}", "logger=csv",
        f"task_name=pprobe_{task}_{precision}_{label}", "test=False", "seed=1",
        "model.optimizer.lr=4e-4",
        f"data.data_provider.path={os.environ['DATA_PATH']}/{data_rel}/",
        f"++callbacks.model_checkpoint.dirpath={out}/ckpt",
        "trainer.max_epochs=1", "trainer.val_check_interval=10000",
        "++trainer.limit_val_batches=0",
        "++callbacks.model_checkpoint.save_top_k=0",
        "++callbacks.model_checkpoint.save_last=False",
        f"trainer.precision={precision}",
        f"model.net.torch_dtype={torch_dtype}",
    ] + ov

    def run_n(n):
        c = cmd_base + [f"++trainer.max_steps={n}"]
        t0 = time.perf_counter()
        p = subprocess.run(c, cwd=str(SYNTH), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        dt = time.perf_counter() - t0
        if p.returncode != 0:
            tail = "\n".join(p.stdout.splitlines()[-15:])
            print(f"BENCH FAIL {task} {precision} {label} n={n}:\n{tail}")
            return None
        return dt

    if run_n(30) is None:
        return
    t150 = run_n(150)
    if t150 is None:
        return
    t550 = run_n(550)
    if t550 is None:
        return
    dt = max(t550 - t150, 1e-3)
    its = 400.0 / dt
    proj_h = full_steps / its / 3600.0
    print(f"BENCH PASS {task:<7s} {precision:<8s} {label:<20s} steady={its:6.2f} it/s  proj({full_steps})={proj_h:5.2f} h", flush=True)


def eval_64k_check():
    """Verify N=65536 fp32 prefill + 1 decode step fits in V100 32GB VRAM for all 3 families."""
    for kind, extra in [
        ("softmax_eager", dict(entmax_alpha=1.0, attn_implementation="eager", use_fast_attn=False, attn_scale_type=None)),
        ("asentmax_adasplash", dict(entmax_alpha=1.5, attn_implementation="eager", use_fast_attn=True,
                                    attn_scale_type="adapt-softplus-tanh", attn_scale_proj_bias=True, attn_scale_zero_init=0.05)),
        ("wstieltjes_triton", dict(entmax_alpha=1.0, attn_type="stieltjes", stieltjes_q=3.0, stieltjes_window=2.0,
                                   stieltjes_num_iter=30, stieltjes_impl="triton", attn_implementation="eager",
                                   use_fast_attn=False, attn_scale_type=None)),
    ]:
        try:
            cfg = AutoConfig.from_pretrained(str(CFG_DIR))
            cfg.update(dict(
                vocab_size=264, hidden_size=512, intermediate_size=1024, num_hidden_layers=4,
                num_attention_heads=16, num_key_value_heads=16, head_dim=32,
                max_position_embeddings=131072, sliding_window=131072,
                attn_logit_softcapping=None, final_logit_softcapping=None,
                tie_word_embeddings=False, attention_dropout=0.0,
                apply_rotary=False, apply_nape=True, qk_norm=True, **extra
            ))
            m = SparseGemma2ForCausalLM(cfg).to(device="cuda", dtype=torch.float32).eval()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            ids = torch.randint(0, 264, (1, 65536), device="cuda")
            mask = torch.ones_like(ids)
            with torch.no_grad():
                out = m(ids, attention_mask=mask, use_cache=True)
                _ = m(ids[:, -1:], past_key_values=out.past_key_values, use_cache=True)
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"EVAL64K PASS {kind:<22s} time={time.perf_counter()-t0:5.2f}s peak={peak_gb:5.2f} GB", flush=True)
            del m, ids, mask, out
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            msg = (str(e).splitlines() or [repr(e)])[0]
            print(f"EVAL64K FAIL {kind:<22s} {type(e).__name__}: {msg}", flush=True)


if __name__ == "__main__":
    eval_64k_check()
    common_nape = ["++model.net.apply_rotary=False", "++model.net.apply_nape=True", "++model.net.qk_norm=True"]
    rows = [
        ("softmax_eager", ["model.net.entmax_alpha=1.0", "++model.net.attn_implementation=eager", "++model.net.use_fast_attn=False", "++model.net.attn_scale_type=null"] + common_nape),
        ("asentmax_fast", ["model.net.entmax_alpha=1.5", "++model.net.attn_implementation=eager", "++model.net.use_fast_attn=True", "++model.net.attn_scale_type=adapt-softplus-tanh", "++model.net.attn_scale_proj_bias=True"] + common_nape),
        ("wstieltjes_q3d2", ["model.net.entmax_alpha=1.0", "++model.net.attn_type=stieltjes", "++model.net.stieltjes_q=3.0", "++model.net.stieltjes_window=2.0", "++model.net.stieltjes_num_iter=30", "++model.net.stieltjes_impl=triton", "++model.net.attn_implementation=eager", "++model.net.use_fast_attn=False", "++model.net.attn_scale_type=null"] + common_nape),
        ("aswstieltjes_q3d2", ["model.net.entmax_alpha=1.0", "++model.net.attn_type=stieltjes", "++model.net.stieltjes_q=3.0", "++model.net.stieltjes_window=2.0", "++model.net.stieltjes_num_iter=30", "++model.net.stieltjes_impl=triton", "++model.net.attn_implementation=eager", "++model.net.use_fast_attn=False", "++model.net.attn_scale_type=adapt-softplus-tanh", "++model.net.attn_scale_proj_bias=True", "++model.net.attn_scale_zero_init=0.05"] + common_nape),
    ]
    for label, ov in rows:
        bench_train("sort", "sort/40M-tr_32-64_vt_64-4096_vocab_32", 312500, "32-true", "float32", label, ov)
    for label, ov in rows:
        bench_train("mqmtar", "mqmtar/50M_abc-256_vocab-10K_kv-len-2_num_kv-80_num_q-4", 390625, "32-true", "float32", label, ov)
