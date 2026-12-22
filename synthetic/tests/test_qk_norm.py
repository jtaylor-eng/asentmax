"""Verify per-head QK-Norm in SparseGemma2Attention:
1. Scale-invariance of Q/K RMS and gradient flow into q_norm/k_norm weights.
2. Eager vs Triton parity with qk_norm=True (q=3, d=2, NAPE, optional AS scale).
3. Prefill vs incremental DynamicCache decode parity with qk_norm=True across
   softmax, asentmax, wstieltjes, and aswstieltjes.
"""
import math
import sys
from pathlib import Path
import torch
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache

SYNTH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SYNTH_ROOT))

from src.models.architectures.sparse_gemma import SparseGemma2ForCausalLM

CFG_DIR = SYNTH_ROOT.parent / "experiments" / "hf" / "gemma-2-2b"


def make_model(attn_kind: str, qk_norm: bool, impl: str = "triton", device: str = "cuda"):
    cfg = AutoConfig.from_pretrained(str(CFG_DIR))
    kw = dict(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        max_position_embeddings=512,
        sliding_window=512,
        attn_logit_softcapping=None,
        final_logit_softcapping=None,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        apply_rotary=False,
        apply_nape=True,
        qk_norm=qk_norm,
    )
    if attn_kind == "softmax":
        kw.update(entmax_alpha=1.0, attn_implementation="flash_attention_2", use_fast_attn=True, attn_scale_type=None)
    elif attn_kind == "asentmax":
        kw.update(entmax_alpha=1.5, attn_implementation="eager", use_fast_attn=True,
                  attn_scale_type="adapt-softplus-tanh", attn_scale_proj_bias=True, attn_scale_zero_init=0.05)
    elif attn_kind == "wstieltjes":
        kw.update(entmax_alpha=1.0, attn_type="stieltjes", stieltjes_q=3.0, stieltjes_window=2.0,
                  stieltjes_num_iter=30, stieltjes_impl=impl, attn_implementation="eager",
                  use_fast_attn=False, attn_scale_type=None)
    elif attn_kind == "aswstieltjes":
        kw.update(entmax_alpha=1.0, attn_type="stieltjes", stieltjes_q=3.0, stieltjes_window=2.0,
                  stieltjes_num_iter=30, stieltjes_impl=impl, attn_implementation="eager",
                  use_fast_attn=False, attn_scale_type="adapt-softplus-tanh",
                  attn_scale_proj_bias=True, attn_scale_zero_init=0.05)
    else:
        raise ValueError(attn_kind)
    cfg.update(kw)
    torch.manual_seed(0)
    m = SparseGemma2ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    return m


def test_qkn_presence_and_grad():
    m_off = make_model("wstieltjes", qk_norm=False)
    m_on = make_model("wstieltjes", qk_norm=True)
    assert not hasattr(m_off.model.layers[0].self_attn, "q_norm")
    attn = m_on.model.layers[0].self_attn
    assert hasattr(attn, "q_norm") and hasattr(attn, "k_norm")
    assert torch.all(attn.q_norm.weight == 0) and torch.all(attn.k_norm.weight == 0)

    # Scale invariance of RMSNorm at init (weight=0 -> scale=1)
    x = torch.randn(2, 4, 16, 32, device="cuda", dtype=torch.bfloat16)
    y1 = attn.q_norm(x)
    y2 = attn.q_norm(x * 50.0)
    assert (y1 - y2).abs().max().item() < 2e-2, f"scale diff {(y1 - y2).abs().max().item()}"
    rms = y1.float().pow(2).mean(-1).sqrt()
    assert (rms - 1.0).abs().max().item() < 2e-2

    # Gradient flow through all 4 variants
    for kind in ("softmax", "asentmax", "wstieltjes", "aswstieltjes"):
        m = make_model(kind, qk_norm=True)
        m.train()
        ids = torch.randint(0, 64, (2, 32), device="cuda")
        out = m(ids, labels=ids)
        assert torch.isfinite(out.loss), f"{kind}: non-finite loss"
        out.loss.backward()
        for li, layer in enumerate(m.model.layers):
            gq = layer.self_attn.q_norm.weight.grad
            gk = layer.self_attn.k_norm.weight.grad
            assert gq is not None and torch.isfinite(gq).all() and gq.abs().sum() > 0, f"{kind} L{li} bad q_norm grad"
            assert gk is not None and torch.isfinite(gk).all() and gk.abs().sum() > 0, f"{kind} L{li} bad k_norm grad"
    print("PASS test_qkn_presence_and_grad")


def test_triton_vs_eager_qkn():
    for kind in ("wstieltjes", "aswstieltjes"):
        m_tri = make_model(kind, qk_norm=True, impl="triton").eval()
        m_eag = make_model(kind, qk_norm=True, impl="eager").eval()
        m_eag.load_state_dict(m_tri.state_dict())
        ids = torch.randint(0, 64, (2, 64), device="cuda")
        with torch.no_grad():
            o_tri = m_tri(ids).logits.float()
            o_eag = m_eag(ids).logits.float()
        diff = (o_tri - o_eag).abs().max().item()
        assert diff < 5e-2, f"{kind} triton vs eager diff={diff}"
        print(f"PASS test_triton_vs_eager_qkn ({kind}) max_diff={diff:.4e}")


def test_kv_decode_parity_qkn():
    for kind in ("softmax", "asentmax", "wstieltjes", "aswstieltjes"):
        m = make_model(kind, qk_norm=True, impl="triton").eval()
        ids = torch.randint(0, 64, (2, 24), device="cuda")
        with torch.no_grad():
            full_logits = m(ids, use_cache=False).logits[:, -1].float()
            cache = DynamicCache()
            _ = m(ids[:, :-4], past_key_values=cache, use_cache=True)
            for step in range(ids.shape[1] - 4, ids.shape[1]):
                step_out = m(ids[:, step:step+1], past_key_values=cache, use_cache=True)
            dec_logits = step_out.logits[:, -1].float()
        diff = (full_logits - dec_logits).abs().max().item()
        assert diff < 5e-2, f"{kind} kv decode parity diff={diff}"
        print(f"PASS test_kv_decode_parity_qkn ({kind}) max_diff={diff:.4e}")


if __name__ == "__main__":
    test_qkn_presence_and_grad()
    test_triton_vs_eager_qkn()
    test_kv_decode_parity_qkn()
    print("ALL QK-NORM TESTS PASSED")
