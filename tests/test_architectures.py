"""Every model family listed in the README works, checked on tiny random models."""
from __future__ import annotations

import pytest
import torch
import transformers

from nndbg import Inspector

SIZE = dict(vocab_size=100, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32)
DECODER = dict(SIZE, num_key_value_heads=2, head_dim=8, max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
CAUSAL = {
    "GPT2": dict(vocab_size=100, n_embd=16, n_layer=2, n_head=2, n_positions=64, bos_token_id=1, eos_token_id=2),
    "GPTNeoX": dict(SIZE, max_position_embeddings=64),
    "OPT": dict(vocab_size=100, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, ffn_dim=32,
                word_embed_proj_dim=16, max_position_embeddings=64),
    "Llama": DECODER,
    "Mistral": DECODER,
    "Qwen2": DECODER,
    "Qwen3": DECODER,
    "Gemma": DECODER,
    "Gemma2": dict(DECODER, query_pre_attn_scalar=8),
    "Phi3": DECODER,
}
ENCODERS = {
    "Bert": dict(SIZE, max_position_embeddings=64),
    "Roberta": dict(SIZE, max_position_embeddings=64),
    "DistilBert": dict(vocab_size=100, dim=16, n_layers=2, n_heads=2, hidden_dim=32, max_position_embeddings=64),
}
CLEAN, CORRUPTED = torch.tensor([[5, 6, 7, 8, 9]]), torch.tensor([[5, 16, 7, 8, 9]])


def build(family: str, head: str, config: dict) -> Inspector:
    torch.manual_seed(0)
    model = getattr(transformers, f"{family}{head}")(getattr(transformers, f"{family}Config")(**config))
    return Inspector(model.eval(), device="cpu")


@pytest.mark.parametrize("family", CAUSAL)
def test_language_models(family):
    ins = build(family, "LMHeadModel" if family == "GPT2" else "ForCausalLM", CAUSAL[family])
    assert ins.architecture.n_layers == 2
    lens = ins.lens.logit(CLEAN)
    assert lens.kl[-1].abs().max() < 1e-3  # the last layer is the model's own prediction
    assert ins.patching.causal_trace(CLEAN, CORRUPTED).matrix.shape == (2, 5)
    assert ins.patching.heads(CLEAN, CORRUPTED).matrix.shape == (2, 2)
    assert ins.attention.heads(CLEAN, layer=0) is not None
    assert ins.attribution.integrated_gradients(CLEAN) is not None


@pytest.mark.parametrize("family", ENCODERS)
def test_encoders(family):
    ins = build(family, "Model", ENCODERS[family])
    assert ins.architecture.n_layers == 2
    data = [(torch.randint(3, 99, (6,)), i % 2) for i in range(12)]
    assert len(ins.probing.fit(data, concept="c").layers) >= 2
    assert ins.geometry.layer_similarity([x for x, _ in data], layers=ins.architecture.blocks).similarity.shape == (2, 2)
    assert ins.attention.heads(CLEAN, layer=0) is not None
