from __future__ import annotations

import pytest
import torch

from nndbg import Inspector, cli, load_result


class WordTokenizer:
    """One token per character; enough of the HuggingFace interface for the CLI."""

    pad_token_id = eos_token_id = 0

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) % 100 for c in text]}

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def decode(self, ids, **kwargs):
        return "".join(f"t{i}" for i in ids)


@pytest.fixture
def loaded(tiny_transformer, monkeypatch):
    inspector = Inspector(tiny_transformer, WordTokenizer(), device="cpu")
    monkeypatch.setattr(cli, "_load", lambda args: inspector)


@pytest.mark.parametrize(
    "command",
    [
        ["planes"],
        ["summary", "m"],
        ["layers", "m", "--pattern", "mlp$"],
        ["lens", "m", "abc"],
        ["attribute", "m", "abc", "--target", "x"],
        ["trace", "m", "abc", "abd"],
        ["trace", "m", "abc", "abd", "--by", "head", "--metric", "logit_diff", "--target", "x", "--foil", "y"],
        ["trace", "m", "abc", "abd", "--fast"],
    ],
)
def test_commands_run(loaded, command, capsys):
    assert cli.main(command) == 0
    assert capsys.readouterr().out or command[0] == "summary"


def test_outputs_are_saved(loaded, tmp_path):
    json_file, png = tmp_path / "r.json", tmp_path / "r.png"
    assert cli.main(["lens", "m", "abc", "-o", str(json_file), "-o", str(png)]) == 0
    assert load_result(json_file).tokens == ["t97", "t98", "t99"]
    assert png.stat().st_size > 0


def test_errors_are_one_line(loaded, capsys):
    assert cli.main(["trace", "m", "abc", "abcd"]) == 1
    assert "same number of tokens" in capsys.readouterr().err
    assert cli.main(["lens", "m", "abc", "-o", "x.exe"]) == 1
    assert "x.exe" in capsys.readouterr().err


def test_generation_with_a_tokenizer(tiny_transformer):
    ins = Inspector(tiny_transformer, WordTokenizer(), device="cpu")
    vector = ins.steering.fit(["ab", "cd"], ["ef", "gh"], layer="transformer.h.0")
    plain, zero = (ins.steering.generate("abc", vector, scale=s, max_new_tokens=5) for s in (0.0, 0))
    assert plain == zero
    ids = torch.tensor([[97, 98, 99]])
    with torch.no_grad():
        expected = tiny_transformer.generate(ids, max_new_tokens=5, do_sample=False, pad_token_id=0)
    assert plain == WordTokenizer().decode(expected[0, 3:].tolist())
