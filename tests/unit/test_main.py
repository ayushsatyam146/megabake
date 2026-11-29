from __future__ import annotations

import torch

from megabake.main import main


def test_transformers_cli_dumps_all_graphs(tmp_path, monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=16,
    )
    model = LlamaForCausalLM(config).eval()
    model.config.use_cache = False
    # The CLI compiles the unmodified model with torch.compile; only loading
    # the checkpoint is replaced.
    monkeypatch.setattr("megabake.main._load_causal_lm", lambda *args, **kwargs: model)
    torch._dynamo.reset()

    exit_code = main(
        [
            "transformers",
            "--model-name",
            "fake-model",
            "--device",
            "cpu",
            "--dump-dir",
            str(tmp_path),
            "--dump-compute-graph",
            "--dump-lowering-graph",
            "--dump-region-graph",
        ]
    )

    output_directory = tmp_path / "fake-model"
    assert exit_code == 0
    assert (output_directory / "compute_graph.txt").is_file()
    assert (output_directory / "lowering_graph.txt").is_file()
    assert (output_directory / "region_graph.txt").is_file()


def test_export_cli_turns_json_lists_into_tensors(tmp_path, monkeypatch, capsys):
    (tmp_path / "tiny_export_model.py").write_text(
        "import torch\n\n"
        "class Double(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x * 2\n\n"
        "model = Double()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    exit_code = main(["export", "--callable", "tiny_export_model:model", "--arg", "[[1.0, 2.0]]"])

    assert exit_code == 0
    assert "export: PASS tensor(shape=(1, 2)" in capsys.readouterr().out
