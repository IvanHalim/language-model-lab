import json
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import pytest
from language_model_lab.runner import run_experiment
from language_model_lab.server import create_server


@pytest.fixture
def tiny_run(tmp_path):
    output = tmp_path / "run"
    result = run_experiment(
        output,
        {"kind": "gpt", "context_length": 4, "embedding_dim": 8, "num_layers": 1, "num_heads": 2},
        {"steps": 2, "eval_every": 1, "batch_size": 4},
        verbose=False,
    )
    return output, result


def test_training_files_and_cli_evaluation(tiny_run):
    output, result = tiny_run
    proc = subprocess.run(
        [sys.executable, "-m", "language_model_lab", "evaluate", str(output / "last")],
        capture_output=True,
        text=True,
        check=True,
    )
    actual = json.loads(proc.stdout)
    assert actual["nll"] == pytest.approx(result["test"]["nll"], abs=1e-6)
    assert (output / "best/weights.pt").exists()
    assert (output / "split_manifest.json").exists()
    with pytest.raises(ValueError, match="not empty"):
        run_experiment(output)


def test_api_end_to_end(tiny_run):
    output, _ = tiny_run
    server = create_server(output / "last", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def request(route, payload):
        req = Request(
            base + route, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        with urlopen(req) as response:
            return json.load(response)

    try:
        with urlopen(base) as response:
            assert b"Look inside the next token" in response.read()
        with urlopen(base + "/api/meta") as response:
            assert json.load(response)["model"] == "gpt"
        assert request("/api/tokenize", {"prompt": "The "})["tokens"] == 4
        assert len(request("/api/predict", {"prompt": "The "})["predictions"]) == 12
        assert request("/api/attention", {"prompt": "The "})["available"]
        assert "completion" in request("/api/generate", {"prompt": "The ", "tokens": 5})
        with pytest.raises(HTTPError) as error:
            request("/api/generate", {"tokens": 99999})
        assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            request("/api/tokenize", ["wrong", "shape"])
        assert error.value.code == 400
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_cli_all_offsets_pause_resume_and_external_evaluation(tmp_path):
    source, new = tmp_path / "train.jsonl", tmp_path / "novel.jsonl"
    source.write_text(
        "".join(json.dumps({"text": f"ab cd {i}", "source": f"s{i // 2}"}) + "\n" for i in range(12))
    )
    new.write_text('{"text":"🙂"}\n', encoding="utf-8")
    out = tmp_path / "cli"

    def cli(*args, check=True):
        return subprocess.run(
            [sys.executable, "-m", "language_model_lab", *map(str, args)],
            capture_output=True,
            text=True,
            check=check,
        )

    cli(
        "train",
        "--output",
        out,
        "--corpus",
        source,
        "--group-by",
        "source",
        "--mode",
        "sequence",
        "--sequence-layout",
        "all_offsets",
        "--batch-size",
        2,
        "--context-length",
        4,
        "--steps",
        12,
        "--max-targets",
        21,
        "--stop-after",
        1,
    )
    assert (out / "training.pt").is_file() and not (out / "metrics.json").exists()
    cli("resume", out)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["work"]["predicted_targets"] == 21
    assert metrics["training_config"]["sequence_layout"] == "all_offsets"
    actual = json.loads(cli("evaluate", out / "last", "--corpus", source).stdout)
    assert actual["total_nll"] == metrics["test"]["total_nll"]
    external = json.loads(cli("evaluate-external", out / "last", "--corpus", new).stdout)
    assert external["documents"] == 1 and external["unknown_character_rate"] == 1
    assert external["bits_per_byte"] is None
    probe = json.loads(cli("positions", out / "last", "--corpus", source, "--keep", 2).stdout)
    assert (
        probe["split"] == "validation"
        and probe["groups"]["all"]["targets"] == metrics["validation"]["token_count"]
    )
    assert cli("evaluate", out / "last", "--corpus", new, check=False).returncode != 0
