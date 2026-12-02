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
