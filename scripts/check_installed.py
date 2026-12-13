"""Exercise an installed wheel's console entry point and packaged assets against the project demos."""

import argparse
from hashlib import sha256
from importlib.metadata import distribution
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen, Request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    demo = root / "examples/demo_checkpoint"
    release = distribution("language-model-lab")
    cli = shutil.which("lmlab", path=str(Path(sys.executable).parent))
    if not cli:
        raise ValueError("Install the project wheel in this interpreter's environment.")
    assets = Path(release.locate_file("language_model_lab/assets"))
    expected = root / "src/language_model_lab/assets"
    digests = {}
    for p in sorted(expected.iterdir()):
        if p.is_file():
            installed = (assets / p.name).read_bytes()
            if installed != p.read_bytes():
                raise ValueError(f"Installed asset differs: {p.name}")
            digests[p.name] = sha256(installed).hexdigest()
    with TemporaryDirectory() as outside:

        def run(*arguments):
            return subprocess.run(
                [cli, *map(str, arguments)],
                cwd=outside,
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout

        baseline = json.loads(run("baseline", "--order", 3))
        legacy = json.loads(run("evaluate", demo))
        chapters = json.loads(run("evaluate", root / "examples/alice_checkpoint", "--corpus", "@alice"))
        external = json.loads(run("evaluate-external", demo, "--corpus", "@alice"))
        probe = json.loads(run("positions", demo, "--keep", 16, "--split", "test"))
        sample = run(
            "generate", root / "examples/sequence_checkpoint", "--prompt", "The library", "--tokens", 24
        )
        reference = json.loads((root / "examples/demo_metrics.json").read_text(encoding="utf-8"))
        assert math.isclose(legacy["nll"], reference["test"]["nll"], abs_tol=1e-5)
        assert (
            external["documents"] == 167
            and external["unknown_count"] == 1210
            and external["bits_per_byte"] is None
        )
        assert probe["groups"]["all"]["targets"] == 6023 and sample.startswith("The library")
        server = subprocess.Popen(
            [cli, "serve", str(demo), "--port", "0"], cwd=outside, stdout=subprocess.PIPE, text=True
        )
        try:
            message = server.stdout.readline().strip()
            base = next(word for word in message.split() if word.startswith("http://127.0.0.1:"))
            with urlopen(base, timeout=10) as response:
                assert b"Look inside the next token" in response.read()
            request = Request(
                base + "/api/predict",
                data=b'{"prompt":"The library"}',
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=10) as response:
                predictions = json.load(response)["predictions"]
                assert len(predictions) == 12
        finally:
            server.terminate()
            server.wait(timeout=10)
    result = {
        "version": release.version,
        "asset_sha256": digests,
        "field_trigram_test_nll": baseline["test"]["nll"],
        "demo_test_nll": legacy["nll"],
        "carroll_bpe_test_bits_per_byte": chapters["bits_per_byte"],
        "external_unknowns": external["unknown_count"],
        "demo_positions": probe["groups"]["all"],
        "sequence_completion": sample.strip(),
        "http_prediction_rows": len(predictions),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
