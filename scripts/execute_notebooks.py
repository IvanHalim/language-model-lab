"""Execute each notebook in an isolated process, preserving outputs and failing on any cell error.

Default: a real Jupyter kernel through nbclient. --engine ipython is a socket-free
fallback for restricted hosts; it uses IPython's cell runner and rich display capture.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import nbformat


def execute_ipython(notebook):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    # Explicit inline rendering also works when no Jupyter transport is available.
    import matplotlib
    from matplotlib_inline.backend_inline import configure_inline_support

    matplotlib.use("module://matplotlib_inline.backend_inline")
    configure_inline_support(shell, "module://matplotlib_inline.backend_inline")
    count = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        cell.execution_count = count
        cell.outputs = []
        with capture_output(display=True) as captured:
            result = shell.run_cell(cell.source, store_history=True)
        if captured.stdout:
            cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
        if captured.stderr:
            cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
        for output in captured.outputs:
            cell.outputs.append(
                nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata)
            )
        error = result.error_before_exec or result.error_in_exec
        if error is not None:
            raise RuntimeError(
                f"Notebook cell {count} failed:\n{captured.stdout}\n{captured.stderr}"
            ) from error
    return notebook


def execute_jupyter(notebook):
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(notebook, timeout=600, km=manager, allow_errors=False)
    try:
        return client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/executed-notebooks"))
    parser.add_argument("--engine", choices=["jupyter", "ipython"], default="jupyter")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        os.chdir(root)
        notebook = nbformat.read(args.worker, as_version=4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
                cell.metadata.pop("execution", None)
        started = time.perf_counter()
        if args.engine == "ipython":
            execute_ipython(notebook)
        else:
            execute_jupyter(notebook)
        nbformat.validate(notebook)
        nbformat.write(notebook, args.output / args.worker.name)
        result = {
            "notebook": args.worker.name,
            "engine": args.engine,
            "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
            "status": "passed",
            "seconds": round(time.perf_counter() - started, 2),
        }
        (args.output / (args.worker.stem + ".execution.json")).write_text(
            json.dumps(result), encoding="utf-8"
        )
        print(json.dumps(result), flush=True)
        return
    results = []
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                str(path),
                "--output",
                str(args.output),
                "--engine",
                args.engine,
            ],
            check=True,
            cwd=root,
            timeout=600,
        )
        results.append(
            json.loads((args.output / (path.stem + ".execution.json")).read_text(encoding="utf-8"))
        )
    if not results:
        raise RuntimeError("No notebooks found")
    (args.output / "execution.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
