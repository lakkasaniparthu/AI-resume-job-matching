"""Check that the project interpreter and a Jupyter kernel can run."""

import asyncio
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parents[1]
    expected_prefix = root / ".venv"
    if Path(sys.prefix).resolve() != expected_prefix.resolve():
        raise SystemExit("Run this check with the project's .venv interpreter.")

    # Keep temporary notebook files inside the project on restricted hosts.
    for variable, directory in (
        ("JUPYTER_RUNTIME_DIR", "jupyter-runtime"),
        ("IPYTHONDIR", "ipython"),
    ):
        path = root / "work" / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)

    import nbformat
    from jupyter_client import AsyncKernelManager
    from nbclient import NotebookClient

    notebook = nbformat.read(root / "notebooks/00_environment_check.ipynb", as_version=4)

    # ZeroMQ needs a selector loop on this Windows host for clean shutdown.
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with TemporaryDirectory(dir=os.environ["JUPYTER_RUNTIME_DIR"]) as runtime:
        kernel = AsyncKernelManager(
            kernel_name="python3", connection_file=str(Path(runtime) / "kernel.json")
        )
        client = NotebookClient(notebook, km=kernel, timeout=30)
        with asyncio.Runner(loop_factory=loop_factory) as runner:
            executed = runner.run(client.async_execute(cleanup_kc=True))

    output = executed.cells[1].outputs[0].text.strip()
    if output != str(Path(sys.executable).resolve()):
        raise RuntimeError(f"The notebook used an unexpected interpreter: {output}")
    print(f"Script and notebook verified under Python {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
