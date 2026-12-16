"""Execute the notebook cells with IPython, stopping on the first error."""
from pathlib import Path
import os
import sys

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def notebook_path(here):
    """The single notebook of this folder (its name may change when the code is packaged)."""
    books = sorted(here.glob("*.ipynb"))
    assert len(books) == 1, books
    return books[0]


def run():
    os.environ.setdefault("MPLBACKEND", "Agg")  # headless: no plot windows (needed on macOS)
    here = Path(__file__).resolve().parent
    if "DB1_DIR" in os.environ:
        os.environ["DB1_DIR"] = str(Path(os.environ["DB1_DIR"]).expanduser().resolve())
    os.chdir(here)
    sys.path.insert(0, str(here))
    notebook = notebook_path(here)
    book = nbformat.read(notebook, as_version=4)
    shell = InteractiveShell.instance()
    cells = [cell for cell in book.cells if cell.cell_type == "code"]
    for i, cell in enumerate(cells, 1):
        print(f"Executing {i}/{len(cells)}", flush=True)
        with capture_output() as captured:
            result = shell.run_cell(cell.source)
        result.raise_error()
        cell.execution_count = i
        cell.outputs = []
        for stream,value in (("stdout", captured.stdout),("stderr",captured.stderr)):
            if value:
                print(value, flush=True)
                cell.outputs.append(nbformat.v4.new_output("stream", name=stream, text=value))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata))
    nbformat.validate(book)
    nbformat.write(book, notebook)
    print(f"Saved outputs in {notebook.name}")


if __name__ == "__main__":
    run()
