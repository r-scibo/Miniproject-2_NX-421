"""Optional headless entry point. Execute the same notebook cells and save outputs locally."""
import os
import sys
from pathlib import Path

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def run():
    os.environ.setdefault("MPLBACKEND", "Agg")  # headless: no plot windows (needed on macOS)
    here = Path(__file__).resolve().parent
    os.chdir(here)
    sys.path.insert(0, str(here))
    books = sorted(here.glob("*.ipynb"))  # the single notebook of this folder (its name may change when packaged)
    assert len(books) == 1, books
    target = books[0]
    book = nbformat.read(target, as_version=4)
    shell = InteractiveShell.instance()
    cells = [c for c in book.cells if c.cell_type == "code"]
    for count, cell in enumerate(cells, 1):
        print(f"Running cell {count} of {len(cells)}", flush=True)
        with capture_output() as out:
            result = shell.run_cell(cell.source)
        print(out.stdout, out.stderr, flush=True)
        result.raise_error()
        cell.execution_count = count
        cell.outputs = []
        for name, value in (("stdout", out.stdout), ("stderr", out.stderr)):
            if value:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=value))
        for item in out.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata))
    nbformat.validate(book)
    nbformat.write(book, target)
    print(f"Executed notebook saved in {target.name}")


if __name__ == "__main__":
    run()
