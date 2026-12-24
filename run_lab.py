from pathlib import Path
import os, sys
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
BOOK = ROOT / 'Kairos_Outreach_v2.ipynb'

def main():
    os.chdir(ROOT)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("OMP_NUM_THREADS","4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS","1")
    book = nbformat.read(BOOK, as_version=4)
    def progress(cell, cell_index, **kwargs):
        if cell.cell_type=="code":
            print(book.cells[cell_index-1].source.splitlines()[0].lstrip("# "), flush=True)
    job = NotebookClient(book, kernel_name="python3", timeout=2400, allow_errors=False,
                         resources={"metadata":{"path":str(ROOT)}}, on_cell_start=progress)
    job.execute()
    nbformat.validate(book)
    staged = BOOK.with_suffix(".tmp.ipynb")
    nbformat.write(book,staged)
    staged.replace(BOOK)
    print((ROOT/'results'/'official_evaluation.txt').read_text())

if __name__=="__main__":
    main()
