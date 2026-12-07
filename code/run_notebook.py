"""Notebook runner maintained by Gechleng Lim.

Full execution saves outputs even on failure. Comparison --setup-only executes
only tagged, non-fitting setup cells in memory and never saves the notebook.
"""
import argparse
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
NOTEBOOKS = {
    'analysis': '02_analysis_and_prediction.ipynb',
    'prep': '01_data_prep.ipynb',
    'comparison': '03_math4050_model_comparison.ipynb',
}
parser.add_argument('notebook', choices=list(NOTEBOOKS))
parser.add_argument('--working-dir', choices=['root', 'notebook'], default='root',
                    help='kernel working directory (default: project root)')
parser.add_argument('--setup-only', action='store_true',
                    help='comparison only: validate CSVs and define inputs/preprocessing; do not fit or save')
args = parser.parse_args()
if args.setup_only and args.notebook != 'comparison':
    parser.error('--setup-only is available only for comparison')
path = ROOT/'code'/NOTEBOOKS[args.notebook]
working_dir = ROOT if args.working_dir == 'root' else path.parent
notebook = nbformat.read(path, as_version=4)
if args.setup_only:
    from verify_math4050_Gechleng_Lim import verify
    verify(ROOT)
    notebook.cells = [cell for cell in notebook.cells
                      if cell.cell_type == 'code' and 'math4050-setup' in cell.metadata.get('tags', [])]
# A temporary kernelspec ensures the notebook uses this exact venv, not a global
# kernel with a similar display name. Nothing is installed in the user's home.
with TemporaryDirectory(prefix='kickstarter-kernel-') as directory:
    spec = Path(directory)/'kickstarter-project'
    spec.mkdir()
    (spec/'kernel.json').write_text(__import__('json').dumps({
        'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
        'display_name':'Kickstarter project', 'language':'python',
        'env':{'MPLCONFIGDIR':str(ROOT/'.cache/matplotlib'),
               'IPYTHONDIR':str(Path(directory)/'ipython')},
    }))
    manager = KernelSpecManager(kernel_dirs=[directory])
    from jupyter_client import KernelManager
    kernel = KernelManager(kernel_name='kickstarter-project', kernel_spec_manager=manager)
    try:
        NotebookClient(notebook, timeout=1800, km=kernel,
                       on_cell_start=lambda cell, cell_index: print(f'Cell {cell_index+1}/{len(notebook.cells)}: {cell.cell_type}', flush=True),
                       resources={'metadata':{'path':str(working_dir)}}).execute()
    finally:
        if not args.setup_only:
            nbformat.write(notebook, path)
        if kernel.has_kernel:
            kernel.shutdown_kernel(now=True)
if args.setup_only:
    print('Setup passed: CSVs loaded; 2024/2025 inputs and unfitted preprocessing defined. Notebook unchanged.')
else:
    print(f'Executed {path.relative_to(ROOT)} using {sys.executable}')
