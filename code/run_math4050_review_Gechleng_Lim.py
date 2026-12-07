"""Gechleng Lim: execute only setup and read-only review cells, preserve history.

No archive extraction, historical model fitting or benchmark cells are selected.
Only outputs of the newly filled review cells are saved to the full notebook.
"""
from pathlib import Path
import ast,copy,json,sys
from tempfile import TemporaryDirectory
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from math4050_local_runtime_Gechleng_Lim import local_environment
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'code/03_math4050_model_comparison.ipynb'
full=nbformat.read(path,as_version=4)
selected=[copy.deepcopy(c) for c in full.cells if c.cell_type=='code' and set(c.metadata.get('tags',[])) & {'math4050-setup','math4050-validation-review'}]
for c in selected:
    for node in ast.walk(ast.parse(c.source)):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in {'fit','fit_transform','fit_predict','partial_fit','predict','to_csv','worker','run'}:
            raise ValueError('Fitting/prediction/export is forbidden in selected review cells: '+c.id)
nb=nbformat.v4.new_notebook(cells=selected)
with TemporaryDirectory(prefix='math4050-review-') as temp:
    folder=Path(temp)/'math4050';folder.mkdir()
    env,_=local_environment();env.update(IPYTHONDIR=str(Path(temp)/'ipython'),MPLCONFIGDIR=str(ROOT/'.cache/matplotlib'))
    (folder/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'MATH4050 isolated review','language':'python','env':env}))
    manager=KernelSpecManager(kernel_dirs=[temp]);kernel=KernelManager(kernel_name='math4050',kernel_spec_manager=manager)
    try:
        NotebookClient(nb,km=kernel,timeout=120,resources={'metadata':{'path':str(ROOT)}},on_cell_start=lambda cell,cell_index:print('Review cell',cell_index+1,'/',len(selected),cell.id,flush=True)).execute()
    finally:
        if kernel.has_kernel:kernel.shutdown_kernel(now=True)
    executed={c.id:c for c in nb.cells if 'math4050-validation-review' in c.metadata.get('tags',[])}
    for c in full.cells:
        if c.id in executed:
            result=executed[c.id];c.outputs=result.outputs;c.execution_count=result.execution_count
            if 'execution' in result.metadata:c.metadata['execution']=result.metadata['execution']
nbformat.validate(full);nbformat.write(full,path)
print('Saved only',len(executed),'review-cell outputs; historical outputs untouched.')
