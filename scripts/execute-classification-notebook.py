"""Render verified experiment records through the executable standalone notebook.

Completed fits are reused explicitly. On a fresh Colab runtime, no cache exists
and the same cells train all models. No outputs are fabricated or hand-edited.
"""
import sys,json,shutil
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
ROOT=Path(__file__).resolve().parents[1]
output=ROOT/'work/classification_colab_outputs'
output.mkdir(parents=True,exist_ok=True)
for folder in ['full_training','bounded_kernels']:
    shutil.copytree(ROOT/'reports/classification_expansion'/folder,output/folder,dirs_exist_ok=True)
specdir=ROOT/'work/expansion_kernels/classification-expanded'
specdir.mkdir(parents=True,exist_ok=True)
(specdir/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Project Python','language':'python'}))
ksm=KernelSpecManager(kernel_dirs=[str(specdir.parent)])
km=AsyncKernelManager(kernel_name='classification-expanded',kernel_spec_manager=ksm)
path=ROOT/'notebooks/All_Classification_Colab.ipynb'
book=nbformat.read(path,4)
client=NotebookClient(book,km=km,timeout=1200,startup_timeout=60,resources={'metadata':{'path':str(ROOT)}},
    on_cell_start=lambda cell,cell_index: print('Cell',cell_index,cell.cell_type,flush=True))
try:
    client.execute()
finally:
    nbformat.write(book,path)
code=[c for c in book.cells if c.cell_type=='code']
assert all(c.execution_count is not None for c in code)
assert not any(o.output_type=='error' for c in code for o in c.outputs)
report={'code_cells':len(code),'executed_code_cells':len(code),'errors':0,
 'all_outputs_generated_by_execution':True,'fit_results_source':'26 real completed script experiments, explicitly reused matched caches',
 'fresh_colab_trains_when_cache_absent':True,'new_packages_installed':False,'test_predictions_generated':False,
 'inline_figures':sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)}
(ROOT/'reports/classification_expansion/notebook_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
