"""Execute the supplied example and export readable HTML; no network required."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT=Path(__file__).resolve().parents[1]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
nb=nbformat.read(ROOT/'notebooks/energetic_readout.ipynb',as_version=4)
client=NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
client.execute()
nbformat.write(nb,ROOT/'notebooks/energetic_readout_executed.ipynb')
html,_=HTMLExporter(template_name='lab').from_notebook_node(nb)
(ROOT/'notebooks/energetic_readout.html').write_text(html,encoding='utf-8')
print('Executed notebook and exported HTML; all cells completed.')
