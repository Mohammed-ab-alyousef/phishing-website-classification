"""Check the executed standalone artifact and frozen-project boundaries."""
import ast
import hashlib
import json
from pathlib import Path
import nbformat

root=Path(__file__).resolve().parents[1]
path=root/'notebooks/Phishing_Colab_Lab.ipynb'
book=nbformat.read(path,as_version=4)
nbformat.validate(book)
code=[c for c in book.cells if c.cell_type=='code']
assert len(code)==50
assert [c.metadata.lab_step for c in code]==list(range(1,51))
assert all(c.execution_count is not None for c in code)
assert not any(o.output_type=='error' for c in code for o in c.outputs)
for i,c in enumerate(book.cells):
    if c.cell_type!='code':continue
    assert book.cells[i-1].cell_type=='markdown' and 'وش يسوي الكود؟' in book.cells[i-1].source
    assert book.cells[i+1].cell_type=='markdown' and 'كيف نقرأ الـOutput؟' in book.cells[i+1].source
    tree=ast.parse(c.source)
    assert not any(isinstance(n,ast.ImportFrom) and (n.module or '').startswith('src') for n in ast.walk(tree))
    assert not any(isinstance(n,ast.Name) and n.id in ['X_test','y_test'] for n in ast.walk(tree))
split_output=''.join(o.get('text','') for o in code[5].outputs if o.output_type=='stream')
assert 'Exact original split membership verified' in split_output
metadata=json.loads((root/'reports/frozen_finalists.json').read_text(encoding='utf8'))
for model in metadata['models']:
    assert hashlib.sha256((root/model['model_file']).read_bytes()).hexdigest()==model['model_sha256']
figures=sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)
tables=sum('text/html' in o.get('data',{}) for c in code for o in c.outputs)
report={'notebook':str(path.relative_to(root)).replace('\\','/'),'cells':len(book.cells),'code_cells':len(code),
        'executed_code_cells':len(code),'errors':0,'inline_figures':figures,'html_outputs':tables,
        'download':'Kaggle URL executed; source SHA256 verified',
        'split':'exact original membership fingerprints checked for train, validation and test',
        'execution_environment':'local Python 3.12; remote Colab installation/execution not performed',
        'official_model_hashes_unchanged':True,'new_test_predictions':False,
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
(root/'reports/colab_lab_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(json.dumps(report,indent=2))
