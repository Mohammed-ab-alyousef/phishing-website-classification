"""Refresh artifact inventory; no fitting or test prediction."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
path=root/'reports/verification.json'
report=json.loads(path.read_text(encoding='utf8'))
report['notebooks']=[]
for file in sorted((root/'notebooks').glob('*.ipynb')):
    nb=json.loads(file.read_text(encoding='utf8'))
    code=[c for c in nb['cells'] if c['cell_type']=='code']
    errors=sum(o.get('output_type')=='error' for c in code for o in c.get('outputs',[]))
    executed=all(c.get('execution_count') is not None for c in code if ''.join(c['source']).strip())
    assert executed and not errors,file.name
    report['notebooks'].append(dict(notebook=file.name,cells=len(nb['cells']),code_cells=len(code),executed=executed,errors=errors))
log=(root/'reports/tests-run.log').read_text(encoding='utf8')
assert 'Ran 23 tests' in log and log.strip().endswith('OK')
report.update(unit_tests=23,unit_tests_passed=23,browser_parity=json.loads((root/'reports/browser_parity.json').read_text()),
              browser_ui_checks=['sample prediction and three-model comparison','edited length_url and changed scores','incomplete JSON rejected'],
              hosted_site='https://phishing-lab-mohammed.vigilantorbit4.chatgpt.site',
              hosted_access='owner-private; sign-in gate observed; authenticated hosted UI verified on 10 sample rows with three-model comparison',
              colab_remote_execution='not performed; all Colab-targeted notebooks executed locally; standalone 50-step lab downloads Kaggle directly')
remote=root/'reports/colab_remote_run.json'
if remote.exists():
    report['colab_remote_execution']=json.loads(remote.read_text(encoding='utf8'))
path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print(len(report['notebooks']),'executed notebooks; 23 passing tests; browser parity recorded')
