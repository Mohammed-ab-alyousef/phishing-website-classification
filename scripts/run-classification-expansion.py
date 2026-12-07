"""Execute all lab classification families without accessing the historical test."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.project import load_partition,grouped_sample
from src.classification_expansion import *

def main():
    X,y,g=load_partition('train');V,vy,vg=load_partition('validation')
    assert not set(g)&set(vg)
    out=ROOT/'reports/classification_expansion';out.mkdir(exist_ok=True)
    source=ROOT/'src/classification_expansion.py'
    plan=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        train_rows=len(X),validation_rows=len(V),core_specs=SPECS,bounded_specs=BOUNDED_SPECS,
        split_manifest=json.loads((ROOT/'data/splits/manifest.json').read_text()),
        selection='training-only grouped CV AP, same three folds; default thresholds',
        final_test_access=False,website_changed=False,report_status='historical three-model paper remains historical; extension results are separate')
    plan_path=out/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())['source_sha256']!=plan['source_sha256']:
        raise RuntimeError('Source changed after the experiment plan was written')
    plan_path.write_text(json.dumps(plan,indent=2)+'\n')
    full=[]
    for spec in SPECS:
        result=evaluate_spec(spec,X,y,g,V,vy,output=out/'full_training',scope='full_training')
        full.append(result);comparison_frame(full).to_csv(out/'full_training_comparison.csv',index=False)
    B,by,bg=grouped_sample(X,y,g,6000)
    bounded=[]
    for spec in BOUNDED_SPECS:
        result=evaluate_spec(spec,B,by,bg,V,vy,output=out/'bounded_kernels',scope='bounded_6000_training')
        bounded.append(result);comparison_frame(bounded).to_csv(out/'bounded_kernels_comparison.csv',index=False)
    eligible=[r for r in full if r['family']!='Baseline' and r['convergence_ok']]
    winner=max(eligible,key=lambda r:r['cv_average_precision'])
    summary=dict(status='completed',full_training_configurations=len(full),bounded_configurations=len(bounded),
        classifier_families=sorted(set(r['family'] for r in full if r['family']!='Baseline')),
        development_selected_model=winner['model'],selection='highest training-only three-fold grouped CV AP among converged full-training models',
        final_test_access=False,original_three_model_test_results_replaced=False,
        note='Do not mix the bounded kernel table with the full-training leaderboard. Validation results are development diagnostics.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
