"""Compact lab-style presentation and a private-repo friendly Colab bootstrap."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
M=nbf.v4.new_markdown_cell;C=nbf.v4.new_code_cell
META={'kernelspec':{'display_name':'Phishing Project (Python 3.12)','language':'python','name':'phishing-project'},'language_info':{'name':'python'}}
BOOT="""# Colab: upload the project ZIP when the repository files are not already available.
# The private GitHub repository never needs to be made public.
from pathlib import Path
import sys, json, subprocess, zipfile
IN_COLAB = 'google.colab' in sys.modules
ROOT = Path.cwd()
if not (ROOT/'src/project.py').exists() and (ROOT.parent/'src/project.py').exists():
    ROOT = ROOT.parent
if IN_COLAB and not (ROOT/'src/project.py').exists():
    from google.colab import files
    uploaded = files.upload()  # Select phishing-project-colab.zip, not a dataset CSV.
    archive = next((Path(name) for name in uploaded if name.endswith('.zip')), None)
    if archive is None:
        raise ValueError('Upload the complete project ZIP.')
    destination = Path('/content/phishing-project')
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            target = (destination/item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Unsafe ZIP path.')
        z.extractall(destination)
    ROOT = next(p.parent.parent for p in destination.rglob('src/project.py'))
if not (ROOT/'src/project.py').exists():
    raise RuntimeError('Open from the project folder, or upload its ZIP in Colab.')
if IN_COLAB:
    if sys.version_info < (3,12):
        raise RuntimeError('Choose a Python 3.12+ runtime; the verified local environment uses Python 3.12.')
    subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(ROOT/'requirements-colab.txt')],check=True)
    import importlib.metadata
    for name in ['numpy','pandas','sklearn']:
        if name in sys.modules:
            distribution = 'scikit-learn' if name=='sklearn' else name
            if sys.modules[name].__version__ != importlib.metadata.version(distribution):
                raise RuntimeError('Packages were updated. Restart the Colab session, then Run All again.')
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
print('Project ready:', ROOT.name, '| Colab:', IN_COLAB)
"""
IMPORTS="""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image
from sklearn import set_config
set_config(transform_output='pandas')
from src.project import load_partition, grouped_sample, make_pipeline, metrics, scores, FAMILIES
from src.inference import sample_data, input_columns, predict_frame, compare_models
TABLES=ROOT/'reports/tables'
"""


def main():
    cells=[M('# Phishing Website Classification — Presentation Notebook\n\n**Three-model lab project:** Logistic Regression, SVM and Decision Tree.\n\n### Objectives\nUnderstand the data, inspect preprocessing, train a concise baseline, compare frozen finalists and try your own feature records. The full research experiments remain in the extended notebook.\n\n> Colab users: upload the complete project ZIP when prompted. GitHub stays private. This notebook does not reopen or retune on the held-out test features.'),
           C(BOOT),C(IMPORTS),
           M('## 1. Data and fixed split\n58,645 benchmark records; 111 source predictors; class 0 = legitimate and class 1 = phishing. A near-balanced dataset reduces majority dominance but does not prove unbiased predictions.'),
           C("manifest=json.loads((ROOT/'data/splits/manifest.json').read_text(encoding='utf8'))\ndisplay(pd.DataFrame(manifest['partitions']).T)\nX_train,y_train,groups=load_partition('train')\nX_val,y_val,val_groups=load_partition('validation')\nassert not set(groups)&set(val_groups)\ndisplay(X_train.head(3))"),
           M('## 2. Inspect a real preprocessing pipeline\nStructural -1 values are represented with absence flags; unavailable external measurements are imputed from training only. ASN is an opaque numeric code and is omitted from the default numeric model. Scaling is used for the linear models, not the tree.'),
           C("pipeline=make_pipeline('Logistic Regression')\ndisplay(pipeline)\npreprocessed=pipeline[:-1].fit_transform(X_train.iloc[:300],y_train.iloc[:300])\nprint('Source predictors:',X_train.shape[1],'| Example transformed columns:',preprocessed.shape[1])\ndisplay(preprocessed.head(3))"),
           M('## 3. Train all three baseline models — visible code\nThis teaching cell really fits models. The default uses a 3,000-row grouped sample from training, evaluated on a fixed validation subset. It is a quick baseline demonstration, not a replacement for the official tuned results. Set FULL_TRAINING=True to fit these same baselines on all training rows. No test data are used.'),
           C("FULL_TRAINING=False\nA,ay,ag=(X_train,y_train,groups) if FULL_TRAINING else grouped_sample(X_train,y_train,groups,3000)\nquick_models={};baseline_rows=[]\nfor family in FAMILIES:\n    candidate=make_pipeline(family)\n    candidate.fit(A,ay)\n    quick_models[family]=candidate\n    validation_scores=scores(candidate,X_val.iloc[:1000])\n    baseline_rows.append({'family':family,'training_rows':len(A),**metrics(y_val.iloc[:1000],candidate.predict(X_val.iloc[:1000]),validation_scores)})\ndisplay(pd.DataFrame(baseline_rows)[['family','training_rows','accuracy','f1','average_precision']].round(4))"),
           M('## 4. Inspect feature-selection evidence\nThe extended study compared filters, wrappers, RFE, embedded selection, PCA and noise probes on common training-only samples. These expensive searches are cached and reproducible through scripts; the table below is explicitly a saved experiment table.'),
           C("experiments=pd.read_csv(TABLES/'shared_experiments.csv').drop_duplicates(['experiment_id','variant','family'],keep='last')\nselection=experiments[experiments.experiment_id.isin(['C21','C22','C23','C27','C29','C30']) & experiments.status.eq('completed')]\ndisplay(selection[['family','variant','average_precision','f1','elapsed_seconds']].round(4))"),
           M('## 5. Official full-training search — code and recorded results\nEight candidates × five duplicate-group-safe folds per family. The complete parameter grids and fold-safe fit code are in scripts/train-finalists.py. The optional cell below reproduces its training search, using checkpoints when existing model artifacts are present. It does not run the final test evaluator.'),
           C("RUN_OFFICIAL_SEARCH=False\nif RUN_OFFICIAL_SEARCH:\n    subprocess.run([sys.executable,str(ROOT/'scripts/train-finalists.py')],cwd=ROOT,check=True)\ndevelopment=pd.read_csv(TABLES/'development_comparison.csv')\ndisplay(development[['family','cv_average_precision','validation_f1','candidates','folds','training_rows']].round(5))"),
           M('## 6. Frozen test results and uncertainty\nThe next table reads fixed results. The test was evaluated once after saving the three finalists and selecting the winner. Decision Tree is highest in accuracy/F1; SVM is highest in average precision and was the preselected winner under that metric. SVM uses a Nystroem RBF approximation followed by LinearSVC.'),
           C("final=pd.read_csv(TABLES/'final_test_comparison.csv')\ndisplay(final[['family','accuracy','precision','recall','f1','average_precision']].round(5))\ndisplay(Image(filename=str(ROOT/'reports/figures/confusion_matrices.png')))\ndisplay(pd.read_csv(TABLES/'confidence_intervals.csv').round(5))"),
           M('## 7. Add data and inspect the output\nThe model expects all 111 precomputed numeric features. Start from a complete reference example, edit values, or load your own CSV. Remaining values in the edited example are copied from that example, not inferred from a URL. SVM score is a decision value, not a probability.'),
           C("new_data=sample_data()[input_columns()].iloc[[0]].copy()\n# Example edit; replace with your measured values or pd.read_csv('your_features.csv').\nnew_data.loc[new_data.index[0],'length_url']=75\nnew_data.loc[new_data.index[0],'qty_hyphen_url']=2\ndisplay(new_data[['length_url','qty_hyphen_url','domain_length']])\ndisplay(compare_models(new_data))\n# predict_frame(new_data,'Decision Tree') selects one family explicitly."),
           M('## 8. Conclusions and next step\nThe project is ready for academic review and adaptation to the professor’s report template. Limits: historical benchmark, source-collection effects, no complete domain/time identifiers, no live URL collector, and no guarantee that balanced labels imply equal errors. Bootstrap intervals describe the existing test sample and fixed models; they do not measure future-domain or retraining uncertainty.\n\n### Questions for the presentation\nWhy can the tree have higher accuracy while SVM has higher average precision? Why keep test results fixed? What must be supplied before a new URL can be classified?')]
    nb=nbf.v4.new_notebook(metadata=META,cells=cells)
    output=ROOT/'notebooks/Presentation.ipynb';nbf.write(nb,output)
    NotebookClient(nb,timeout=300,kernel_name='phishing-project',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbf.validate(nb);nbf.write(nb,output)
    # Same runnable notebook with Colab metadata. No secrets or account-specific runtime files.
    nb.metadata['colab']={'name':'Quick_Start_Colab.ipynb','provenance':[]}
    nbf.write(nb,ROOT/'notebooks/Quick_Start_Colab.ipynb')
    print('Executed compact presentation and prepared Colab notebook:',len(cells),'cells')


if __name__=='__main__':main()
