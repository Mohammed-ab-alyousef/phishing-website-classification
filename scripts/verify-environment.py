"""Execute a notebook smoke check; never train on the project/test dataset."""
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
notebook = nbformat.v4.new_notebook(
    metadata={
        "kernelspec": {"display_name": "Phishing Project (Python 3.12)", "language": "python", "name": "phishing-project"},
        "language_info": {"name": "python"},
    },
    cells=[
        nbformat.v4.new_markdown_cell(
            "# Environment Check — Phishing Classification Project\n\n"
            "## Purpose\nVerify imports, notebook execution, plotting and the three model families. "
            "This uses **synthetic data only** and produces **no project performance results**. "
            "The frozen project test data are not opened.\n\n"
            "## Objectives\n1. Report environment versions.\n2. Fit small synthetic pipelines.\n"
            "3. Render a plot and verify save/load predictions."
        ),
        nbformat.v4.new_code_cell(
            "import sys, json, tempfile\nfrom pathlib import Path\n"
            "from importlib.metadata import version\n"
            "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n"
            "import seaborn as sns\nimport scipy\nimport sklearn\nimport imblearn\n"
            "import statsmodels.api as sm\nimport joblib\n"
            "packages = ['numpy', 'pandas', 'matplotlib', 'seaborn', 'scipy', 'scikit-learn', "
            "'imbalanced-learn', 'statsmodels', 'joblib', 'jupyterlab', 'ipykernel']\n"
            "print('Python:', sys.version.split()[0])\n"
            "display(pd.DataFrame({'package': packages, 'version': [version(p) for p in packages]}))"
        ),
        nbformat.v4.new_markdown_cell(
            "## Synthetic execution check\nThese fits only confirm that the software works. "
            "Project preprocessing, feature selection and model training remain future work."
        ),
        nbformat.v4.new_code_cell(
            "from sklearn.datasets import make_classification\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.impute import SimpleImputer\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.svm import LinearSVC\n"
            "from sklearn.tree import DecisionTreeClassifier\n"
            "X, y = make_classification(n_samples=200, n_features=10, n_informative=5, random_state=42)\n"
            "models = {\n"
            "    'Logistic Regression': make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=1000)),\n"
            "    'SVM': make_pipeline(SimpleImputer(), StandardScaler(), LinearSVC(max_iter=5000, random_state=42)),\n"
            "    'Decision Tree': make_pipeline(SimpleImputer(), DecisionTreeClassifier(max_depth=3, random_state=42)),\n"
            "}\n"
            "for name, model in models.items():\n"
            "    model.fit(X, y)\n"
            "    predictions = model.predict(X[:5])\n"
            "    assert predictions.shape == (5,) and set(predictions).issubset({0, 1})\n"
            "    with tempfile.TemporaryDirectory() as tmp:\n"
            "        saved = Path(tmp) / 'pipeline.joblib'\n"
            "        joblib.dump(model, saved)\n"
            "        np.testing.assert_array_equal(predictions, joblib.load(saved).predict(X[:5]))\n"
            "    print(name, 'fit / predict / save / load: PASS')"
        ),
        nbformat.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(6, 3))\n"
            "ax.hist(X[:, 0], bins=15, color='teal', edgecolor='white')\n"
            "ax.set(title='Synthetic feature — plotting check', xlabel='Value', ylabel='Count')\n"
            "plt.tight_layout()\nplt.show()\n"
            "print('Environment check passed. No real project models have been trained.')"
        ),
    ],
)
NotebookClient(notebook, timeout=120, kernel_name="phishing-project", resources={"metadata": {"path": str(ROOT)}}).execute()
output = ROOT / "notebooks" / "00_environment_check.ipynb"
nbformat.write(notebook, output)
assert all(c.get("execution_count") is not None for c in notebook.cells if c.cell_type == "code")
assert not any(o.output_type == "error" for c in notebook.cells if c.cell_type == "code" for o in c.outputs)
assert any("image/png" in o.get("data", {}) for c in notebook.cells if c.cell_type == "code" for o in c.outputs), "Plot output missing"
print(json.dumps({"notebook": output.name, "executed_code_cells": 3, "status": "passed", "data": "synthetic only"}))
