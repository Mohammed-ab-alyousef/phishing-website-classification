"""Fetch public training data only. Never accepts or visits user-supplied URLs."""
from pathlib import Path
import io,hashlib,urllib.request,zipfile
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
dest=ROOT/'work/personal-data';dest.mkdir(parents=True,exist_ok=True)
source='https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip'
expected='0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a'
path=dest/'source.zip'
if not path.exists():
    with urllib.request.urlopen(source,timeout=90) as response:data=response.read(40*1024*1024+1)
    if len(data)>40*1024*1024:raise ValueError('Unexpected archive size')
    path.write_bytes(data)
if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Source version changed; review before retraining')
with zipfile.ZipFile(path) as archive:
    csv=archive.read('PhiUSIIL_Phishing_URL_Dataset.csv')
    frame=pd.read_csv(io.BytesIO(csv),usecols=['URL','label'])
assert len(frame)==235795 and set(frame.label.unique())=={0,1}
frame.to_csv(dest/'urls.csv',index=False)
print('Prepared',len(frame),'published URL records; original label 1=legitimate, 0=phishing')
