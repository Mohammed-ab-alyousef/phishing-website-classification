"""Train an isolated raw-URL lexical model; original university test is untouched."""
from pathlib import Path
import hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,precision_recall_curve,accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from personal.url_features import analyze_url,PublicSuffix

data_dir=ROOT/'work/personal-data';dest=ROOT/'personal';start=time.perf_counter()
raw=pd.read_csv(data_dir/'urls.csv')
# UCI: 1 legitimate, 0 phishing. Our positive class is 1 phishing.
raw['phishing']=1-raw.label.astype(int)
balanced=raw.groupby('phishing',group_keys=False).sample(n=40000,random_state=42).reset_index(drop=True)
suffix=PublicSuffix((dest/'public_suffix_list.dat').read_text(encoding='utf8'))
records=[];rejected=0
for row in balanced.itertuples():
    try:
        parsed=analyze_url(row.URL)
        # Non-ASCII input behavior varies across IDNA standards; exclude from model fit.
        if not row.URL.isascii():rejected+=1;continue
        records.append({'text':parsed['model_text'],'host':parsed['host'],'group':suffix.domain(parsed['host']),'target':row.phishing})
    except ValueError:rejected+=1
df=pd.DataFrame(records)
conflicts=df.groupby('text').target.nunique()
ambiguous=set(conflicts[conflicts>1].index)
before=len(df);df=df[~df.text.isin(ambiguous)].drop_duplicates('text').reset_index(drop=True)
X=df.text;y=df.target;groups=df.group
fold=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,groups))
test_ids=fold[0][1];val_ids=fold[1][1]
train_ids=np.setdiff1d(np.arange(len(df)),np.r_[test_ids,val_ids])
for a,b in [(train_ids,val_ids),(train_ids,test_ids),(val_ids,test_ids)]:assert not set(groups.iloc[a])&set(groups.iloc[b])
model=Pipeline([('text',TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=20000,min_df=3,sublinear_tf=True,lowercase=True)),
                ('model',LogisticRegression(C=2,solver='liblinear',class_weight='balanced',max_iter=1000,random_state=42))])
print('Fit:',len(train_ids),'Validation:',len(val_ids),'Held-out:',len(test_ids),flush=True)
model.fit(X.iloc[train_ids],y.iloc[train_ids])
validation=model.predict_proba(X.iloc[val_ids])[:,1]
p,r,t=precision_recall_curve(y.iloc[val_ids],validation)
low_ids=np.flatnonzero(r[:-1]>=.97)
low=float(t[low_ids[-1]]) if len(low_ids) else .2
high_ids=np.flatnonzero((p[:-1]>=.95)&(t>=max(low,.5)))
high=float(t[high_ids[0]]) if len(high_ids) else max(.8,low+.1)
high=min(high,.99);low=min(low,high-.05)
test=model.predict_proba(X.iloc[test_ids])[:,1]
def evaluate(indices,score):
    labels=y.iloc[indices];pred=score>=.5
    return {'rows':len(indices),'accuracy_at_0_5':accuracy_score(labels,pred),'precision_at_0_5':precision_score(labels,pred),
      'recall_at_0_5':recall_score(labels,pred),'f1_at_0_5':f1_score(labels,pred),'average_precision':average_precision_score(labels,score),
      'confusion_at_0_5':confusion_matrix(labels,pred).tolist(),
      'low_score_share':float(np.mean(score<low)),'phishing_fraction_in_low_group':float(labels.to_numpy()[score<low].mean()) if np.any(score<low) else None,
      'high_score_share':float(np.mean(score>=high)),'phishing_fraction_in_high_group':float(labels.to_numpy()[score>=high].mean()) if np.any(score>=high) else None}
vector=model.named_steps['text'];clf=model.named_steps['model']
tokens=vector.get_feature_names_out().tolist()
export={'version':'personal-url-v1','positive_class':'phishing','input':'hostname + pathname + sorted query parameter names; values/fragments/scheme omitted',
    'tokens':tokens,'idf':vector.idf_.tolist(),'coef':clf.coef_[0].tolist(),'intercept':float(clf.intercept_[0]),
    'ngram_range':[3,5],'sublinear_tf':True,'low_threshold':low,'high_threshold':high}
(dest/'web/url-model.json').write_text(json.dumps(export,separators=(',',':')),encoding='utf8')
report={'source':'https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset',
    'source_authors':'Arvind Prasad and Shalini Chandra (2024)','source_license':'CC BY 4.0',
    'source_archive_sha256':hashlib.sha256((data_dir/'source.zip').read_bytes()).hexdigest(),
    'public_suffix_sha256':hashlib.sha256((dest/'public_suffix_list.dat').read_bytes()).hexdigest(),
    'sampled_rows':len(balanced),'rejected_rows':rejected,'ambiguous_or_duplicate_rows_removed':before-len(df),
    'retained_rows':len(df),'classes':{str(k):int(v) for k,v in y.value_counts().items()},
    'split':'5 group-stratified folds by offline public-suffix registrable domain; folds 0/1 held for test/validation, 2/3/4 for train',
    'train_rows':len(train_ids),'train_domains':groups.iloc[train_ids].nunique(),
    'validation':evaluate(val_ids,validation),'test':evaluate(test_ids,test),'vocabulary':len(tokens),'low_threshold':low,'high_threshold':high,
    'original_university_test_used':False,'limitations':['Single historical source, not a time-held-out or independently collected live URL assessment',
      'Lexical signals only; no page content, redirect resolution, DNS/TLS or live threat-feed check',
      'A low score is not proof of safety; calibrated live-world probabilities are not established',
      'Training excludes non-ASCII raw URLs; punycode/international domains require review',
      'Dataset collection artifacts, class prevalence and path-length cues may inflate benchmark performance'],
    'seconds':time.perf_counter()-start}
(dest/'reports/model_evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
(dest/'web/evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
# Hash-only split manifest: no published phishing links or personal URL values.
manifest=df.assign(text_sha256=df.text.map(lambda s:hashlib.sha256(s.encode()).hexdigest()),domain_sha256=df.group.map(lambda s:hashlib.sha256(s.encode()).hexdigest()))
manifest['split']='train';manifest.loc[val_ids,'split']='validation';manifest.loc[test_ids,'split']='test'
manifest[['text_sha256','domain_sha256','target','split']].to_csv(dest/'reports/split_manifest.csv',index=False)
fixture=[]
for index in val_ids[:120]:
    fixture.append({'model_text':X.iloc[index],'score':float(model.predict_proba([X.iloc[index]])[0,1])})
(ROOT/'work/personal-data/parity.json').write_text(json.dumps(fixture),encoding='utf8')
parser_inputs=raw.URL.head(3000).tolist()+['https://example.com/a/../login','https://example.com/a%2fb?hello%20world=secret','https://example.com/x|y','https://example.com/%2e%2e/login']
parser_fixture=[]
for value in parser_inputs:
    try:parser_fixture.append({'input':value,'text':analyze_url(value)['model_text']})
    except ValueError:pass
(data_dir/'parser-parity.json').write_text(json.dumps(parser_fixture),encoding='utf8')
print(json.dumps(report,indent=2),flush=True)
