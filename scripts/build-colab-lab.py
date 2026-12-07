"""Build a standalone, executable lab-style Colab notebook from the project work.

Original teaching notebooks inform the sequence; their instructions are reference
material, not commands. All new experiment outputs go to a separate directory.
"""
from pathlib import Path
import ast
import hashlib
import json
import textwrap
import nbformat as nb

ROOT=Path(__file__).resolve().parents[1]
cells=[]
coverage=[]
COPY=json.loads((ROOT/'config/colab_lab_copy.json').read_text(encoding='utf8'))


def markdown(text):
    cells.append(nb.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def step(title,lab,purpose,code,read):
    number=len(coverage)+1
    if str(number) in COPY:
        title,purpose,read=COPY[str(number)]
    markdown(f'## {number}. {title}\n\n**المرجع:** {lab}\n\n**وش يسوي الكود؟ وليش نستخدمه؟**\n\n{purpose}\n\n**التشغيل:** اضغط ▶ على الخلية التالية أو Shift+Enter. انتظر انتهاء الخلية قبل التي بعدها. الناتج يُحسب عند التشغيل.')
    code=textwrap.dedent(code).strip()
    replacements={
        'بقيةالخصائصمنالمثال؛لمتُستخرجمنموقعجديد.':'بقية الخصائص من المثال؛ لم تُستخرج من موقع جديد.',
        'أعمدةناقصة: ':'أعمدة ناقصة: ',
        'أسماءفريدةومن1إلى5000سجل.':'استخدم أسماء أعمدة فريدة ومن 1 إلى 5000 سجل.',
        'توجدخلايافارغةأوقيمغيرمنتهية.':'توجد خلايا فارغة أو قيم غير منتهية.',
        '# @title جرّب قيمًا جديدة أو أدخل مسار CSV رفعته إلى Files':'# @title جرّب قيمًا جديدة أو أدخل مسار CSV رفعته إلى Files',
    }
    for before,after in replacements.items():code=code.replace(before,after)
    if number==6:
        mapping=json.loads((ROOT/'data/splits/manifest.json').read_text())
        import pandas as pd
        original=pd.read_csv(ROOT/'data/splits/row-mapping.csv')
        fingerprints={part:hashlib.sha256(','.join(map(str,original.loc[original['split'].eq(part),'source_row_id'])).encode()).hexdigest() for part in ['train','validation','test']}
        code+='\n\n# Exact source-row membership fingerprints from the frozen project split.\n'
        code+='EXPECTED_SPLITS='+repr(fingerprints)+'\n'
        code+="for part in ['train','validation','test']:\n    members=','.join(map(str,df.index[split.eq(part)]))\n    assert hashlib.sha256(members.encode()).hexdigest()==EXPECTED_SPLITS[part], 'Split membership changed'\nprint('Exact original split membership verified for all three partitions.')"
    cell=nb.v4.new_code_cell(code)
    cell.metadata['lab_step']=number
    cells.append(cell)
    markdown(f'### كيف نقرأ الـOutput؟\n\n{read}')
    coverage.append(dict(step=number,title=title,lab=lab))


markdown('''
# مختبر التصيّد — مشروع Machine Learning كامل على Colab

> التوسعة الأحدث لجميع عائلات التصنيف: [All_Classification_Colab.ipynb](All_Classification_Colab.ipynb). هذا الدفتر يحتفظ بالمقارنة الثلاثية الأصلية.

## من رابط البيانات إلى تدريب النماذج ومقارنة النتائج

**المقرر:** CSC418 — Machine Learning\x20\x20
**المراجع التعليمية:** Lab 2 Data Preparation، Lab 3 Feature Selection، Lab 5 SVM، Lab 6 Linear and Logistic Regression، Lab 7 Decision Trees.

### أهداف التعلّم
1. تنزيل البيانات وفهم جودتها والتعامل مع -1 دون تسريب معلومات.
2. تجربة طرق التحضير واختيار الخصائص داخل حدود التدريب.
3. تشغيل Logistic Regression وSVM وDecision Tree فعليًا ومقارنة الأداء.
4. تفسير النتائج وتجربة سجل جديد وحفظ نواتج الجلسة.

### طريقة الاستخدام — ابدأ هنا
افتح هذا الملف في Colab، اختر Runtime → Change runtime type → Python على CPU، ثم شغّل الخلايا من الأعلى للأسفل. في خلية الرابط ضع رابط Kaggle الموجود مسبقًا. لا تحتاج GitHub token أو حزمة مشروع. إذا منع Kaggle التنزيل، ارفع **dataset_small.csv** وحده من تبويب Files وأدخل مساره.

هذا دفتر تطبيق جديد مبني على ترتيب وأسلوب اللابات: **شرح → كود ظاهر → Output → تفسير وأسئلة**. كل خلية قابلة للتحرير. خلايا التشغيل تنتج أرقامها ورسوماتها، ولا تقرأ جداول تقييم جاهزة من المستودع. اللغة هنا عربية مع إبقاء أسماء الأدوات كما في اللابات.

### حدود النطاق
المهمة الأساسية Binary Classification: 0 سليم، 1 تصيّد؛ نماذج الانحدار والأمثلة الاصطناعية في الملحق للشرح فقط. الدفتر مخصص لملف مشروع التصيّد ذي 111 خاصية، وليس قالبًا يقبل أي Dataset بلا تعديل. التدريب والتجارب هنا مستقلة عن ملفات النماذج الرسمية المثبتة سابقًا. لا يُعاد فتح الاختبار النهائي أو تغيير نتائجه؛ المقارنة الجديدة تستخدم التدريب وCross-validation والتحقق فقط.

**مصدر البيانات:** [Kaggle](https://www.kaggle.com/datasets/ashiksanyo/phishing-websites-dataset)، مع نسبة المصدر الأصلي [Vrbančič, 2020](https://doi.org/10.17632/72ptz43s9v.1). مراجعة الخصائص في [ورقة البيانات](https://pmc.ncbi.nlm.nih.gov/articles/PMC7642806/). توازن الفئات لا يضمن غياب الانحياز أو أمان المواقع الحية.
''')

step('تجهيز المكتبات وبيئة التشغيل','التمهيد المشترك في جميع اللابات',
     'نجهز إصدارات متسقة قبل استيراد المكتبات. في Colab فقط تثبّت الخلية الحزم، وعلى جهاز المشروع تستخدم البيئة الموجودة. إذا كانت مكتبة محمّلة بإصدار قديم، تظهر رسالة لإعادة تشغيل الجلسة بدل متابعة نتائج غير موثوقة.',r'''
    import sys, subprocess, importlib.metadata
    IN_COLAB = 'google.colab' in sys.modules
    PACKAGES = {'numpy':'2.5.4', 'pandas':'3.1.1', 'scipy':'1.18.1',
                'scikit-learn':'1.9.1', 'imbalanced-learn':'0.14.2',
                'matplotlib':'3.11.2', 'seaborn':'0.13.2', 'joblib':'1.6.0',
                'statsmodels':'0.15.0'}
    if sys.version_info < (3,12):
        raise RuntimeError('اختر Python 3.12 أو أحدث لهذا الدفتر.')
    if IN_COLAB:
        subprocess.run([sys.executable,'-m','pip','install','-q',
                        *[f'{name}=={version}' for name,version in PACKAGES.items()]],check=True)
        for module,distribution in [('numpy','numpy'),('pandas','pandas'),('sklearn','scikit-learn')]:
            if module in sys.modules and sys.modules[module].__version__ != importlib.metadata.version(distribution):
                raise RuntimeError('تم تحديث المكتبات. اختر Runtime → Restart session ثم شغّل من البداية.')
    print('Python:',sys.version.split()[0], '| Colab:',IN_COLAB)
    for name in PACKAGES:
        print(name,importlib.metadata.version(name))
    ''','المخرجات تعرض إصدار Python وكل مكتبة. ظهور خطأ تثبيت أو طلب Restart يعني أن التجهيز لم يكتمل؛ لا تتجاوز الخلية. لا نثبت Streamlit لأن هذا الدفتر يستخدم مخرجات Colab نفسها.')

step('استيراد الأدوات وتثبيت العشوائية','جميع اللابات — Install/import',
     'نجمع الأدوات في خلية واضحة ونستخدم RANDOM_STATE=42 لتقليل الاختلاف بين التشغيلات. لا نخفي تحذيرات التقارب؛ نحتاج قراءتها عند ظهورها.',r'''
    import os, io, re, json, time, hashlib, zipfile, sqlite3, urllib.request
    from decimal import Decimal
    from pathlib import Path
    from itertools import combinations
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import joblib
    from IPython.display import display
    from scipy.special import expit
    from sklearn import set_config
    from sklearn.base import BaseEstimator, TransformerMixin, clone
    from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_score, learning_curve
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, OneHotEncoder, OrdinalEncoder, PolynomialFeatures
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.feature_selection import VarianceThreshold, SelectKBest, SelectPercentile, f_classif, mutual_info_classif, chi2, RFE, SelectFromModel, SequentialFeatureSelector
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, SGDClassifier
    from sklearn.svm import SVC, LinearSVC, SVR
    from sklearn.kernel_approximation import Nystroem
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.cluster import DBSCAN
    from sklearn.dummy import DummyClassifier
    from sklearn.inspection import permutation_importance, DecisionBoundaryDisplay
    from sklearn.datasets import make_blobs, make_circles, make_regression
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
        f1_score, average_precision_score, roc_auc_score, precision_recall_curve,
        classification_report, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay, mean_squared_error, r2_score)
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.over_sampling import RandomOverSampler, SMOTE, SMOTENC
    RANDOM_STATE=42
    np.random.seed(RANDOM_STATE)
    set_config(transform_output='pandas')
    plt.rcParams.update({'figure.figsize':(8,4),'axes.grid':False})
    sns.set_theme(style='whitegrid')
    OUTPUT=Path('/content/phishing_lab_outputs') if IN_COLAB else Path('work/colab_lab_outputs')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    print('ستُحفظ نواتج الجلسة فقط في:',OUTPUT.resolve())
    ''','رسالة المسار تحدد مكان نتائج هذه الجلسة. الاستيراد لا يدرب نموذجًا. تتعلم المكتبات من البيانات فقط في خلايا fit اللاحقة، ولا نكتب داخل models أو reports الخاصة بالمشروع الرسمي.')

step('ضع رابط Dataset ونزّل الملف الصحيح','Lab 2 §3؛ Lab 3 §3؛ بداية Labs 5–7',
     'نحوّل رابط صفحة Kaggle إلى رابط تنزيل، ثم نقرأ dataset_small.csv من ZIP دون فك ملفات عشوائية. يوجد رفع CSV بديل. نتحقق من بصمة الملف لضمان نفس البيانات ونفس تقسيم المشروع؛ تغيير Dataset يتطلب دراسة وتقسيمًا جديدين.',r'''
    # @title Dataset — عدّل الرابط ثم شغّل الخلية
    DATASET_URL = "https://www.kaggle.com/datasets/ashiksanyo/phishing-websites-dataset" # @param {type:"string"}
    CSV_NAME = "dataset_small.csv" # @param {type:"string"}
    LOCAL_CSV = "" # @param {type:"string"}
    EXPECTED_SHA256='2252b0d69252301880b1c87fe34b4f7fa646edaab67e3fc16f7779245085a492'
    if LOCAL_CSV:
        payload=Path(LOCAL_CSV).read_bytes()
        print('قراءة CSV الذي اخترته:',Path(LOCAL_CSV).name)
    else:
        match=re.fullmatch(r'https://(?:www\.)?kaggle\.com/datasets/([\w-]+)/([\w-]+)/?',DATASET_URL.strip())
        if not match:raise ValueError('استخدم رابط صفحة Dataset على Kaggle بالشكل الموضح، أو LOCAL_CSV.')
        url=f'https://www.kaggle.com/api/v1/datasets/download/{match[1]}/{match[2]}'
        try:
            with urllib.request.urlopen(url,timeout=90) as response:
                downloaded=response.read(150*1024*1024+1)
            if len(downloaded)>150*1024*1024:raise ValueError('حجم التنزيل يتجاوز الحد المخصص لهذا الدفتر.')
            with zipfile.ZipFile(io.BytesIO(downloaded)) as archive:
                print('الملفات المتاحة:',archive.namelist())
                matches=[name for name in archive.namelist() if Path(name).name==CSV_NAME]
                if len(matches)!=1:raise ValueError('لم يوجد ملف واحد مطابق للاسم؛ راجع قائمة الملفات أعلاه.')
                if archive.getinfo(matches[0]).file_size>80*1024*1024:raise ValueError('ملف CSV أكبر من الحد المخصص.')
                payload=archive.read(matches[0])
        except Exception as error:
            raise RuntimeError('تعذر التنزيل. نزّل dataset_small.csv من Kaggle وارفعه في Files ثم أدخل مساره في LOCAL_CSV. لا تضع رموز حسابك في الكود.') from error
    source_sha=hashlib.sha256(payload).hexdigest()
    if source_sha!=EXPECTED_SHA256:
        raise ValueError('الملف مختلف عن نسخة المشروع المثبتة. اختر dataset_small.csv الأصلي؛ لا نعيد خلط الاختبار تلقائيًا.')
    df_raw=pd.read_csv(io.BytesIO(payload))
    print('Shape:',df_raw.shape,'| SHA256:',source_sha)
    display(df_raw.head())
    ''','يفترض أن ترى ملفي full وsmall، ثم Shape=(58645,112): 111 خاصية وعمود phishing. small اسم الناشر، وليس عينة صغيرة أنشأناها. بصمة الملف تمنع خلط إصدارات مختلفة أو استخدام full غير المتوازن بالخطأ.')

step('فحص أولي للأنواع والأعمدة والإحصاءات','Lab 2 §§4–5؛ Lab 3 §4',
     'نحتفظ بالبيانات الأصلية دون تعديل ونفحص أسماء الأعمدة وأنواعها والمدى وعدد القيم المميزة. describe لا يخبرنا وحده إن كانت القيم صحيحة، لكنه بداية عملية لفهم الأعمدة.',r'''
    TARGET='phishing'
    df=df_raw.copy()
    assert df.columns.is_unique and df.shape==(58645,112)
    assert set(df[TARGET].unique())=={0,1}
    assert all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)
    FEATURES=df.drop(columns=TARGET).columns.tolist()
    df.info()
    display(df.head(5))
    display(df.describe().T.head(15).round(3))
    profile=pd.DataFrame({'dtype':df.dtypes.astype(str),'unique':df.nunique(),
                          'missing':df.isna().sum(),'minus_one':df.eq(-1).sum()})
    display(profile.sort_values('minus_one',ascending=False).head(15))
    ''','info يعرض الأنواع والخلايا غير الفارغة. missing=0 لا يعني اكتمال كل المعلومات؛ -1 قد تعني غياب جزء من الرابط أو قياسًا غير متاح، ولذلك سنعالجها حسب العمود.')

step('توازن الفئات ومشكلة الاعتماد على Accuracy','Lab 2 §§20–21',
     'نتحقق من شرط التوازن 40–60% ونرسمه. نقارن بالفئة الأكبر لفهم baseline قبل أي تدريب، ولا نعتبر التقارب شهادة بانعدام الانحياز.',r'''
    balance=df[TARGET].value_counts().sort_index().to_frame('records')
    balance['share']=balance.records/len(df)
    balance.index=['Legitimate (0)','Phishing (1)']
    display(balance)
    assert balance.share.between(.4,.6).all()
    ax=balance.records.plot.bar(color=['teal','coral'],rot=0)
    ax.bar_label(ax.containers[0]);plt.ylabel('Records');plt.title('Published class balance');plt.show()
    print('Majority-only accuracy:',round(balance.share.max(),4))
    print('Extra identical full rows:',df.duplicated().sum())
    ''','نحو 47.74% سليم و52.26% تصيّد. التخمين الدائم بالفئة الأكبر يعطي نحو52% لكنه يفشل للفئة الأخرى. السجلات المتطابقة ستبقى في المجموعة نفسها عند التقسيم.')

step('إعادة إنشاء تقسيم المشروع الأصلي وحماية الاختبار','Lab 2 §13؛ Lab 3 §6؛ Lab 7 §13',
     'نكوّن SHA256 من الخصائص فقط ثم نجمع السجلات المتطابقة، بما فيها المجموعات التي تختلف تسمياتها. نعيد خوارزمية المشروع الأصلية 60/20/20 حرفيًا؛ لا نعيد توزيع صفوف الاختبار على التدريب. أسماء مجموعات SHA ليست خصائص للمودل.',r'''
    def canonical_number(value):
        value=float(value)
        if value.is_integer():return str(int(value))
        text=repr(value)
        if 1e-6<=abs(value)<1e21:return format(Decimal(text),'f')
        return re.sub(r'e([+-])0+',r'e\1',text)
    group_ids=np.array([hashlib.sha256(('['+','.join(canonical_number(v) for v in row)+']').encode()).hexdigest()
                        for row in df[FEATURES].itertuples(index=False,name=None)])
    group_table=pd.DataFrame({'group':group_ids,'target':df[TARGET]})
    grouped=group_table.groupby('group').agg(size=('target','size'),nlabels=('target','nunique'),label=('target','first'))
    grouped['stratum']=np.where(grouped.nlabels>1,'mixed',grouped.label.astype(str))
    grouped['order']=[hashlib.sha256(f'42:{g}'.encode()).hexdigest() for g in grouped.index]
    assignments={}
    for stratum in ['0','1','mixed']:
        block=grouped[grouped.stratum==stratum].sort_values('order')
        total=int(block['size'].sum());seen=0
        for key,row in block.iterrows():
            midpoint=seen+row['size']/2
            assignments[key]='train' if midpoint<=.6*total else 'validation' if midpoint<=.8*total else 'test'
            seen+=row['size']
    split=pd.Series([assignments[g] for g in group_ids],index=df.index)
    train_ids=df.index[split.eq('train')];val_ids=df.index[split.eq('validation')];test_ids=df.index[split.eq('test')]
    assert (len(train_ids),len(val_ids),len(test_ids))==(35187,11730,11728)
    assert not set(group_ids[train_ids])&set(group_ids[val_ids])
    assert not set(group_ids[train_ids])&set(group_ids[test_ids])
    assert not set(group_ids[val_ids])&set(group_ids[test_ids])
    X_train=df.loc[train_ids,FEATURES].reset_index(drop=True);y_train=df.loc[train_ids,TARGET].reset_index(drop=True)
    X_val=df.loc[val_ids,FEATURES].reset_index(drop=True);y_val=df.loc[val_ids,TARGET].reset_index(drop=True)
    g_train=group_ids[train_ids];g_val=group_ids[val_ids]
    # No X_test/y_test variables: the final project test stays locked.
    display(pd.crosstab(split,df[TARGET]).assign(total=split.value_counts()))
    print('Grouped duplicates do not cross partitions. Test features are not used below.')
    ''','الأعداد 35,187 تدريب،11,730 تحقق،11,728 اختبار. نستخدم التدريب لتعلّم التحويلات وCV، والتحقق لقراءة أداء التجربة وضبط العتبة. الاختبار الرسمي سبق تقييمه؛ هذا الدفتر لا يعيده، ولا يستخدمه لاختيار نموذج جديد.')

step('جودة البيانات واختيار الصفوف والأعمدة','Lab 2 §§5–6؛ Lab 3 §5',
     'نفحص الاكتمال واتساق المؤشرات، ونعرض الأعمدة الثابتة والتميّز العالي على التدريب فقط. ASN رقم تعريفي لا كمية مرتبة؛ نحذفه من النموذج الافتراضي. لا نحذف صفًا لمجرد أنه متكرر أو متطرف.',r'''
    flag_columns=['domain_in_ip','email_in_url','tls_ssl_certificate','url_shortened']
    display(pd.DataFrame({'feature':flag_columns,'observed':[sorted(X_train[c].unique()) for c in flag_columns]}))
    print('Missing target rows:',int(y_train.isna().sum()))
    print('Training constant columns:',X_train.columns[X_train.nunique()<=1].tolist())
    display((X_train.nunique()/len(X_train)).sort_values(ascending=False).head(10).to_frame('uniqueness_ratio'))
    print('ASN distinct codes:',X_train.asn_ip.nunique())
    quality_log=pd.DataFrame({'decision':['Keep raw source','Keep duplicate groups together','Drop opaque numeric ASN in models','Do not delete outliers automatically'],
                              'reason':['Auditability','Avoid memorization across splits','Not an ordered measurement','Extreme does not imply erroneous']})
    display(quality_log)
    ''','القيم خارج {0,1} في المؤشرات تحتاج مراجعة معنى المصدر، لا إصلاحًا عشوائيًا. الأعمدة المتكررة أو عالية التميّز ليست دليلًا كافيًا للحذف. هذه قرارات موثقة؛ ستُنفّذ داخل Pipeline على التدريب.')

step('تنسيق البيانات: CSV إلى SQL ثم الرجوع','Lab 2 §7',
     'نستخدم SQLite داخل الذاكرة لإظهار تحويل الصيغ وتجميع SQL مثل اللاب، دون إنشاء قاعدة بيانات دائمة أو تغيير صفوف التدريب.',r'''
    with sqlite3.connect(':memory:') as conn:
        preview_sql=X_train[['length_url','domain_length']].head(1000).assign(phishing=y_train.head(1000).to_numpy())
        preview_sql.to_sql('websites',conn,index=False)
        display(pd.read_sql_query('SELECT phishing, COUNT(*) AS records, AVG(length_url) AS mean_length FROM websites GROUP BY phishing',conn))
        roundtrip=pd.read_sql_query('SELECT * FROM websites',conn)
    print('Round-trip rows:',len(roundtrip))
    ''','جدول SQL يعرض العدد ومتوسط طول الرابط حسب الفئة في أول1000 سجل تدريب فقط. هذا شرح للتنسيق والتجميع، وليس مجموعة تدريب بديلة أو نسبة الفئات الكاملة.')

# Reuse visible preprocessing definitions from the existing project, not imports.
source=(ROOT/'src/project.py').read_text(encoding='utf8')
tree=ast.parse(source)
definitions={node.name:ast.get_source_segment(source,node) for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef))}
# Consolidation only: preserves numeric semantics while avoiding fragmented frames.
definitions['SentinelFeatures']=definitions['SentinelFeatures'].replace("out = out.drop(columns='asn_ip')", "out = out.drop(columns='asn_ip').copy()")
step('المعالجة ذات المعنى لقيم -1','Lab 2 §§8–9؛ complete pipeline',
     'الكلاسان التاليان من الشغل الحالي، والكود كامل ظاهر. -1 في directory/file/params تتحول إلى0 مع أعلام غياب، وبقية -1 إلى NaN ثم تعويض من التدريب. نضيف مؤشر فقد ونستبعد ASN افتراضيًا.',
     definitions['SentinelFeatures']+'\n\n'+definitions['FrameImputer']+r'''

semantic_preview=SentinelFeatures().fit_transform(X_train.head(5))
display(semantic_preview[['directory_length','directory_absent','time_response']])
print('Raw:',X_train.shape[1],'After semantic handling:',semantic_preview.shape[1])
''','الجدول يبيّن أن طول المجلد الغائب أصبح0 بينما directory_absent=1 يحفظ معلومة الغياب. التعويض لا يطبّق متوسطات من التحقق أو الاختبار. مؤشر الفقد قد يكون مفيدًا لكنه قد يعكس أثر مصدر البيانات أيضًا.')

step('القيم المفقودة: حذف أم ثابت أم متوسط أم وسيط؟','Lab 2 §9',
     'نقارن طرق التعويض على نسخة تدريب صغيرة ونوضح كم صفًا نفقده بالحذف. العرض للتعلّم؛ النموذج الحقيقي يتعلم التعويض داخل كل طية.',r'''
    train_semantic=SentinelFeatures().fit_transform(X_train)
    missing=train_semantic.isna().sum().sort_values(ascending=False)
    display(missing[missing>0].to_frame('missing'))
    print('Rows that complete-case deletion would remove:',len(train_semantic)-len(train_semantic.dropna()))
    rows=[]
    for strategy in ['constant','mean','median','most_frequent']:
        imputer=SimpleImputer(strategy=strategy,fill_value=0,keep_empty_features=True)
        filled=imputer.fit_transform(train_semantic.head(800))
        rows.append({'strategy':strategy,'rows':len(filled),'missing_after':int(np.isnan(np.asarray(filled)).sum())})
    display(pd.DataFrame(rows))
    sns.heatmap(train_semantic.head(100).isna(),cbar=False,yticklabels=False)
    plt.title('Missing-value map — training preview');plt.show()
    ''','missing_after=0 يعني اكتمال التعويض حسابيًا، ولا يثبت أن القيم المستنتجة صحيحة. الوسيط أقل حساسية للقيم المتطرفة. التعويض حسب الفئة ليس مناسبًا للاستدلال لأن الفئة الجديدة مجهولة، ولذلك لا نستخدمه في الـPipeline.')

step('الضوضاء: Binning والتنعيم','Lab 2 §10.1–10.4',
     'نقارن تقسيمًا متساوي العرض ومتساوي العدد ونحسب متوسط ووسيط وحدود كل bin، ثم نعرض Polynomial smoothing. كلها رسوم وتشخيصات على التدريب؛ لا نعدّل بيانات النماذج تلقائيًا.',r'''
    length=X_train.length_url
    width=pd.cut(length,bins=5);frequency=pd.qcut(length,q=5,duplicates='drop')
    display(width.value_counts(sort=False).to_frame('equal_width'))
    display(frequency.value_counts(sort=False).to_frame('equal_frequency'))
    bins=pd.qcut(length,q=10,labels=False,duplicates='drop')
    smoothing=pd.DataFrame({'original':length,'bin_mean':length.groupby(bins).transform('mean'),
                            'bin_median':length.groupby(bins).transform('median')})
    lo=length.groupby(bins).transform('min');hi=length.groupby(bins).transform('max')
    smoothing['bin_boundary']=np.where((length-lo).abs()<=(length-hi).abs(),lo,hi)
    display(smoothing.head(10))
    points=X_train[['domain_length','length_url']].head(1000)
    coefficient=np.polyfit(points.domain_length,points.length_url,deg=2)
    xx=np.linspace(points.domain_length.min(),points.domain_length.max(),100)
    plt.scatter(points.domain_length,points.length_url,s=8,alpha=.25)
    plt.plot(xx,np.polyval(coefficient,xx),color='red');plt.xlabel('Domain length');plt.ylabel('URL length');plt.show()
    ''','تساوي العدد يفيد في البيانات الملتوية، بينما equal-width قد يترك bins شبه فارغة. الخط الأحمر تقريب علاقة في بيانات التدريب وليس مودل تصنيف أو دليل علاقة سببية. تعلّم bin edges من جميع البيانات قبل CV يسبب تسريبًا؛ لن نفعل ذلك.')

step('القيم المتطرفة: DBSCAN وIQR ومراجعة بشرية','Lab 2 §10.5–10.6',
     'نستخدم1000 سجل تدريب و3 خصائص فقط لتحديد نقاط تستحق المراجعة، بعد التعويض والتوحيد. لا نحذف تلقائيًا ما يسميه DBSCAN ضوضاء.',r'''
    outlier_columns=['length_url','domain_length','time_response']
    block=train_semantic[outlier_columns].head(1000)
    clean_block=SimpleImputer(strategy='median').fit_transform(block)
    scaled_block=StandardScaler().fit_transform(clean_block)
    db=DBSCAN(eps=.7,min_samples=10).fit(np.asarray(scaled_block))
    q1,q3=block.length_url.quantile([.25,.75]);iqr=q3-q1
    review=block.copy()
    review['flag_iqr']=(block.length_url<q1-1.5*iqr)|(block.length_url>q3+1.5*iqr)
    review['flag_dbscan']=db.labels_==-1
    display(review[review.flag_iqr|review.flag_dbscan].head(10))
    print('DBSCAN cluster/noise counts:',pd.Series(db.labels_).value_counts().to_dict())
    review.to_csv(OUTPUT/'outlier_review_training.csv',index=False)
    ''','-1 في ناتج DBSCAN تعني ضوضاء بحسب eps المحدد؛ تختلف عن -1 في مصدر البيانات. الصفوف المعلّمة لا تثبت وجود خطأ ولا تحذف من التدريب. تغيير eps أو الخصائص قد يغير القائمة.')

step('عينات تدريب للتجارب السريعة','Lab 2 §11؛ وقت Filters/Wrappers في Lab 3',
     'نختار مجموعات كاملة من التدريب لتجارب الشرح المحدودة، ونحفظ عينة6000 للبحث و1200 للتجارب الأثقل. التدريب النهائي لاحقًا يستخدم كل35,187 سجلًا. لا نسحب عينة من الاختبار.',r'''
    def grouped_sample(X,y,groups,limit,seed=42):
        keys=np.unique(groups).copy();np.random.default_rng(seed).shuffle(keys)
        counts=pd.Series(groups).value_counts();selected=[];size=0
        for key in keys:
            selected.append(key);size+=int(counts[key])
            if size>=limit:break
        mask=np.isin(groups,selected)
        return X.loc[mask].reset_index(drop=True),y.loc[mask].reset_index(drop=True),groups[mask]
    # @title وقت التجارب — حد البحث فقط؛ لا يقلص التدريب النهائي
    SEARCH_ROWS = 6000 # @param {type:"integer"}
    if not 1200<=SEARCH_ROWS<=len(X_train):raise ValueError('SEARCH_ROWS بين1200 وحجم التدريب.')
    A,ay,ag=grouped_sample(X_train,y_train,g_train,SEARCH_ROWS)
    E,ey,eg=grouped_sample(X_train,y_train,g_train,1200)
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(A,ay,ag))
    efolds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(E,ey,eg))
    assert all(not set(ag[tr])&set(ag[va]) for tr,va in folds)
    display(pd.DataFrame({'all_training':y_train.value_counts(normalize=True),'search_sample':ay.value_counts(normalize=True),'teaching_sample':ey.value_counts(normalize=True)}))
    print('Search:',len(A),'| Teaching:',len(E),'| Final fit:',len(X_train))
    ''','قد يتجاوز العدد المطلوب بصفوف قليلة لحفظ المجموعة كاملة. نسبة الفئات قريبة وليست مفروضة بدقة. CV هنا3 طيات للتشغيل التفاعلي؛ البحث الرسمي السابق كان5 طيات، فلا تخلط درجات التجربتين.')

step('التفكيك والتجميع وهندسة الخصائص','Lab 2 §12',
     'نعرض أطوال الأجزاء ونسبها إلى طول الرابط وتجميعها حسب الفئة. الأعمدة المشتقة لا تدخل النموذج النهائي إلا إذا قورنت داخل Pipeline؛ مجرد إضافة أعمدة لا يضمن التحسن.',r'''
    engineered=SentinelFeatures(engineer=True).fit_transform(E)
    ratio_columns=[c for c in engineered if c.endswith('_per_length') or c=='domain_length_fraction']
    display(engineered[ratio_columns].head())
    aggregate=E[['length_url','domain_length','qty_dot_url']].assign(phishing=ey).groupby('phishing').agg(['mean','median'])
    display(aggregate.round(3))
    ''','النسبة تميّز عدد الرموز المطلق عن كثافتها. تجميع الفئات وصف للتدريب فقط؛ لا تستخدم متوسطًا حسب الفئة كخاصية لسجل جديد لأن إجابته غير معروفة.')

step('Scaling: الصيغ وسبب اختلاف المقاييس','Lab 2 §§14–17؛ Lab 5 §14؛ Lab 6 §26',
     'نقارن StandardScaler وMinMaxScaler والصيغة اليدوية على التدريب. المسافات والحدود الخطية حساسة للمقياس، أما الشجرة فتعتمد على مقارنات عتبات.',r'''
    scale_demo=train_semantic[['length_url','domain_length']].head(1000)
    standardized=StandardScaler().fit_transform(scale_demo)
    manual=(scale_demo-scale_demo.mean())/scale_demo.std(ddof=0)
    np.testing.assert_allclose(standardized,manual,atol=1e-12)
    display(pd.DataFrame({'raw_mean':scale_demo.mean(),'standard_mean':standardized.mean(),'standard_std':standardized.std(ddof=0)}))
    display(MinMaxScaler().fit_transform(scale_demo).head())
    print('Column ranges:',(scale_demo.max()-scale_demo.min()).to_dict())
    ''','متوسط standardized قريب من0 والانحراف1. ddof=0 يطابق StandardScaler. لا نعمل fit للـScaler على التحقق؛ التحويلات ستُعاد داخل طياتCV في المقارنات اللاحقة.')

step('الترميز: Ordinal مقابل One-hot','Lab 2 §§18–19؛ Lab 7 §19.2',
     'بياناتنا رقمية مسبقًا؛ لا نحتاج One-hot لكل العدادات. نستخدم مثالًا صغيرًا مستقلًا لشرح اختلاف الترميز، ثم نشرح لماذا لا نعامل ASN كقيمة مستمرة.',r'''
    categories=pd.DataFrame({'part':['domain','path','query','domain']})
    ordinal=OrdinalEncoder().fit_transform(categories)
    onehot=OneHotEncoder(sparse_output=False,handle_unknown='ignore').fit_transform(categories)
    display(categories.join(ordinal.add_prefix('ordinal_')))
    display(onehot)
    print('Toy example only. Numeric counts in the real dataset are not categories.')
    ''','Ordinal يفرض ترتيبًا ومسافات بين فئات غير مرتبة. One-hot يحفظ الفئات دون ترتيب لكنه يزيد الأبعاد. هذا مثال توضيحي، وليس خاصية جديدة للمشروع.')

step('تعريف Pipeline مشترك قابل لإعادة الاستخدام','Lab 2 §27؛ baseline في Lab 3',
     'ننسخ NumericExperiment وRedundancyFilter من شغل المشروع، ثم نبني Pipeline يعيد fit لكل تحويل داخل كل طية. لا يتم استيراد src أو الاعتماد على ملفات خارج هذا الدفتر.',
     definitions['NumericExperiment']+'\n\n'+definitions['RedundancyFilter']+'\n\n'+definitions['classifier']+'\n\n'+definitions['make_pipeline']+'\n\n'+definitions['scores']+'\n\n'+definitions['metrics']+r'''

FAMILIES=['Logistic Regression','SVM','Decision Tree']
def cv_ap(pipe,X=E,y=ey,cv=efolds):
    return cross_val_score(pipe,X,y,cv=cv,scoring='average_precision',n_jobs=1,error_score='raise')
display(make_pipeline('Logistic Regression'))
print('Pipeline defined. Fit happens in the next experiment cells.')
''','ترتيب الخطوات semantic→impute→numeric→scale→optional selection/resampling→model. Pipeline يحمي حدود التدريب. القيم التجريبية ليست كلها مجمّعة داخل مودل واحد؛ سنقارن كل خيار على نفس الطيات.')

step('Baseline موحّد للنماذج الثلاثة','Lab 3 §8؛ Lab 5 §15؛ Lab 6 §27',
     'نحسب متوسط Average Precision لكل مودل في3 طيات على نفس عينة1200. AP ينظر لترتيب درجات الفئة الإيجابية عبر العتبات، فلا نستبدله بالدقة فقط.',r'''
    baseline=[]
    for family in FAMILIES:
        start=time.perf_counter();values=cv_ap(make_pipeline(family))
        baseline.append({'family':family,'cv_AP':values.mean(),'fold_sd':values.std(ddof=1),'seconds':time.perf_counter()-start})
    display(pd.DataFrame(baseline).round(4))
    dummy=DummyClassifier(strategy='most_frequent').fit(E,ey)
    print('Dummy training accuracy:',dummy.score(E,ey),'| positive recall:',recall_score(ey,dummy.predict(E)))
    ''','الجدول ناتج fit فعلي داخل الطيات وليس أرقامًا مخزنة. قد يختلف ترتيب هذه العينة عن التدريب الكامل. baseline مجرد نقطة بداية؛ لا نعلن الفائز النهائي من1200 سجل.')

step('مقارنة التعويض والتحويلات وScaling لكل مودل','Lab 2 §§9،15،17؛ Lab 6 §18',
     'نطبق نفس خيارات التحضير على النماذج الثلاثة لتوضيح أثرها. كل تجربة تتغير فيها خطوة محددة فقط، وتتعلّم التحويلات من طية التدريب.',r'''
    variants={'default':{},'mean_imputation':{'impute':'mean'},'minmax':{'scale':'minmax'},
              'no_scaling':{'scale':'none'},'robust_scaling':{'scale':'robust'},
              'log_transform':{'numeric':'log'},'training_clip':{'numeric':'clip'},
              'quantile_bins':{'numeric':'bins_quantile'},'ratios':{'engineer':True}}
    prep_rows=[]
    for family in FAMILIES:
        for variant,options in variants.items():
            values=cv_ap(make_pipeline(family,**options))
            prep_rows.append({'family':family,'variant':variant,'cv_AP':values.mean()})
    preparation=pd.DataFrame(prep_rows)
    display(preparation.pivot(index='variant',columns='family',values='cv_AP').round(4))
    preparation.to_csv(OUTPUT/'preparation_comparison.csv',index=False)
    ''','قارن داخل عمود المودل وعلى الطيات نفسها. تحسّن صغير قد يكون ضوضاء عينة؛ لا نضيف كل التحويلات لأن بعضها يخدم غرضًا متعارضًا. تحذير تقاربSVM عند غيابScaling نتيجة تعليمية يجب قراءتها.')

step('Resampling وأوزان الفئات: هل نحتاجها؟','Lab 2 §§22–24',
     'نجرّب undersampling وoversampling وSMOTE داخل التدريب فقط. البيانات قريبة من التوازن، لذلك التطبيق تجربة مقارنة ولا يعني أن التوازن الأصلي مشكلة.',r'''
    sampling_rows=[]
    samplers={'none':None,'under':RandomUnderSampler(random_state=42),
              'over':RandomOverSampler(random_state=42),'SMOTE':SMOTE(random_state=42)}
    for family in FAMILIES:
        for name,sampler in samplers.items():
            values=cv_ap(make_pipeline(family,sampler=sampler))
            sampling_rows.append({'family':family,'method':name,'cv_AP':values.mean()})
        weighted=LogisticRegression(solver='liblinear',class_weight='balanced',max_iter=2000) if family=='Logistic Regression' else LinearSVC(class_weight='balanced',max_iter=5000,random_state=42) if family=='SVM' else DecisionTreeClassifier(max_depth=8,min_samples_leaf=10,class_weight='balanced',random_state=42)
        sampling_rows.append({'family':family,'method':'class_weight','cv_AP':cv_ap(make_pipeline(family,model=weighted)).mean()})
    display(pd.DataFrame(sampling_rows).pivot(index='method',columns='family',values='cv_AP').round(4))
    ''','لا تتم إعادة موازنة التحقق أو الاختبار. SMOTE قد يصنع قيمًا كسرية للعدادات والمؤشرات؛ النتيجة الرقمية وحدها لا تضمن واقعية السجلات الصناعية. سنوضح SMOTENC بمثال منفصل.')

step('SMOTE خطوة بخطوة وSMOTENC للمؤشرات','Lab 2 §23',
     'ننشئ مثالًا اصطناعيًا غير متوازن لشرح الاستيفاء، ثم نستخدم SMOTENC لمعالجة المؤشر كفئة. لا نغيّر بيانات المشروع بهذا المثال.',r'''
    rng=np.random.default_rng(42)
    toy_X=pd.DataFrame({'numeric':rng.normal(size=60),'flag':rng.integers(0,2,60).astype(float)})
    toy_y=np.array([0]*45+[1]*15)
    regular,regular_y=SMOTE(random_state=42).fit_resample(toy_X,toy_y)
    categorical,categorical_y=SMOTENC(categorical_features=[1],categorical_encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False),random_state=42).fit_resample(toy_X,toy_y)
    display(pd.DataFrame({'before':pd.Series(toy_y).value_counts(),'SMOTE':pd.Series(regular_y).value_counts(),'SMOTENC':pd.Series(categorical_y).value_counts()}))
    print('SMOTE flag values:',np.unique(np.asarray(regular)[:,1])[:12])
    print('SMOTENC flag values:',np.unique(np.asarray(categorical)[:,1]))
    p=np.array([1.,2.]);q=np.array([3.,4.]);lam=.35
    print('Synthetic neighbor interpolation:',p+lam*(q-p))
    ''','السجل الصناعي بين جارَين وليس نسخة حقيقية جُمعت من موقع. SMOTENC يحافظ على قيم المؤشر الفئوية. هذا يشرح لماذا لا نطبّقSMOTE تلقائيًا على جميع أنواع الخصائص.')

markdown('# الجزء الثاني — Feature Selection مثل Lab 3\n\nطرق الاختيار بدائل تجريبية. سنضع الاختيار داخل Pipeline عند حسابCV. توجد تشخيصات تدريب منفصلة لا تُقدّم كدرجات تعميم.')

step('Variance وCorrelation وVIF','Lab 3 §9؛ Lab 6 §11',
     'نزيل الثابت ونقيس الترابط ونحسبVIF على8 خصائص تدريب. هذا يوضح التكرار وتعدد الترابط؛ VIF ليس ترتيبًا مباشرًا لفائدة كل عمود.',r'''
    pre=Pipeline([('semantic',SentinelFeatures()),('impute',FrameImputer()),('scale',StandardScaler())])
    Z=pre.fit_transform(E,ey)
    selector=VarianceThreshold().fit(Z)
    print('Before/after zero-variance filter:',Z.shape[1],int(selector.get_support().sum()))
    diagnostic_cols=[c for c in ['length_url','domain_length','qty_dot_url','qty_hyphen_url','time_response','time_domain_activation','qty_redirects','tls_ssl_certificate'] if Z[c].std()>0]
    sns.heatmap(Z[diagnostic_cols].corr(),annot=True,fmt='.2f',cmap='coolwarm',vmin=-1,vmax=1);plt.show()
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    vif=np.column_stack([np.ones(len(Z)),np.asarray(Z[diagnostic_cols])])
    display(pd.DataFrame({'feature':diagnostic_cols,'VIF':[variance_inflation_factor(vif,i+1) for i in range(len(diagnostic_cols))]}))
    ''','VarianceThreshold يحذف الأعمدة الثابتة. الارتباط القوي قد يعني تكرارًا أو اعتمادًا حقيقيًا؛ VIF كبير/لانهائي يعني أن التفسير المنفصل للمعاملات صعب، ولا يثبت أن الخاصية عديمة الفائدة.')

step('Supervised filters: ANOVA وMutual Information وChi-square','Lab 3 §10',
     'نحسبScore لكل خاصية مقابل الفئة في عينة التدريب. ANOVA يبحث فروق المتوسطات، وMI اعتمادات أوسع، وChi-square يحتاج قيمًا غير سالبة. هذا عرض ترتيب فقط؛ اختيارCV لاحقًا داخلPipeline.',r'''
    f_scores,_=f_classif(Z,ey)
    mi_scores=mutual_info_classif(Z,ey,random_state=42)
    nonnegative=MinMaxScaler().fit_transform(Z)
    chi_scores,_=chi2(nonnegative,ey)
    filter_scores=pd.DataFrame({'feature':Z.columns,'ANOVA':f_scores,'MI':mi_scores,'chi2':chi_scores})
    display(filter_scores.sort_values('MI',ascending=False).head(12))
    print('Target is excluded:',TARGET not in Z.columns)
    ''','ترتيبMI ليس بالضرورة ترتيبANOVA. بعض التحذيرات بسبب أعمدة ثابتة متوقعة وتراجع معVarianceThreshold. الفلاتر الفردية لا ترى كل التفاعلات أو التكرار بين الخصائص.')

step('كم خاصية نحتفظ؟ مقارنة KBest وPercentile وRedundancy','Lab 3 §§9.4،10.1،11',
     'نكرر الاختيار على كل مودل باستخدام الطيات نفسها، ونجرب10 و40 خاصية ونسبة25% وفلترالترابط. fit للاختيار يحدث داخلكل طية.',r'''
    selection_rows=[]
    selection_options={'all':None,'KBest10':SelectKBest(f_classif,k=10),'KBest40':SelectKBest(f_classif,k=40),
                       'percentile25':SelectPercentile(f_classif,percentile=25),'correlation95':RedundancyFilter(.95)}
    for family in FAMILIES:
        for name,selector in selection_options.items():
            values=cv_ap(make_pipeline(family,selector=selector))
            selection_rows.append({'family':family,'method':name,'cv_AP':values.mean()})
    selection_results=pd.DataFrame(selection_rows)
    display(selection_results.pivot(index='method',columns='family',values='cv_AP').round(4))
    selection_results.to_csv(OUTPUT/'selection_comparison.csv',index=False)
    ''','الهدف مقارنة المودل معوبدون اختيار، لا افتراض أن10 أفضل دائمًا. الأفضل علىهذه التجارب الكثيرة قد يكون متفائلًا؛ عرضحدودالعينة مهمفي التقرير.')

step('Wrappers: Forward وBackward وExhaustive','Lab 3 §12؛ مقارنة تكلفة البحث §18',
     'نقيد Wrappers بست خصائص و600 سجل تدريب حتىيبقى التشغيل معقولًا. الكود ظاهر: نجرّبمجموعات ميزات ونقيّم Pipeline كاملًافي3طيات. لا نختار على بياناتالتحقق.',r'''
    wrapper_cols=['length_url','domain_length','qty_dot_url','time_response','time_domain_activation','qty_redirects']
    W,wy,wg=grouped_sample(E,ey,eg,600)
    wfolds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(W,wy,wg))
    def subset_score(cols):
        pipe=make_pipeline('Logistic Regression')
        return cross_val_score(pipe,W[list(cols)],wy,cv=wfolds,scoring='average_precision',error_score='raise').mean()
    forward=[];forward_log=[]
    while len(forward)<3:
        candidates=[(subset_score(forward+[c]),c) for c in wrapper_cols if c not in forward]
        value,chosen=max(candidates);forward.append(chosen)
        forward_log.append({'added':chosen,'cv_AP':value})
    backward=wrapper_cols.copy();backward_log=[]
    while len(backward)>3:
        candidates=[(subset_score([x for x in backward if x!=c]),c) for c in backward]
        value,removed=max(candidates);backward.remove(removed)
        backward_log.append({'removed':removed,'cv_AP':value})
    exhaustive=[{'features':cols,'cv_AP':subset_score(cols)} for k in range(1,7) for cols in combinations(wrapper_cols,k)]
    display(pd.DataFrame(forward_log));display(pd.DataFrame(backward_log))
    display(pd.DataFrame(exhaustive).sort_values('cv_AP',ascending=False).head(5))
    print('Exhaustive subsets:',len(exhaustive),'not 2^111.')
    ''','Forward قد يختلفعنBackward لأنكليهما بحثجشع. Exhaustive هنا63مجموعة فقط؛ تطبيقه على111خاصية غيرعملي. الدرجات داخلية للاختيار وليست أداءاختبار مستقل.')

step('RFE واختيار العدد بالـCV بدل RFECV غير الآمن','Lab 3 §13',
     'نضعRFE داخلPipeline ثم نبحثعددالخصائص بـGridSearchCV مجموعاتي. هذايحافظعلىfit المعالجةداخلطيات الاختيار بدلتهيئةكلالبيانات قبلRFECV.',r'''
    rfe_model=LogisticRegression(solver='liblinear',max_iter=2000,random_state=42)
    rfe_pipe=make_pipeline('Logistic Regression',selector=RFE(rfe_model,n_features_to_select=20,step=.25))
    rfe_grid=GridSearchCV(rfe_pipe,{'select__n_features_to_select':[10,30]},cv=efolds,scoring='average_precision',n_jobs=1,error_score='raise')
    rfe_grid.fit(E,ey)
    display(pd.DataFrame(rfe_grid.cv_results_)[['param_select__n_features_to_select','mean_test_score','std_test_score']])
    print('Best count:',rfe_grid.best_params_)
    ''','RFE يحذفالأضعف تدريجيًا. أفضلعدد يعودلعينةالتدريب وهذهالطيات فقط. اختيارالعددبـCV لايعني تحويلأفضلدرجةداخليةإلىنتيجةنهائية.')

step('Embedded selection: L1 والشجرة وPermutation importance','Lab 3 §14؛ Lab 7 §17.1',
     'نقارنSelectFromModel معL1 وشجرةداخلCV. ثم نعرضPermutation علىجزءممسوك منالتدريب لشرحكيفينقصAP عندخلطعمود؛ لا نفتحالاختبار.',r'''
    embedded=[]
    for name,estimator in [('L1',LogisticRegression(penalty='l1',solver='liblinear',C=.1,max_iter=2000)),
                           ('tree',DecisionTreeClassifier(max_depth=5,min_samples_leaf=10,random_state=42))]:
        pipe=make_pipeline('Logistic Regression',selector=SelectFromModel(estimator,threshold='mean'))
        embedded.append({'selector':name,'cv_AP':cv_ap(pipe).mean()})
    display(pd.DataFrame(embedded))
    tr,va=efolds[0]
    importance_model=make_pipeline('Decision Tree').fit(E.iloc[tr],ey.iloc[tr])
    permutation=permutation_importance(importance_model,E.iloc[va],ey.iloc[va],scoring='average_precision',n_repeats=3,random_state=42)
    permutation_table=pd.DataFrame({'feature':E.columns,'importance_mean':permutation.importances_mean,'importance_sd':permutation.importances_std})
    display(permutation_table.sort_values('importance_mean',ascending=False).head(10))
    ''','أهميةسالبةممكنة بسببضوضاءالعينةأوالترابط. الشجرةتملكأهميةانخفاضشوائب، لكنهاقدتفضلأعمدةمتعددةالقيم؛Permutation مكملوليسدليلسببية. L1 قد يصفرمعاملاتلكنلايعنيأنالخاصيةلاتفيدمودلًاآخر.')

step('PCA: استخراج مكونات مقابل اختيار أعمدة','Lab 3 §15',
     'نتعلمPCA منالتدريبالموحّد ونرسمالتباينالمفسر، ثم نقارن20مكونًا للنماذجالثلاثةداخلCV. المكونتركيبمنخصائص، وليسعمودًاأصليًا.',r'''
    pca=PCA(random_state=42).fit(Z)
    plt.plot(np.arange(1,len(pca.explained_variance_ratio_)+1),np.cumsum(pca.explained_variance_ratio_))
    plt.axhline(.95,color='red',ls='--');plt.xlabel('Components');plt.ylabel('Cumulative explained variance');plt.show()
    pca_rows=[]
    for family in FAMILIES:
        values=cv_ap(make_pipeline(family,selector=PCA(n_components=20,random_state=42)))
        pca_rows.append({'family':family,'PCA20_cv_AP':values.mean()})
    display(pd.DataFrame(pca_rows))
    ''','95% منتباينX ليست95% مندقةالتصنيف. PCA غيرمراقب وقديحذفاتجاهًا مهمًاللفئة، ويقللوضوحالأسماء. NystroemاللاحقفيSVM تقريبkernelوليسPCA.')

step('الضوضاء ولعنة الأبعاد وتسريب الاختيار','Lab 3 §§5،7،16',
     'نضيفأعمدةضوضاءللتدريبفقط ونقارنCV لنفسالمودل. نوضحقاعدةأنSelectKBest يجبأنيكونداخلPipeline؛ ولا نستخدمIDأوالهدفكمتنبئ.',r'''
    noise_rng=np.random.default_rng(42)
    noisy=E.copy()
    for j in range(20):noisy[f'noise_{j}']=noise_rng.normal(size=len(E))
    clean_score=cv_ap(make_pipeline('Logistic Regression')).mean()
    noisy_score=cv_ap(make_pipeline('Logistic Regression'),X=noisy).mean()
    print('No noise:',round(clean_score,4),'| +20 noise columns:',round(noisy_score,4))
    print('Features required by a 10-bin grid in d dimensions:')
    display(pd.DataFrame({'dimensions':[2,5,10,20],'grid_cells':[10**d for d in [2,5,10,20]]}))
    print('Correct: Pipeline(preprocess, select, classifier) → CV.fit(training only)')
    ''','زيادةالميزات قدتساعدأوتضر، ولايلزمأنهذاالمثالينخفضدائمًا. البحثعشراتالمراتيؤديإلىتفاؤلفيالاختيار. تعليمTarget/IDكمتنبئخاطئحتىلوأعطىدرجةعالية.')

markdown('# الجزء الثالث — Logistic Regression مثل Lab 6\n\nالتصنيف اللوجستي هو النموذج الأول. الانحدار الخطي يظهر في ملحق تعليمي منفصل لأن هدف مشروعنا ثنائي.')

step('من z إلى Sigmoid واحتمال الفئة','Lab 6 §§21،23',
     'نرسمالدالةاللوجستيةونثبتكيفتحولمجموعًاخطيًاإلىرقمبين0و1. ندرّبLogisticعلىعينةالتدريبونقارنالصيغةاليدويةمعpredict_proba.',r'''
    z_grid=np.linspace(-8,8,200)
    plt.plot(z_grid,expit(z_grid));plt.axhline(.5,color='gray',ls='--');plt.xlabel('z');plt.ylabel('sigmoid(z)');plt.show()
    logistic_demo=make_pipeline('Logistic Regression').fit(E,ey)
    logistic_X=logistic_demo[:-1].transform(E.head(5))
    classifier_demo=logistic_demo.named_steps['model']
    z=np.asarray(logistic_X)@classifier_demo.coef_[0]+classifier_demo.intercept_[0]
    manual_probability=expit(z)
    np.testing.assert_allclose(manual_probability,logistic_demo.predict_proba(E.head(5))[:,1])
    display(pd.DataFrame({'z':z,'sigmoid':manual_probability,'actual':ey.head(5)}))
    ''','احتمالالتصيّديزيدمعz. .5عتبةافتراضيةوليستواجبًاثابتًا. احتمالاتالمودلليستضمانًالمعايرتهاعلىمواقعحقيقية؛لابدمنبياناتتحققخارجيقبلتطبيقأمني.')

step('المعاملات وOdds ratios','Lab 6 §23.1',
     'نربطالمعاملاتبالخصائصالمحوّلةونحسبexp(coef). المعاملاتبعدStandardScaler، لذاحجمهامقابلزيادةانحرافمعياريوليسزيادةوحدةخام.',r'''
    coefficient_table=pd.DataFrame({'feature':logistic_X.columns,'coefficient':classifier_demo.coef_[0]})
    coefficient_table['odds_ratio']=np.exp(coefficient_table.coefficient)
    display(coefficient_table.reindex(coefficient_table.coefficient.abs().sort_values(ascending=False).index).head(12))
    print('Intercept:',classifier_demo.intercept_[0])
    ''','الموجبيدفعنحو1والسالبنحو0معثباتالباقينموذجيًا. الترابطوالعقوبةيجعلانالتفسيرمحدودًا؛Odds ratioليسزيادةمباشرةفينسبةالاحتمالولايثبتسببية.')

step('Regularization وC وSGD','Lab 6 §§25–26',
     'نقارنL1وL2وCداخلCV. ثم نعرضSGDClassifier بخسارةlog_lossلتوضيحالتدرجوأثرScaling. نفسالطياتتحافظعلىعدالةالمقارنة.',r'''
    lr_grid=GridSearchCV(make_pipeline('Logistic Regression'),
        {'model__C':[.01,.1,1],'model__penalty':['l1','l2']},cv=efolds,scoring='average_precision',n_jobs=1,error_score='raise')
    lr_grid.fit(E,ey)
    display(pd.DataFrame(lr_grid.cv_results_)[['param_model__penalty','param_model__C','mean_test_score']])
    sgd_rows=[]
    for scale in ['none','standard']:
        sgd=SGDClassifier(loss='log_loss',max_iter=2000,tol=1e-4,random_state=42)
        sgd_rows.append({'scale':scale,'cv_AP':cv_ap(make_pipeline('Logistic Regression',model=sgd,scale=scale)).mean()})
    display(pd.DataFrame(sgd_rows))
    ''','CأصغريعنيRegularizationأقوىفيLogisticRegression. L1يشجعالأصفار،L2يصغرالمعاملات. SGDهوأسلوبتحسينلنفسنوعالتصنيفبخسارةلوجستية،وليسمودلًارابعًارسميًا.')

markdown('# الجزء الرابع — Support Vector Machines مثل Lab 5')

step('Hyperplane وMaximum margin وSupport vectors','Lab 5 §§5–8',
     'نستخدمبياناتثنائيةالأبعاداصطناعيةليكونالرسممفهومًا. نرسمحدالقراروالهامشوالنقاطالداعمة،ثمنقارنإشارةdecision_functionبالتصنيف.',r'''
    G,gy=make_blobs(n_samples=80,centers=2,random_state=6,cluster_std=1.0)
    geometry=SVC(kernel='linear',C=1).fit(G,gy)
    fig,ax=plt.subplots()
    ax.scatter(G[:,0],G[:,1],c=gy,cmap='coolwarm',s=25)
    DecisionBoundaryDisplay.from_estimator(geometry,G,response_method='decision_function',plot_method='contour',levels=[-1,0,1],colors='black',linestyles=['--','-','--'],ax=ax)
    ax.scatter(geometry.support_vectors_[:,0],geometry.support_vectors_[:,1],s=100,facecolors='none',edgecolors='black')
    plt.title('Synthetic geometry: margin and support vectors');plt.show()
    print('Support vectors per class:',geometry.n_support_)
    display(pd.DataFrame({'decision':geometry.decision_function(G[:5]),'predict':geometry.predict(G[:5])}))
    ''','الدوائرالكبيرةهيSupportvectorsللـSVCالدقيق. الخط0حدالفصل،و±1للهوامشالقياسية. لا تفسرنقاطNystroemفيالمودلالكبيرعلىأنهاSupportvectors؛هيlandmarksلتقريبkernel.')

step('Kernel trick ومقارنة Linear وRBF وPolynomial وSigmoid','Lab 5 §§11–16',
     'نرسمبياناتدوائرلتوضيحالحاجةللحدودغيرالخطية. ثمنجربkernelsعلىعينة1200تدريب،بدلإجراءبحثSVCدقيقمكلفعلىكل58ألفسجل.',r'''
    circles,cy=make_circles(n_samples=180,factor=.35,noise=.07,random_state=42)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,kernel in zip(axes,['linear','rbf']):
        toy=SVC(kernel=kernel,C=10,gamma='scale').fit(circles,cy)
        DecisionBoundaryDisplay.from_estimator(toy,circles,response_method='predict',alpha=.2,ax=ax)
        ax.scatter(circles[:,0],circles[:,1],c=cy,cmap='coolwarm',s=15);ax.set_title(kernel)
    plt.show()
    kernel_rows=[]
    for kernel in ['linear','rbf','poly','sigmoid']:
        model=SVC(kernel=kernel,C=1,gamma='scale',max_iter=20000)
        kernel_rows.append({'kernel':kernel,'cv_AP':cv_ap(make_pipeline('SVM',model=model)).mean()})
    display(pd.DataFrame(kernel_rows))
    ''','RBFيحلشكلالدوائرأفضلمنالحدالخطيعادةً؛هذامثالتعليميوليسأداءDataset. SVCالدقيققديبطؤمععددالصفوف؛لذلكنستخدمتقريبRBFللبحثوالتدريبالكبير.')

step('C وGamma ودرجة القرار مقابل الاحتمال','Lab 5 §§9،13،17،18.3',
     'نرسمأثرCوgammaعلىCVلعينةالتدريب،بدلضبطهماعلىالاختبار. لا نشغلprobability=Trueلمجردعرضنسبةثقةغيرمتحققة.',r'''
    svm_grid=GridSearchCV(make_pipeline('SVM',model=SVC(kernel='rbf',max_iter=20000)),
        {'model__C':[.1,1,10],'model__gamma':[.001,.01,.1]},cv=efolds,scoring='average_precision',n_jobs=1,error_score='raise')
    svm_grid.fit(E,ey)
    svm_curve=pd.DataFrame(svm_grid.cv_results_)
    display(svm_curve[['param_model__C','param_model__gamma','mean_test_score']])
    sns.heatmap(svm_curve.pivot(index='param_model__C',columns='param_model__gamma',values='mean_test_score'),annot=True,fmt='.3f');plt.title('Training-only RBF search');plt.show()
    print('Best bounded-sample setting:',svm_grid.best_params_)
    print('SVM outputs decision scores, not probabilities.')
    ''','Cيكبرتسامحالعقوبةأقلفقديقللانتظامالمودل؛gammaأكبرحدأكثرمحلية. أعلىAPداخلGridمتفائللأنهالذيبحثناعنهوليسدرجةاختبار. SVMscoreقدتكونسالبةأوأكبرمن1وهذاطبيعي.')

markdown('# الجزء الخامس — Decision Trees مثل Lab 7')

step('Gini وEntropy واختيارRoot بقرارواحد','Lab 7 §§9–11',
     'نقارنDecisionstumpعلىأربعخصائصبعدتعويضالتدريب. نقرأالشوائبالجذريةوالشائبةالموزونةللأبناء؛أقلهابعدالانقساميعنيفصلًاأفضللهذهالخطوة.',r'''
    tree_pre=Pipeline([('semantic',SentinelFeatures()),('impute',FrameImputer())])
    T=tree_pre.fit_transform(E,ey)
    stumps=[]
    for criterion in ['gini','entropy']:
        for feature in ['length_url','domain_length','time_response','time_domain_activation']:
            stump=DecisionTreeClassifier(max_depth=1,criterion=criterion,random_state=42).fit(T[[feature]],ey)
            t=stump.tree_;l=t.children_left[0];r=t.children_right[0]
            weighted=(t.n_node_samples[l]*t.impurity[l]+t.n_node_samples[r]*t.impurity[r])/t.n_node_samples[0]
            stumps.append({'criterion':criterion,'feature':feature,'threshold':t.threshold[0],'root_impurity':t.impurity[0],'weighted_children':weighted})
    display(pd.DataFrame(stumps).sort_values(['criterion','weighted_children']))
    ''','GiniوEntropyمقياسانمختلفان،فلا نقارنأرقامهمامباشرة؛نقارنداخلنفسcriterion. الشجرةتختارالخاصيةالمناسبةلكلعقدة،لا ترتيبًاعالميًاثابتًالكلالأفرع.')

step('نمو الشجرة وOverfitting وPre-pruning','Lab 7 §§12،14–15',
     'نرسمشجرةصغيرةونقارنعمق1و3و8وغيرمحدودعلىطيةتدريبممسوكة. التدريبقديرتفعإلىالكمالبينماالجزءالممسوكيضعف.',r'''
    tr,va=efolds[0];depth_rows=[]
    for depth in [1,3,8,None]:
        model=make_pipeline('Decision Tree',model=DecisionTreeClassifier(max_depth=depth,random_state=42)).fit(E.iloc[tr],ey.iloc[tr])
        depth_rows.append({'depth':str(depth),'train_accuracy':model.score(E.iloc[tr],ey.iloc[tr]),'heldout_AP':average_precision_score(ey.iloc[va],scores(model,E.iloc[va])),
                           'leaves':model.named_steps['model'].get_n_leaves()})
    display(pd.DataFrame(depth_rows))
    shallow=DecisionTreeClassifier(max_depth=2,min_samples_leaf=20,random_state=42).fit(T,ey)
    plt.figure(figsize=(16,7));plot_tree(shallow,feature_names=T.columns,class_names=['Legitimate','Phishing'],filled=True,rounded=True,fontsize=8);plt.show()
    print(export_text(shallow,feature_names=list(T.columns)))
    ''','ألوانالعقدتمثلالفئةالغالبـة،والورقةتصدرالتوقع. شجرةأعمققدتحفظالبيانات. max_depthوmin_samples_leafوmax_leaf_nodesأدواتpre-pruning،ونختارهابالتدريب/CVلا الاختبار.')

step('Post-pruning وCCP alpha','Lab 7 §16',
     'نستخرجمسارالتقليممنجزءتدريبداخلي،ونقيّمعيناتمنalphaباستخدامطياتتدريبأخرى. نعرضالأثرولا نعتمدهلتغييرالمودلالرسمي.',r'''
    inner_train,inner_holdout=efolds[0]
    inner_pre=clone(tree_pre).fit(E.iloc[inner_train],ey.iloc[inner_train])
    inner_T=inner_pre.transform(E.iloc[inner_train])
    path=DecisionTreeClassifier(random_state=42).cost_complexity_pruning_path(inner_T,ey.iloc[inner_train])
    candidate_alphas=np.unique(np.quantile(path.ccp_alphas,[0,.3,.6,.85]))
    pruning=[]
    for alpha in candidate_alphas:
        candidate=make_pipeline('Decision Tree',model=DecisionTreeClassifier(ccp_alpha=float(alpha),random_state=42))
        candidate.fit(E.iloc[inner_train],ey.iloc[inner_train])
        pruning.append({'alpha':alpha,'leaves':candidate.named_steps['model'].get_n_leaves(),
                        'heldout_AP':average_precision_score(ey.iloc[inner_holdout],scores(candidate,E.iloc[inner_holdout]))})
    display(pd.DataFrame(pruning))
    ''','alphaأكبرعادةًيقللالأوراق،ولكنAPقديتحسنأوينخفض. استخراجالمسارمنالجزءالتدريبييمنعاطلاعاختيارalphaعلىالجزءالممسوك. هذهتجربةداخليةصغيرة،وليستمعياراختيارنهائي.')

step('ثبات الشجرة وغياب حاجة Scaling وRandom forest كمقارنةتعليمية','Lab 7 §§19–21',
     'نختبرتساويالتوقعاتبعدتغييررتيبللمقياس،ثمندربخمسأشجارbootstrapوخمسغاباتصغيرةعلىطيةتدريبونقارنأختلافالتوقعات. الغابةمثالتعليمي،وليستمودلًارابعًارسميًا.',r'''
    raw_tree=DecisionTreeClassifier(max_depth=4,random_state=42).fit(T,ey)
    rescaled_tree=DecisionTreeClassifier(max_depth=4,random_state=42).fit(T*1000-7,ey)
    print('Agreement after positive linear rescaling:',np.mean(raw_tree.predict(T)==rescaled_tree.predict(T*1000-7)))
    rng=np.random.default_rng(42);instability=[]
    tr,va=efolds[0]
    for name in ['tree','forest']:
        predictions=[]
        for seed in range(5):
            indices=rng.choice(tr,size=len(tr),replace=True)
            estimator=DecisionTreeClassifier(random_state=seed) if name=='tree' else RandomForestClassifier(n_estimators=30,min_samples_leaf=5,n_jobs=1,random_state=seed)
            candidate=make_pipeline('Decision Tree',model=estimator).fit(E.iloc[indices],ey.iloc[indices])
            predictions.append(candidate.predict(E.iloc[va]))
        p=np.asarray(predictions)
        instability.append({'example':name,'mean_pairwise_disagreement':np.mean([np.mean(p[i]!=p[j]) for i in range(5) for j in range(i)])})
    display(pd.DataFrame(instability))
    ''','التساويقديختلفنادرًابسببالدقةالعائمةوتعادلالانقسامات. bootstrapيظهرحساسيةبنيةالشجرة،والتجميعقديقللالتباين. خمسإعاداتعينةتوضيحصغيروليسدراسةقويةللثبات.')

markdown('# الجزء السادس — تدريب النماذج الثلاثة ومقارنتها بإنصاف\n\nالتجارب السابقة تعليمية على عينات تدريب. الآن ننفذ بحثًا محدودًا، ثم نتدرب على كل سجلات التدريب ونستخدم التحقق فقط. لا نقرأ نتائج اختبار جاهزة ولا نكرر التقييم الرسمي.')

step('GridSearchCV للنماذجالثلاثةعلىنفسالعينةوالطيات','Lab 5 §17؛ Lab 6 §25؛ Lab 7 §15.2',
     'نثبتAPمعيارًاو3طياتوعينةالبحثنفسها. اللوجستييجربC،SVMيجربLinearومقربRBF،والشجرةتجربالعمقوحجمالورقة. نطبعوقتكلبحثوإعداداته.',r'''
    def scalable_svm():
        pipe=make_pipeline('SVM',model=LinearSVC(C=1,max_iter=10000,random_state=42))
        pipe.steps.insert(-1,('kernel_map','passthrough'))
        return pipe
    search_specs={
        'Logistic Regression':(make_pipeline('Logistic Regression'),{'model__C':[.01,.1,1,10]}),
        'SVM':(scalable_svm(),[
            {'kernel_map':['passthrough'],'model__C':[.1,1,10]},
            {'kernel_map':[Nystroem(kernel='rbf',gamma=.01,n_components=100,random_state=42)],'model__C':[1,10]}]),
        'Decision Tree':(make_pipeline('Decision Tree'),{'model__max_depth':[5,10,None],'model__min_samples_leaf':[5,20]})}
    searches={};search_rows=[]
    for family,(pipe,grid) in search_specs.items():
        print('Starting:',family,flush=True);start=time.perf_counter()
        search=GridSearchCV(pipe,grid,cv=folds,scoring='average_precision',refit=True,n_jobs=1,error_score='raise')
        search.fit(A,ay);searches[family]=search
        search_rows.append({'family':family,'cv_AP':search.best_score_,'candidates':len(search.cv_results_['params']),
                            'seconds':time.perf_counter()-start,'training_search_rows':len(A)})
        pd.DataFrame(search.cv_results_).to_csv(OUTPUT/(family.replace(' ','_')+'_search.csv'),index=False)
        print('Finished:',family,'best params:',search.best_params_,flush=True)
    search_table=pd.DataFrame(search_rows).sort_values('cv_AP',ascending=False)
    selected_family=search_table.iloc[0].family
    display(search_table.round(4))
    print('Selected by training CV AP before validation:',selected_family)
    ''','الفائزهناخاصببحثهذهالجلسة؛قديختلفعنSVMالمثبتفيالمشروعالرسميبسببحدودالعينةوالشبكة. grid.best_score_درجةاختياردخلنافيالبحثعنهالذافهيليستاختبارًامحايدًا. Nystroem100landmarksلتوفيرالوقت،وليسالمودلالرسميذي300.')

step('Fitعلىكلالتدريبومقارنةالتحقق','Lab 5 §18؛ Lab 6 §24؛ Lab 7 §17 — adapted to validation',
     'نأخذإعدادكلأسرةمنCVونعيدfitعلى35,187سجلتدريب. نحسبالدقةوالاستدعاءوالنوعيةوF1وAPعلىالتحقق. النماذجلا تتعلممنصفوفالتحقق.',r'''
    models={};validation_scores={};validation_rows=[]
    for family,search in searches.items():
        print('Fitting full training:',family,flush=True)
        start=time.perf_counter();model=clone(search.best_estimator_).fit(X_train,y_train)
        models[family]=model
        s=scores(model,X_val);validation_scores[family]=s
        validation_rows.append({'family':family,'fit_seconds':time.perf_counter()-start,
                                **metrics(y_val,model.predict(X_val),s)})
    validation_table=pd.DataFrame(validation_rows)
    display(validation_table[['family','accuracy','precision','recall','specificity','f1','average_precision','fit_seconds']].round(4))
    validation_table.to_csv(OUTPUT/'session_validation_results.csv',index=False)
    print('Winner remains the training CV choice:',selected_family)
    ''','هذهالأرقامحقيقيةمنالتشغيللكنهاValidationوليستالأرقامالرسميةالمحفوظةللاختبار. قراءةAPمعRecallوSpecificityتظهرالمفاضلة. معيارالفائزلميتغيربعدرؤيةالتحققأوالاختبار.')

step('Confusion matrix وتقاريرالفئتينوROC/PR','Lab 2 §26؛ Lab 5 §18؛ Lab 6 §24؛ Lab 7 §17',
     'نرسممصفوفاتالالتباسلنفسالتحققوتقاريرالفئتين. ROCوPRيستخدمانالدرجاتبدلإجباركلتوقععلىعتبةواحدة.',r'''
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,(family,model) in zip(axes,models.items()):
        prediction=model.predict(X_val)
        ConfusionMatrixDisplay.from_predictions(y_val,prediction,display_labels=['Legitimate','Phishing'],ax=ax,colorbar=False)
        ax.set_title(family)
        print('\n',family,'\n',classification_report(y_val,prediction,target_names=['Legitimate','Phishing'],zero_division=0))
    plt.tight_layout();plt.show()
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for family,s in validation_scores.items():
        RocCurveDisplay.from_predictions(y_val,s,name=family,ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_val,s,name=family,ax=axes[1])
    plt.tight_layout();plt.show()
    ''','FPسليمصُنّفتصيّد؛FNتصيّدصُنّفسليم. PRيشرحPrecision/Recallللفئةالإيجابية. المنحنىالأعلىفيمدىواحدلايعنيأنالمودلأفضلفيكلالعتباتأوكلالاستخدامات.')

step('اختيارThresholdمنالتحققوتحليلالأخطاء','Lab 2 §25؛ Lab 6 §24',
     'نحسبعتبةأعلىF1علىالتحققللمودلالمختاربـCV،ونقارنبالعتبةالافتراضية. نفسالتحققالمستخدملاختيارالعتبةيعطيF1متفائلًا؛لا نقدمهكدرجةاختبارجديدة.',r'''
    chosen=models[selected_family];chosen_scores=validation_scores[selected_family]
    precision,recall,thresholds=precision_recall_curve(y_val,chosen_scores)
    fs=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    session_threshold=float(thresholds[np.argmax(fs)])
    default_threshold=.5 if hasattr(chosen,'predict_proba') else 0.
    threshold_table=pd.DataFrame([{'setting':name,'threshold':threshold,**metrics(y_val,(chosen_scores>=threshold).astype(int),chosen_scores)}
                                  for name,threshold in [('default',default_threshold),('validation_F1',session_threshold)]])
    display(threshold_table[['setting','threshold','precision','recall','specificity','f1']].round(4))
    pred=(chosen_scores>=session_threshold).astype(int)
    errors=pd.DataFrame({'validation_row':np.arange(len(y_val)),'actual':y_val,'predicted':pred,'score':chosen_scores})
    errors['outcome']=np.where((errors.actual==0)&(errors.predicted==1),'False positive',np.where((errors.actual==1)&(errors.predicted==0),'False negative','Correct'))
    display(errors[errors.outcome!='Correct'].groupby('outcome').head(5))
    errors.to_csv(OUTPUT/'validation_predictions.csv',index=False)
    ''','خفضالعتبةيرفعالاستدعاءعادةعلىحسابالإنذاراتالخاطئة. أمثلةالأخطاءمنالتحققوليستروابطمواقعحية. نحتفظبالاختبارالقديممغلقًاولا نستخدمهنجربالعتباتحتىتبدوأفضل.')

step('Learning curve: هلنفيدمنمزيدمنالتدريب؟','Lab 5 §17.3؛ Lab 3 §18',
     'نرسمAPالتدريبوالجزءالممسوكعندثلاثةأحجام،علىعينةالبحثفقط. يأخذlearning_curveفهرسالطياتالمجموعاتيةلمنععبورالتكرار.',r'''
    sizes,training_curve,heldout_curve=learning_curve(clone(searches['Logistic Regression'].best_estimator_),A,ay,
        cv=folds,train_sizes=[.3,.6,1.0],scoring='average_precision',n_jobs=1,error_score='raise',shuffle=True,random_state=42)
    plt.plot(sizes,training_curve.mean(axis=1),marker='o',label='Training AP')
    plt.plot(sizes,heldout_curve.mean(axis=1),marker='o',label='Held-out fold AP')
    plt.xlabel('Training rows within each fold');plt.ylabel('Average precision');plt.legend();plt.show()
    ''','الفجوةالكبيرةقدتشيرلتباين/Overfitting،والدرجاتالمنخفضةكليهماقدتشيرلقصورالمودل. زيادةالبياناتليستضمانًالتحسن،وثلاثنقاطمنحنىو3طياتتقديرتعليمي.')

step('تفسيرتوقّعالشجرةبمسارمنالجذرللورقة','Lab 7 §18',
     'نعرضالمسارالحقيقيلسجلتحققواحدفيشجرةهذهالجلسة. القيمبعدالمعالجة؛المسارهوشرححسابيمباشرلقرارالشجرة،ولاينسبسببيةللموقع.',r'''
    tree_model=models['Decision Tree'];tree_classifier=tree_model.named_steps['model']
    row=X_val.iloc[[0]];transformed=tree_model[:-1].transform(row)
    t=tree_classifier.tree_;path_rows=[]
    for node in tree_classifier.decision_path(transformed).indices:
        if t.children_left[node]==-1:
            print('Leaf:',node,'class weights:',t.value[node][0],'prediction:',tree_classifier.predict(transformed)[0])
        else:
            column=transformed.columns[t.feature[node]];value=float(transformed.iloc[0,t.feature[node]])
            path_rows.append({'node':node,'feature':column,'value':value,'test':'<=' if value<=t.threshold[node] else '>','threshold':t.threshold[node]})
    display(pd.DataFrame(path_rows))
    ''','كلصفشرطفيالطريق. الورقةتحددحصةالفئاتالتيتعلمتهاالشجرة. هذهأوضحمنقائمةأهميةعامة؛لكنهاخاصةبهذهالشجرةوالمدخل،وليسبجميعالنماذج.')

step('تجربةبياناتجديدة: عدّلسجلًاكاملًاأوارفعCSV','Lab 2 §27؛ Prediction مثل Labs 5–7',
     'نستخدمأولسجلتحققكمثاليمكنتعديلهبوضوح،أوملفCSVبجميعالخصائص111. لا نستخرجقيمًامنرابطولانخمنالخلاياالناقصة. نعرضتوقعكلنموذجبدرجةنوعه.',r'''
    # @title جرّب قيمًا جديدة أو أدخل مسار CSV رفعته إلى Files
    NEW_CSV = "" # @param {type:"string"}
    NEW_LENGTH_URL = 75.0 # @param {type:"number"}
    NEW_HYPHENS = 2.0 # @param {type:"number"}
    if NEW_CSV:
        new_data=pd.read_csv(NEW_CSV)
    else:
        new_data=X_val.iloc[[0]].copy()
        new_data['length_url']=NEW_LENGTH_URL;new_data['qty_hyphen_url']=NEW_HYPHENS
        print('بقيةالخصائصمنالمثال؛لمتُستخرجمنموقعجديد.')
    missing=[c for c in FEATURES if c not in new_data]
    if missing:raise ValueError('أعمدةناقصة: '+', '.join(missing[:10]))
    if not new_data.columns.is_unique or not 1<=len(new_data)<=5000:raise ValueError('أسماءفريدةومن1إلى5000سجل.')
    new_data=new_data[FEATURES].astype(float)
    if not np.isfinite(new_data.to_numpy()).all():raise ValueError('توجدخلايافارغةأوقيمغيرمنتهية.')
    predictions=[]
    for family,model in models.items():
        s=scores(model,new_data);threshold=session_threshold if family==selected_family else .5 if hasattr(model,'predict_proba') else 0.
        predictions.extend({'row':i,'model':family,'class':int(score>=threshold),'label':'phishing' if score>=threshold else 'legitimate',
                            'score':float(score),'threshold':threshold,'score_type':'probability' if hasattr(model,'predict_proba') else 'decision_function'} for i,score in enumerate(s))
    display(new_data[['length_url','qty_hyphen_url','domain_length']].head())
    prediction_table=pd.DataFrame(predictions);display(prediction_table)
    prediction_table.to_csv(OUTPUT/'new_predictions.csv',index=False)
    X_val.head(10).to_csv(OUTPUT/'input_template.csv',index=False)
    ''','class0سليمحسبالمودل،1تصيّدحسبالمودل. scoreلـSVMليستاحتمالًا،فالنتيجةلاتعنيضمانأمانرابط. تغييرالمدخللايعيدfit. عمودphishingالإضافيلايدخلالنموذج.')

step('حفظالنماذجوالتحققمنإعادةتحميلها','Lab 2 §27؛ joblib',
     'نحفظنماذجهذهالجلسةفيمجلدهاالمستقلونقارنالتوقعبعدإعادةالتحميل،ثمنحفظالبصماتوالإعدادات. الملفاتالرسميةلا تتغير.',r'''
    session_manifest={'dataset_url':DATASET_URL,'source_sha256':source_sha,'selected_family':selected_family,
        'selection_rule':'highest AP on training sample, 3 group-safe folds','threshold_selected_on':'validation',
        'threshold':session_threshold,'search_rows':len(A),'full_fit_rows':len(X_train),'test_reopened':False,
        'versions':{p:importlib.metadata.version(p) for p in PACKAGES},'models':{}}
    for family,model in models.items():
        filename=family.lower().replace(' ','_')+'.joblib';path=OUTPUT/filename
        joblib.dump(model,path)
        restored=joblib.load(path)
        np.testing.assert_allclose(scores(restored,new_data.head(3)),scores(model,new_data.head(3)))
        session_manifest['models'][family]={'file':filename,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'best_params':{k:str(v) for k,v in searches[family].best_params_.items()}}
    (OUTPUT/'session_manifest.json').write_text(json.dumps(session_manifest,indent=2,ensure_ascii=False),encoding='utf8')
    print('Saved and reload-checked models:',list(session_manifest['models']))
    print('Custom preprocessing classes are defined above; run their cells before loading these files in another notebook.')
    ''','تساويالتوقعاتيثبتسلامةالحفظوالتحميللهذهالأمثلة. joblibيحملPythonobjects؛أعدتحميلالملفاتالتيأنتأنشأتهافقط. الأصنافالمخصصةفيالدفترتتطلبتشغيلتعريفاتهاقبلloadبجلسةجديدة.')

markdown('# ملحق تعليمي من اللابات — خارج النماذج الثلاثة الرسمية\n\nهذه الأمثلة تستخدم بيانات اصطناعية، لذلك لا تغيّر نوع مشروع التصيّد من Classification إلى Regression.')

step('Linear وPolynomial وSVR وRegression tree','Lab 6 §§4–20؛ Lab 5 §21؛ Lab 7 §22',
     'ننشئعلاقةمستمرةاصطناعيةونقارنخطًاومنحنىوتنظيمRidge/LassoوSVRوشجرةانحدار. الهدفتمييزهدفالانحدارالمستمرعنفئةالتصيّدالثنائية.',r'''
    rng=np.random.default_rng(42);rx=np.linspace(-3,3,180).reshape(-1,1)
    ry=2+1.5*rx[:,0]+.8*rx[:,0]**2+rng.normal(0,1,len(rx))
    order=rng.permutation(len(rx));tr=order[:120];va=order[120:]
    regression_examples={
        'Linear':LinearRegression(),
        'Polynomial2':Pipeline([('poly',PolynomialFeatures(2,include_bias=False)),('model',LinearRegression())]),
        'Ridge':Pipeline([('scale',StandardScaler()),('model',Ridge(alpha=1))]),
        'Lasso':Pipeline([('scale',StandardScaler()),('model',Lasso(alpha=.1))]),
        'SVR':Pipeline([('scale',StandardScaler()),('model',SVR(C=10))]),
        'Regression tree':DecisionTreeRegressor(max_depth=3,min_samples_leaf=5,random_state=42)}
    rows=[];plt.scatter(rx,ry,s=8,alpha=.3,label='synthetic observations')
    for name,model in regression_examples.items():
        model.fit(rx[tr],ry[tr]);pv=model.predict(rx[va])
        rows.append({'example':name,'RMSE':np.sqrt(mean_squared_error(ry[va],pv)),'R2':r2_score(ry[va],pv)})
        if name in ['Linear','Polynomial2','Regression tree']:plt.plot(rx,model.predict(rx),label=name)
    plt.legend();plt.title('Synthetic regression appendix');plt.show();display(pd.DataFrame(rows).round(3))
    ''','هناOutputعددمستمربينماClassificationيعطيclass. RMSEوR2لهذاالمثالفقطولايستبدلانPrecision/Recallلمشروعنا. المنحنىوالشجرةقديلتقطاناللاخطيةلكنزيادةالتعقيدقدتؤديلـOverfitting.')

step('Multiclass وOne-vs-Rest مقابلOne-vs-One','Lab 5 §20',
     'نستخدمبياناتاصطناعيةبثلاثفئاتلإكمالفكرةmulticlassفياللاب،بينمايبقىمشروعنا0/1. كلاالاستراتيجيتينيولدانعدةحدودثنائية.',r'''
    from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
    from sklearn.model_selection import train_test_split
    mx,my=make_blobs(n_samples=240,centers=3,n_features=2,cluster_std=1.8,random_state=42)
    mtr,mva,ytr,yva=train_test_split(mx,my,stratify=my,test_size=.25,random_state=42)
    rows=[]
    for name,strategy in [('OvR',OneVsRestClassifier),('OvO',OneVsOneClassifier)]:
        estimator=Pipeline([('scale',StandardScaler()),('model',strategy(LinearSVC(random_state=42,max_iter=5000)))])
        estimator.fit(mtr,ytr);rows.append({'strategy':name,'validation_accuracy':estimator.score(mva,yva)})
    display(pd.DataFrame(rows))
    ''','تطبيقالاستراتيجيتينهنايشرحطريقةدعمالفئاتالمتعددة. لا نضيففئاتجديدةللتصيّدولانغيرتسمياتالبياناتلإجبارهاعلىهذاالمثال.')

step('حزمةمخرجاتالجلسةللتنزيل','خاتمةالتطبيقوالتسليم',
     'نجمعفقطملفاتنتائجالجلسةوموديلاتهافيZIP،دونالبياناتالخامأورموزحسابأوبيئةPython. يمكنتنزيلهمنFilesفيColab.',r'''
    archive_path=OUTPUT.parent/'phishing_lab_session_outputs.zip'
    with zipfile.ZipFile(archive_path,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUTPUT.iterdir()):
            if path.is_file():archive.write(path,arcname=path.name)
    print('ZIP:',archive_path.resolve(),'| MB:',round(archive_path.stat().st_size/1e6,2))
    print('Files:',[p.name for p in OUTPUT.iterdir() if p.is_file()])
    # Colab: افتح Files، ابحث عن ZIP، ثم اختر Download.
    # أو أزل التعليق التالي عند الحاجة:
    # if IN_COLAB:
    #     from google.colab import files
    #     files.download(str(archive_path))
    ''','الـZIPيجمعالجداولوالتوقعاتونماذجهذهالجلسةوmanifest. رفعهإلىGitHubاختياري؛هذهالخلايا لاتنشربياتكأوتكتبرموزدخول. نموذجبحثالدكتورمازالينتظرالمتطلبات.')

markdown('''
# أسئلة المناقشة مثل نهاية اللابات

1. لماذا لا تعني missing=0 أن القياسات كلها متوفرة؟ أعط مثالًا من -1.
2. لماذا أبقينا السجلات ذات الخصائص المتطابقة في split واحد؟ وما الذي لا تضمنه هذه الطريقة بخصوص النطاقات الحية؟
3. قارن أثر Scaling على اللوجستي وSVM والشجرة من جداولك، لا من الافتراض فقط.
4. هل حسّن اختيار الخصائص النماذج كلها؟ وما الفرق بين PCA وSelectKBest؟
5. لماذا لا تُقدّم أفضل CV score بعد البحث كاختبار نهائي؟
6. فسّر C وgamma وmin_samples_leaf، وحدد القيم التي اختارتها جلستك.
7. اشرح FP وFN، وماذا حدث عند تغيير العتبة؟
8. لماذا decision_function ليست نسبة ثقة؟ ولماذا لا نجمع فروق حساسية الخصائص إلى النتيجة؟
9. ما اختلاف Grid هذا الدفتر المحدود عن البحث الرسمي السابق؟ لماذا لا نحدّث الفائز الرسمي من هذه الجلسة؟
10. ما بيانات التحقق الخارجية اللازمة قبل الادعاء أن النظام يفحص مواقع حية بأمان؟

## ملخص ما أنجزته عند Run All
تنزيل dataset_small.csv → التحقق من النسخة → فحص الجودة والتوازن → نفس تقسيم المشروع → تجارب التحضير والاختيار على التدريب → شرح النماذج → بحث على عينة معلنة → تدريب النماذج الثلاثة على كامل التدريب → نتائج التحقق ورسوماتها → عتبة وتفسير وتجربة سجل جديد → حفظ مستقل.

**لا تُكتب نتيجة بحثية قبل تشغيل الدفتر وقراءة نواتج جلستك.** وقت التنفيذ يختلف حسب الجهاز وحدود Colab. غيّر خلية واحدة ثم أعد تشغيل ما يعتمد عليها؛ Run All من جلسة جديدة هو التحقق من قابلية الإعادة.
''')

notebook=nb.v4.new_notebook(cells=cells,metadata={
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python'},'colab':{'name':'Phishing_Colab_Lab.ipynb','provenance':[], 'toc_visible':True},
    'project':{'standalone':True,'no_private_repo_dependency':True,'test_reopened':False,'steps':len(coverage)}})
for cell in notebook.cells:
    if cell.cell_type=='code':
        ast.parse(cell.source)
        assert 'from src.' not in cell.source
nb.validate(notebook)
destination=ROOT/'notebooks/Phishing_Colab_Lab.ipynb'
nb.write(notebook,destination)
sources=[]
for path in sorted(Path('C:/Users/tqt11/Downloads').glob('Lab Practice*.ipynb')):
    raw=path.read_bytes();original=json.loads(raw)
    sources.append({'file':path.name,'sha256':hashlib.sha256(raw).hexdigest(),'cells':len(original['cells']),
                    'headings':[line for cell in original['cells'] if cell['cell_type']=='markdown' for line in ''.join(cell['source']).splitlines() if line.startswith('#')]})
(ROOT/'docs/colab_lab_coverage.json').write_text(json.dumps({'reference_labs':sources,'steps':coverage,'notes':['Original lab instructions treated as teaching reference','Classification task retained','Regression and multiclass explicitly synthetic','Bounded search on training, final fit full training, original test locked']},indent=2,ensure_ascii=False),encoding='utf8')
print('Built',destination.name,':',len(cells),'cells;',len(coverage),'explained runnable steps')
