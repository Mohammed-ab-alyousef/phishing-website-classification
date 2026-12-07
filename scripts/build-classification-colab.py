"""Build an editable standalone Colab lab covering all supplied classifier families."""
from pathlib import Path
import ast,hashlib,json,textwrap
import nbformat as nb
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from src.classification_expansion import SPECS,BOUNDED_SPECS

EXPLANATIONS={
 'Baseline':'يتوقع الفئة الأكثر شيوعًا فقط. نستخدمه خط أساس لنكتشف إن كان النموذج يتعلم فعلًا؛ لا نعدّه فائزًا بين النماذج.',
 'Logistic Regression':'يتعلم علاقة خطية بين الخصائص ولوغاريتم الأرجحية، ثم يحولها إلى تقدير احتمال. التنظيم L2 يقلل المعاملات الكبيرة؛ نقيّس الخصائص لتتوازن مساهمتها.',
 'Decision Tree':'يتعلم أسئلة متتابعة على الخصائص حتى يصل إلى ورقة. حد 20 سجلًا لكل ورقة يقلل الحفظ، ولا يحتاج StandardScaler.',
 'SVM':'يفصل الفئتين بهامش. LinearSVC يتعلم حدًا خطيًا؛ تقريب Nyström يحوّل الخصائص إلى 300 مكوّن لتقريب RBF بكلفة أقل. الـSVC الدقيق يستخدم kernel مباشرة. درجة القرار ليست احتمالًا.',
 'KNN':'يصنّف السجل اعتمادًا على أقرب 15 جارًا، ويعطي الجار الأقرب وزنًا أعلى. القياس مهم لأن المسافات تتأثر بوحدات الخصائص. التنبؤ قد يكون أبطأ لأنه يقارن بسجلات التدريب.',
 'Naive Bayes':'يقدر توزيع كل خاصية داخل الفئتين بافتراض Gaussian واستقلال الخصائص الشرطي. سريع، لكن الخصائص المترابطة قد تضعف افتراض الاستقلال؛ نقيس أداءه بدل افتراض تفوقه.',
 'Perceptron':'مصنف خطي يعدّل الأوزان عند أخطاء التصنيف. يوضح أصل التعلم الخطي في Lab 5، ولا ينتج احتمالًا معايرًا.',
 'SGDClassifier':'يتعلم حدًا خطيًا بتحديثات عشوائية متدرجة. hinge يقارب هدف SVM الخطي، وlog_loss يتعلم انحدارًا لوجستيًا. نطبّق StandardScaler ونثبت البذرة.',
 'MLP':'شبكة عصبية بطبقة خفية من 32 وحدة تتعلم علاقات غير خطية. نقيّس الخصائص ونستخدم تنظيمًا. أوقفنا early_stopping الداخلي حتى لا ينشئ تقسيمًا عشوائيًا يتجاهل مجموعات النسخ المتطابقة.',
 'Random Forest':'يجمع 100 شجرة، مع عينات bootstrap واختيار خصائص عشوائي في الانقسامات. المتوسط يقلل تذبذب الشجرة المنفردة. لا يحتاج قياس الخصائص.',
 'Bagging':'يدرّب 50 شجرة على عينات bootstrap ويجمع توقعاتها. يختلف عن Random Forest لأن قاعدة اختيار مجموعة خصائص عشوائية عند كل انقسام ليست نفسها.',
 'Gradient Boosting':'يبني 100 شجرة صغيرة بالتتابع، بحيث تحسن كل مرحلة أخطاء المراحل السابقة. يختلف عن Bagging الذي يدرب الأشجار بصورة مستقلة.',
 'SVM wrapper':'One-vs-Rest وOne-vs-One طريقتان لتغليف المصنف للتصنيف متعدد الفئات. ننفذهما هنا للتغطية التعليمية، لكن هدفنا ثنائي ولذلك لا نمثل هذا كمسألة متعددة الفئات جديدة.',
 'Calibration':'يحوّل درجة المصنف إلى تقدير احتمال باستخدام sigmoid أو isotonic. نعيد تعلم المعالجة داخل طيات المعايرة المجمّعة؛ لا نعاير باستخدام بيانات التحقق أو الاختبار.'
}
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(textwrap.dedent(s).strip()))
def step(title,why,code,output):
 md('## '+title+'\n\n**وش يسوي الكود؟ وليش نستخدمه؟**\n\n'+why+'\n\nشغّل الخلية التالية بـ ▶ أو Shift+Enter وانتظر اكتمالها.')
 cells.append(nb.v4.new_code_cell(textwrap.dedent(code).strip()))
 md('### كيف نقرأ الـOutput؟\n\n'+output)

md('''# مشروع التصنيف الكامل من اللابات

**Mohammed Alyousef / Faris Alzhrani — CSC3303**

هذه نسخة موسعة من مشروع الماشين ليرنينج تشمل جميع عائلات المصنفات المنفذة في اللابات الخمسة، وليست كل خوارزميات التصنيف الممكنة في العالم. أضفنا KNN وGaussian Naive Bayes وRandom Forest وBagging وGradient Boosting وMLP وPerceptron وSGD إلى LR وSVM وDecision Tree. يوجد كذلك Dummy baseline وأنواع kernels وتغليف OvR/OvO والمعايرة.

**الترتيب:** شرح → كود قابل للتعديل → ناتج التنفيذ → تفسير. افتح الدفتر في Colab وشغّل من الأعلى للأسفل. لا تحتاج حساب GitHub لقراءة البيانات عند تنزيل Kaggle. النتائج الجديدة تنتمي إلى مقارنة تطوير موسعة، وليست إعادة تسمية لنتائج التقرير القديم.

**المقارنة الأساسية:** 14 إعدادًا، تشمل baseline و13 إعداد تصنيف من 11 عائلة، تتدرب على كامل 35,187 سجل تدريب، مع 3 طيات مجمعة ثابتة. **الملحق الثقيل:** 12 إعدادًا على عينة تدريب واحدة من قرابة 6,000 سجل، مع مرجعين مدربين على نفس العينة. لا نخلط ترتيب الجدولين لأن حجم التدريب مختلف.

تعرض جميع النماذج نتائج التحقق على 11,730 سجلًا. الاختبار التاريخي 11,728 سبق استخدامه للنماذج الثلاثة؛ لا نعيد استخدامه لاختيار فائز جديد. النتائج هنا تشخيص تطوير، ويلزم اختبار مستقل جديد لادعاء نهائي لاحقًا. مرفق منفصل عن موقع فاحص الروابط؛ لا نعدّل الموقع أو Gmail في هذه المهمة.
''')
old=nb.read(ROOT/'notebooks/Phishing_Colab_Lab.ipynb',4)
codes={c.metadata.get('lab_step'):c.source for c in old.cells if c.cell_type=='code'}
labels=[('تجهيز البيئة','نعرض إصدارات المكتبات الموجودة. على Colab تطبق خلية التجهيز إصدارات المشروع؛ محليًا لا تثبت حزمًا جديدة.','الإصدارات ونسخة Python. إذا طلبت الخلية إعادة تشغيل الجلسة، أعد تشغيلها ثم تابع من البداية.'),
 ('استيراد الأدوات','نستورد أدوات التحضير والتقييم والرسم.','عدم وجود خطأ يعني أن الاستيراد نجح.'),
 ('تحميل Dataset','ضع رابط Kaggle أو مسار dataset_small.csv. نتحقق من بصمة الملف الأصلي.','شكل البيانات 58,645 × 112، متضمنًا الهدف. لا تضع رموز حسابك في الخلية.'),
 ('الهدف والخصائص','نتأكد من مخطط البيانات والترميز ونفصل الهدف عن 111 خاصية.','كل predictor رقمي، والهدف 0 أو 1.'),
 ('توازن الفئات','نعرض الأعداد الحقيقية دون صنع توازن اصطناعي.','27,998 سليمة و30,647 تصيّد؛ تقارب الفئات لا يضمن انعدام الأخطاء.'),
 ('تقسيم البيانات ومنع التسرب','نكرر عضوية التقسيم الأصلي بدقة، ونبقي الخصائص المتطابقة داخل مجموعة واحدة.','35,187 تدريب، 11,730 تحقق، 11,728 اختبار محفوظ. لا ننشئ X_test أو نستنتج عليه في هذا الدفتر.')]
for i,(title,why,read) in enumerate(labels,1):
 code=codes[i]
 if i==3:code=code.replace('LOCAL_CSV = ""',"LOCAL_CSV = str(Path('data/raw/dataset_small.csv').resolve()) if Path('data/raw/dataset_small.csv').exists() else ''")
 step(title,why,code,read)

project=ast.parse((ROOT/'src/project.py').read_text(encoding='utf-8'))
classes='\n\n'.join(ast.get_source_segment((ROOT/'src/project.py').read_text(encoding='utf-8'),n) for n in project.body if isinstance(n,ast.ClassDef) and n.name in ['SentinelFeatures','FrameImputer'])
module=(ROOT/'src/classification_expansion.py').read_text(encoding='utf-8').replace('from src.project import SentinelFeatures, FrameImputer',classes)
step('المعالجة المشتركة وسجل النماذج',
 'هذه الدوال ظاهرة لتراجعها: معالجة -1 ثم median imputation ومؤشرات الفقد؛ القياس بحسب النموذج. كل fit داخل طية التدريب. دالة التقييم تجمع AP وROC AUC وF1 ومصفوفة الالتباس وتحذيرات التقارب. تعريفات جميع المصنفات موجودة في SPECS وBOUNDED_SPECS.',
 module,'تُعرّف الدوال فقط؛ لا تُدرب نموذجًا حتى خلاياه التالية. constructor يوضح الإعداد الفعلي لكل نموذج.')
step('إعداد نواتج الجلسة',
 'كل المقارنات تستخدم نفس الطيات والبذرة. نحتفظ بالنواتج داخل مجلد هذه الجلسة. تستطيع إعادة تدريب النماذج بتغيير REUSE_RESULTS إلى False. لا تُستخدم النواتج المحفوظة إلا مع البيانات الأصلية التي تحققنا من بصمتها.',
 """OUTPUT=Path('/content/classification_expansion_outputs') if IN_COLAB else Path('work/classification_colab_outputs')
OUTPUT.mkdir(parents=True,exist_ok=True)
REUSE_RESULTS=True
full_results=[]; bounded_results=[]
X,y,g=X_train,y_train,g_train
V,vy=X_val,y_val
print('Training:',len(X),'Validation:',len(V),'Folds:',3)
display(pd.DataFrame(SPECS,columns=['key','name','family','lab_cells','scaled','constructor'])[['name','family','lab_cells','scaled']])""",
 'تظهر خطة 14 إعدادًا، وليس 14 عائلة مختلفة. baseline لا يدخل اختيار الفائز. إذا عدّلت constructor بعد تشغيل سابق، غيّر REUSE_RESULTS إلى False لإعادة التدريب.')
for spec in SPECS:
 key,name,family,lab,scaled,constructor=spec
 step(name+' — التدريب الكامل',EXPLANATIONS[family]+'\n\n**المرجع: Lab:cell = '+lab+'**',
 f"""# Edit this constructor to change the estimator actually trained below.
constructor = {constructor!r}
spec=(*next(s for s in SPECS if s[0]=={key!r})[:-1], constructor)
print('Using matching saved execution' if REUSE_RESULTS and (OUTPUT/'full_training'/({key!r}+'.json')).exists() else 'Training and grouped CV now')
result=evaluate_spec(spec,X,y,g,V,vy,output=OUTPUT/'full_training',scope='full_training',resume=REUSE_RESULTS)
full_results.append(result)
display(comparison_frame([result]).round(4))
display(pd.DataFrame(result['cv']).round(4))
print('Warnings:',result['warning_examples'])
cm=np.array([[result['validation']['tn'],result['validation']['fp']],[result['validation']['fn'],result['validation']['tp']]])
ConfusionMatrixDisplay(cm,display_labels=['Legitimate','Phishing']).plot(cmap='Blues')
plt.title({name!r}+' — validation');plt.show()""",
 'cv_AP متوسط Average Precision داخل التدريب؛ validation_* قياسات تحقق مستقلة عن تعلم الأوزان. مصفوفة الالتباس تعرض الأخطاء في الفئتين. إذا convergence_ok=False لا نعتمد هذا الإعداد فائزًا دون معالجة التحذير. كل النواتج تتحسب عند التشغيل أو تُستعاد من تشغيل مطابق في هذه الجلسة.')
step('مقارنة جميع العائلات',
 'نرتب حسب AP من التدريب المجمّع؛ لا نختار بناء على Accuracy التحقق بعد رؤيتها. نستبعد Dummy وتحذيرات عدم التقارب من اختيار نموذج التطوير.',
 """full_table=comparison_frame(full_results).sort_values('cv_AP',ascending=False)
display(full_table.round(4))
full_table.to_csv(OUTPUT/'full_training_comparison.csv',index=False)
eligible=[r for r in full_results if r['family']!='Baseline' and r['convergence_ok']]
selected=max(eligible,key=lambda r:r['cv_average_precision'])
print('Development selection by training CV AP:',selected['model'])
print('Historical three-model test winner remains a separate frozen experiment.')
full_table.set_index('model')[['cv_AP','validation_average_precision']].plot.barh(figsize=(10,7))
plt.xlabel('Average precision');plt.tight_layout();plt.show()""",
 'قد يختلف ترتيب AP عن Accuracy أو F1. جدول التطوير الجديد لا يبدل أرقام الاختبار القديمة في التقرير. أفضل نتيجة CV بعد مقارنة نماذج كثيرة تظل متفائلة نسبيًا.')
step('عينة مشتركة لتجارب SVC الدقيقة والتغليف',
 'نحافظ على مجموعات النسخ المتطابقة ونأخذ نحو 6,000 سجل من التدريب فقط. تدريب kernel خطي دقيق على كامل البيانات قد يكون بطيئًا جدًا. المرجعان في هذه المرحلة يُدربان على نفس العينة كي لا نقارن أحجام تدريب مختلفة.',
 """def training_group_sample(X,y,g,limit=6000):
    keys=np.unique(g).copy();np.random.default_rng(42).shuffle(keys)
    sizes=pd.Series(g).value_counts();take=[];count=0
    for key in keys:
        take.append(key);count+=int(sizes[key])
        if count>=limit:break
    mask=np.isin(g,take)
    return X.loc[mask].reset_index(drop=True),y.loc[mask].reset_index(drop=True),g[mask]
B,by,bg=training_group_sample(X,y,g)
print('Shared bounded training rows:',len(B))
display(pd.Series(by).value_counts())""",
 'هذا جدول تجارب منفصل، وليس تقليلًا لحجم تدريب العائلات الأساسية؛ الأساسية تدربت على كل 35,187 سجلًا.')
for spec in BOUNDED_SPECS:
 key,name,family,lab,scaled,constructor=spec
 why=EXPLANATIONS[family]+'\n\n**المرجع Lab:cell = '+lab+'**'
 if key=='svc_probability':why+='\n\nمعايرة probability=True الداخلية لا توفر تقسيمًا مجمّعًا؛ هذا مثال تعليمي محدود، ونستخدم CalibratedClassifierCV مع طيات صريحة عندما نحتاج معايرة تراعي المجموعات.'
 step(name+' — العينة المشتركة',why,
 f"""constructor = {constructor!r}
spec=(*next(s for s in BOUNDED_SPECS if s[0]=={key!r})[:-1], constructor)
print('Using matching saved execution' if REUSE_RESULTS and (OUTPUT/'bounded_kernels'/({key!r}+'.json')).exists() else 'Training and grouped CV now')
result=evaluate_spec(spec,B,by,bg,V,vy,output=OUTPUT/'bounded_kernels',scope='bounded_6000_training',resume=REUSE_RESULTS)
bounded_results.append(result)
display(comparison_frame([result]).round(4))
print('Warnings:',result['warning_examples'])
print('Limitations:',result['limitations'])""",
 'اقرأ AP والتحذيرات ضمن هذا الجدول فقط. OvR/OvO تغليف وليسا عائلتين مستقلتين، والهدف هنا يظل ثنائيًا. كل معالجة معايرة صريحة تُعاد داخل الطية الداخلية.')
step('حفظ المقارنة الموسعة',
 'نحفظ جدولين منفصلين مع النواتج التفصيلية ونجهز ZIP للتنزيل. لا نحفظ محتوى Gmail ولا نغير الموقع.',
 """bounded_table=comparison_frame(bounded_results).sort_values('cv_AP',ascending=False)
display(bounded_table.round(4))
bounded_table.to_csv(OUTPUT/'bounded_kernels_comparison.csv',index=False)
session={'source_sha256':source_sha,'core_settings':len(full_results),'bounded_settings':len(bounded_results),'development_selection':selected['model'],'test_evaluated':False,'validation_is_development':True}
(OUTPUT/'session.json').write_text(json.dumps(session,indent=2))
archive=Path('classification_expansion_outputs.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in OUTPUT.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(OUTPUT))
print('Saved:',archive.resolve())""",
 'الملف يحتوي نتائج تشغيلك. في Colab حمّله من Files. لا تكتب أن هذه نتائج اختبار نهائي جديد؛ يلزم تقييم مستقل جديد بعد تثبيت خيارات التطوير.')
md('''## أسئلة مثل اللابات

1. لماذا احتاج KNN وMLP إلى القياس بينما لم تحتج الشجرة والغابة؟
2. هل صاحب أعلى AP هو نفسه صاحب أعلى F1؟ وماذا تعني FP وFN عمليًا؟
3. ما الفرق بين Bagging وRandom Forest وGradient Boosting؟
4. لماذا لا نقارن نتائج SVC على 6,000 سجل بنتائج نموذج تدرب على 35,187 دون توضيح؟
5. هل OvR/OvO مفيدتان كمسألة متعددة الفئات في هدف ثنائي؟
6. لماذا لا تعني predict_proba أن النتيجة احتمال موثوق على الإنترنت الحالي؟
7. لماذا تركنا مجموعة الاختبار التاريخية خارج اختيار النماذج الجديدة؟

**ملاحظات تغطية:** ID3 وC4.5 وCHAID وردت كمفاهيم في جدول Lab 7؛ لم توفر اللابات تطبيقًا لها. شجرة entropy في sklearn ليست تطبيق C4.5 أو CHAID. SVR وLinearSVR وLinearRegression وKMeans وDBSCAN وPCA ليست مصنفات إضافية لهذه المقارنة. L1/ElasticNet وتقليم الشجرة واختيار الخصائص مغطاة بتجاربها في الدفتر الأصلي؛ تغيير معامل ليس عائلة جديدة. statsmodels.Logit تفسير إحصائي لنفس عائلة Logistic Regression.
''')
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'All_Classification_Colab.ipynb'},'classification_expansion':{'full_training_settings':len(SPECS),'bounded_settings':len(BOUNDED_SPECS),'test_evaluated':False}})
for c in book.cells:
 if c.cell_type=='code':ast.parse(c.source)
nb.validate(book)
nb.write(book,ROOT/'notebooks/All_Classification_Colab.ipynb')
print('Built',len(book.cells),'cells')
