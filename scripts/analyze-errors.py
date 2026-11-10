"""Describe frozen held-out predictions; never read test features or fit a model."""
import json
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
summaries=[];examples=[]
names={'logistic_regression':'Logistic Regression','svm':'SVM','decision_tree':'Decision Tree'}
for stem,family in names.items():
    frame=pd.read_csv(root/f'reports/tables/{stem}_test_predictions.csv')
    frame['saved_row']=frame.index+1
    for label,actual,predicted in [('True negative',0,0),('False positive',0,1),('False negative',1,0),('True positive',1,1)]:
        subset=frame[(frame.actual==actual)&(frame.predicted==predicted)]
        denominator=int(frame.actual.eq(actual).sum())
        summaries.append(dict(family=family,outcome=label,count=len(subset),actual_class=actual,class_total=denominator,share_of_actual_class=len(subset)/denominator))
        if actual!=predicted:
            # Deterministic first examples, not cherry-picked confidence extremes.
            examples.extend(dict(family=family,outcome=label,**r) for r in subset.head(5).to_dict(orient='records'))
summary=pd.DataFrame(summaries);example=pd.DataFrame(examples)
summary.to_csv(root/'reports/tables/error_summary.csv',index=False)
example.to_csv(root/'reports/tables/error_examples.csv',index=False)
(root/'web/errors.json').write_text(json.dumps({'summary':summary.to_dict(orient='records'),'examples':example.to_dict(orient='records')},ensure_ascii=False),encoding='utf8')
lines=['# تحليل أخطاء النماذج','', 'تحليل وصفي للتوقعات النهائية المحفوظة فقط. لا تدريب أو تنبؤ جديد على الاختبار، ولا تغيير لاختيار SVM المثبت حسب AP.','', '| النموذج | سليم صُنّف تصيّد (FP) | تصيّد صُنّف سليم (FN) |','|---|---:|---:|']
for family in names.values():
    rows=summary[summary.family==family].set_index('outcome')
    lines.append(f"| {family} | {rows.loc['False positive','count']} | {rows.loc['False negative','count']} |")
lines+=['','FP إنذار خاطئ لموقع سليم؛ FN تفويت موقع تصيّد. تقييم الاثنين أهم من الاعتماد على Accuracy وحدها. ملفات error_examples.csv تعرض أول خمسة أخطاء من كل نوع لكل نموذج، مع رقم الصف داخل ملف التوقعات الأصلي؛ ليست أرقام الصفوف في المصدر الخام. درجة SVM ليست احتمالًا، ولا تقارن درجات النماذج المختلفة مباشرة.','', 'لا تتوفر روابط المواقع في ملفات التوقعات؛ لذلك لا ننسب الأخطاء إلى أسباب أو نطاقات بعينها. إثبات أسباب الأخطاء أو التعميم يحتاج بيانات مستقلة.']
(root/'reports/ERROR_ANALYSIS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(summary.to_string(index=False))
