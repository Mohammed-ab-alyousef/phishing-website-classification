"""Private-ready Streamlit lab dashboard. Uploads stay in session memory."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import pandas as pd
import streamlit as st
from src.inference import (metadata,input_columns,sample_data,validate_frame,predict_frame,
                           compare_models,distribution_notices)
from src.explanations import explain_record

st.set_page_config(page_title='مختبر التصيّد | تجربة النماذج',page_icon='🛡️',layout='wide')
st.markdown('''<style>
.block-container {max-width:1200px;padding-top:2rem;}
h1,h2,h3,[data-testid="stMarkdownContainer"] p {direction:rtl;text-align:right;}
[data-testid="stMetric"] {border:1px solid #d9e5e8;border-radius:12px;padding:16px;}
[data-testid="stMetricLabel"] {direction:rtl;}
div.stButton > button[kind="primary"] {border-radius:9px;font-weight:700;}
</style>''',unsafe_allow_html=True)

st.caption('ML LAB / PRIVATE PROJECT · 3 MODELS · 111 INPUT FEATURES')
st.title('مختبر اكتشاف التصيّد')
st.write('أضف بياناتك، اختر النموذج، وشاهد التصنيف. النماذج مدرّبة مسبقًا؛ التجربة هنا لا تعيد التدريب.')
page=st.segmented_control('الصفحة',['جرّب البيانات','مقارنة النماذج','دليل الاستخدام'],default='جرّب البيانات',key='page')


def show_predictions(frame,family,all_models):
    try:
        X=validate_frame(frame)
        notices=distribution_notices(X)
        if notices:st.warning('قيم خارج نطاق التدريب في: '+', '.join(notices[:8])+'. سيصدر التوقع كما هي؛ قد تكون موثوقيته أقل.')
        result=predict_frame(X,family)
        if len(result)==1:
            row=result.iloc[0]
            if row.predicted_phishing==1:st.error('التصنيف: تصيّد — Phishing')
            else:st.success('التصنيف: سليم — Legitimate')
            cols=st.columns(3)
            cols[0].metric('النموذج',family)
            cols[1].metric('درجة القرار' if row.score_type=='decision_function' else 'احتمال التصيّد',f'{row.score:.4f}' if row.score_type=='decision_function' else f'{row.score*100:.2f}%')
            cols[2].metric('عتبة التصنيف',f'{row.threshold:.4f}')
        else:
            cols=st.columns(3)
            cols[0].metric('السجلات',len(result));cols[1].metric('تصيّد',int(result.predicted_phishing.sum()));cols[2].metric('سليم',int(result.predicted_phishing.eq(0).sum()))
        display=result.rename(columns={'predicted_phishing':'class_0_or_1','label':'classification'})
        st.dataframe(display,width='stretch',hide_index=False)
        st.caption('في SVM، score درجة قرار وليست احتمالًا أو نسبة ثقة. الاحتمالات المعروضة للنموذجين الآخرين تقديرات النموذج وليست ضمانًا.')
        if all_models:
            st.subheader('مقارنة التوقع نفسه بين النماذج')
            st.dataframe(compare_models(X),width='stretch',hide_index=True)
        st.download_button('تنزيل النتائج CSV',result.to_csv(index=True).encode('utf-8-sig'),'predictions.csv','text/csv',key='download_results')
        st.subheader('ما الخصائص المؤثرة مقارنة بالمثال المرجعي؟')
        st.caption('لأول سجل في الدفعة، نستبدل كل خاصية وحدها بقيمتها في المثال 1، ثم نحسب فرق الدرجة. الموجب يرفع درجة التصيّد مقارنة بالاستبدال؛ السالب يخفضها. هذه حساسية محلية، ليست أسبابًا مؤكدة أو مساهمات تجمع إلى النتيجة. قد ينتج عن الاستبدال سجل غير واقعي؛ ولا نقارن حجم الأثر بين النماذج.')
        explanation=explain_record(X.iloc[:1],family)
        st.dataframe(explanation.head(10),width='stretch',hide_index=True)
        st.download_button('تنزيل تفسير الخصائص',explanation.to_csv(index=False).encode('utf-8-sig'),'explanation.csv','text/csv',key='download_explanation')
    except (ValueError,KeyError,TypeError) as exc:st.error(str(exc))


if page=='جرّب البيانات':
    left,right=st.columns([2,1])
    with left:
        source=st.radio('كيف تريد إدخال البيانات؟',['عينة جاهزة','تعديل سجل','رفع CSV','لصق JSON'],horizontal=True,key='source')
    with right:
        families=[m['summary']['family'] for m in metadata()['models']]
        family=st.selectbox('اختر النموذج',families,index=families.index(metadata()['winner']),key='family')
        all_models=st.checkbox('قارن بالنماذج الثلاثة',value=True,key='all_models')
    samples=sample_data();expected=input_columns();frame=None
    if source=='عينة جاهزة':
        mode=st.radio('حجم التجربة',['سجل واحد','العينات العشر'],horizontal=True,key='sample_size')
        index=st.selectbox('اختر المثال',list(range(10)),format_func=lambda i:f'مثال {i+1}',key='sample_index')
        frame=samples[expected].iloc[[index]].copy() if mode=='سجل واحد' else samples[expected].copy()
        st.caption('هذه أمثلة من مجموعة البيانات المنشورة، وليست مواقع جديدة جُمعت الآن.')
        with st.expander('مشاهدة المدخلات'):st.dataframe(frame,width='stretch')
    elif source=='تعديل سجل':
        index=st.selectbox('ابدأ من مثال مكتمل',list(range(10)),format_func=lambda i:f'مثال {i+1}',key='manual_index')
        st.info('عدّل القيم في الجدول. بقية الخصائص تأتي من المثال المحدد؛ ليست قيمًا مستخرجة من رابط أدخلته.')
        initial=pd.DataFrame({'feature':expected,'value':samples.loc[index,expected].to_numpy(dtype=float)})
        edited=st.data_editor(initial,disabled=['feature'],hide_index=True,height=460,width='stretch',key=f'manual_editor_{index}',column_config={'feature':st.column_config.TextColumn('اسم الخاصية'),'value':st.column_config.NumberColumn('القيمة',format='%.6f',required=True)})
        frame=pd.DataFrame([edited.set_index('feature')['value'].to_dict()])
    elif source=='رفع CSV':
        st.write('ارفع ملفًا يحتوي الخصائص الـ111 بأسمائها الأصلية. ترتيب الأعمدة لا يهم؛ الأعمدة الإضافية مثل الإجابة الحقيقية لا تدخل النموذج.')
        st.download_button('تنزيل قالب مع أمثلة',samples[expected].to_csv(index=False).encode('utf-8-sig'),'feature_examples.csv','text/csv',key='template')
        upload=st.file_uploader('ملف الخصائص',type=['csv'],key='csv_file')
        if upload is not None:
            try:
                if upload.size>10*1024*1024:raise ValueError('حجم الملف أكبر من 10 MB.')
                frame=pd.read_csv(upload)
                st.dataframe(frame.head(8),width='stretch')
                st.caption(f'{len(frame):,} سجلًا · الحد الأقصى للتجربة 5,000 سجل')
            except Exception as exc:st.error('تعذر قراءة CSV: '+str(exc))
    else:
        initial=json.dumps(samples[expected].iloc[0].to_dict(),indent=2)
        text=st.text_area('سجل JSON أو قائمة سجلات',value=initial,height=300,key='json_data')
        try:
            obj=json.loads(text)
            if not isinstance(obj,(dict,list)):raise ValueError('استخدم كائن JSON أو قائمة كائنات.')
            frame=pd.DataFrame([obj] if isinstance(obj,dict) else obj)
        except Exception as exc:st.error('JSON غير صالح: '+str(exc))
    if st.button('اعرض التوقع',type='primary',disabled=frame is None,key='predict'):
        show_predictions(frame,family,all_models)
    st.caption('تُعالج الملفات داخل جلسة التشغيل؛ لا نحفظ بيانات الرفع في المستودع أو نستخدمها لتدريب النماذج.')
elif page=='مقارنة النماذج':
    st.subheader('نتائج الاختبار المثبّتة')
    result=pd.read_csv(ROOT/'reports/tables/final_test_comparison.csv')
    st.dataframe(result[['family','accuracy','precision','recall','f1','average_precision']].set_index('family').style.format('{:.2%}'),width='stretch')
    st.info('SVM اختير مسبقًا حسب Average Precision. الشجرة أعلى في Accuracy وF1. هذه نتائج اختبار ثابتة وليست قياسًا جديدًا لبيانات ترفعها.')
    st.image(str(ROOT/'reports/figures/confusion_matrices.png'),caption='الأخطاء الصحيحة والخاطئة لكل نموذج')
    st.subheader('قراءة الأخطاء')
    st.write('False positive: موقع سليم صُنّف تصيّد. False negative: موقع تصيّد صُنّف سليم. الأمثلة أدناه من التوقعات النهائية المحفوظة، وليست تجارب جديدة.')
    st.dataframe(pd.read_csv(ROOT/'reports/tables/error_summary.csv'),width='stretch',hide_index=True)
    st.dataframe(pd.read_csv(ROOT/'reports/tables/error_examples.csv'),width='stretch',hide_index=True)
    ci=ROOT/'reports/tables/confidence_intervals.csv'
    if ci.exists():
        st.subheader('فواصل الثقة 95%')
        st.dataframe(pd.read_csv(ci),width='stretch',hide_index=True)
else:
    st.subheader('ما البيانات المطلوبة؟')
    st.write('النظام يستقبل خصائص مستخرجة مسبقًا من الرابط والنطاق وقياسات خارجية. إدخال رابط وحده لا يكفي؛ جامع خصائص الروابط الحية ليس ضمن هذه النسخة.')
    st.write('0 = سليم، 1 = تصيّد. لا تُدخل عمود الإجابة ضمن الخصائص. يمكن رفع CSV أو لصق JSON أو تعديل مثال مكتمل.')
    st.write('قيمة -1 لها معنى يعتمد على العمود. استخدم أمثلة القالب ووصف المصدر؛ لا تستبدل جميع الخلايا المجهولة عشوائيًا.')
    st.write('تقارب الفئات لا يضمن غياب الانحياز. النتائج تخص مجموعة تاريخية؛ التوقع ليس ضمانًا لأمان موقع حقيقي.')
    schema=json.loads((ROOT/'config/features.json').read_text())
    st.dataframe(pd.DataFrame([{'group':k,'features':len(v),'examples':', '.join(v[:4])} for k,v in schema['groups'].items()]),hide_index=True,width='stretch')
    st.link_button('فتح المشروع الخاص على GitHub','https://github.com/Mohammed-ab-alyousef/phishing-website-classification')
