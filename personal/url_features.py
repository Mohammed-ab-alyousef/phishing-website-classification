"""Text-only URL handling. Never resolves, opens, or sends the supplied URL."""
import ipaddress
import re
from urllib.parse import urlsplit, quote, parse_qsl


def analyze_url(value):
    if not isinstance(value,str):raise ValueError('أدخل الرابط كنص.')
    text=value.strip()
    if not text or len(text)>4096:raise ValueError('أدخل رابطًا بطول لا يتجاوز 4096 حرفًا.')
    text=re.sub(r'^hxxps:', 'https:',text,flags=re.I)
    text=re.sub(r'^hxxp:', 'http:',text,flags=re.I).replace('[.]','.')
    if re.search(r'\s|[\x00-\x1f\x7f\\]',text):raise ValueError('الرابط يحتوي مسافات أو محارف غير صالحة. استخدم الرابط الأصلي المشفّر.')
    assumed=not bool(re.match(r'^[a-z][a-z0-9+.-]*:',text,re.I))
    if assumed:text='https://'+text
    try:
        parts=urlsplit(text)
        if parts.scheme.lower() not in ['http','https']:raise ValueError('ندعم روابط http وhttps فقط.')
        host=parts.hostname
        if not host or host.endswith('.'):raise ValueError('استخدم اسم نطاق كاملًا دون نقطة أخيرة.')
        host=host.lower()
        # Source URLs are ASCII/IDNA. Browser handles UTS46; training refuses non-ASCII hosts.
        if not host.isascii():host=host.encode('idna').decode('ascii')
        port=parts.port
        try:address=ipaddress.ip_address(host)
        except ValueError:address=None
        if address and not address.is_global:raise ValueError('العناوين المحلية والخاصة والمحجوزة خارج نطاق الفحص.')
        if not address:
            if not re.fullmatch(r'[a-z0-9.-]+',host) or '.' not in host or any(not x or len(x)>63 or x.startswith('-') or x.endswith('-') for x in host.split('.')):raise ValueError('اسم النطاق غير صالح.')
            if all(x.isdigit() for x in host.split('.')) or host.startswith('0x'):raise ValueError('صيغة عنوان IP ملتبسة؛ استخدم الصيغة القياسية.')
            if host.endswith(('.localhost','.local','.internal','.invalid','.test','.example')):raise ValueError('هذا عنوان محلي أو محجوز للتجارب وليس نطاقًا عامًا للفحص.')
        if port is not None and port not in range(1,65536):raise ValueError('المنفذ غير صالح.')
    except (UnicodeError,ValueError) as error:
        raise ValueError(str(error) or 'تعذر قراءة الرابط.') from error
    path=quote(parts.path or '/',safe="/%:@!$&'()*+,;=-._~")
    # Lexical model never learns or needs query values / fragments / credentials.
    keys=sorted(set(key for key,_ in parse_qsl(parts.query,keep_blank_values=True)))
    keys=[quote(k,safe='-._~') for k in keys]
    model_text=host+path+('?'+'&'.join(keys) if keys else '')
    flags=[]
    def flag(code,title,detail,level='review'):flags.append(dict(code=code,title=title,detail=detail,level=level))
    if parts.username is not None:flag('userinfo','اسم قبل @ قد يخفي الوجهة','النطاق الحقيقي هو '+host+'؛ النص قبل @ ليس اسم الموقع الذي ستزوره.','high')
    if address:flag('ip','الوجهة عنوان IP','يصعب التحقق من هوية الجهة من عنوان IP وحده.')
    if any(x.startswith('xn--') for x in host.split('.')):flag('idn','اسم نطاق دولي مشفّر','قد يكون مشروعًا؛ راجع تهجئته للتأكد من عدم تشابه الحروف.')
    if parts.scheme.lower()=='http':flag('http','اتصال HTTP غير مشفّر','هذا ليس دليل تصيّد وحده. لا ترسل كلمات مرور أو معلومات حساسة عبره.')
    if host.count('.')>=4:flag('subdomains','أجزاء كثيرة في اسم النطاق','اسم خدمة مألوف في بداية النطاق لا يثبت أن الجهة المالكة هي نفسها.')
    if len(text)>180:flag('length','رابط طويل','الطول قد يصعب قراءة الوجهة لكنه شائع أيضًا في روابط سليمة.')
    if port and port not in [80,443]:flag('port','منفذ غير معتاد','قد يخدم تطبيقًا مشروعًا؛ تحقق من مصدر الرابط.')
    if host in {'bit.ly','tinyurl.com','t.co','is.gd','ow.ly','buff.ly','rb.gy','cutt.ly'}:flag('shortener','رابط مختصر يخفي الوجهة','لم نفتح الرابط أو نتبع تحويلاته؛ الفحص غير حاسم.')
    preview_host=('['+host+']') if address and address.version==6 else host
    return dict(host=host,model_text=model_text,assumed_https=assumed,flags=flags,
                display_url=parts.scheme.lower()+'://'+preview_host+((':'+str(port)) if port else '')+path+('?[القيم مخفية]' if parts.query else ''),
                query_values_omitted=bool(parts.query),contains_credentials=parts.username is not None)


class PublicSuffix:
    """Offline PSL grouping for evaluation: exact, wildcard and exception rules."""
    def __init__(self,text):
        rules=[line.strip().lower() for line in text.splitlines() if line.strip() and not line.startswith('//')]
        self.exact=set(r for r in rules if not r.startswith(('*.','!')))
        self.wild=set(r[2:] for r in rules if r.startswith('*.'))
        self.exceptions=set(r[1:] for r in rules if r.startswith('!'))
    def domain(self,host):
        labels=host.split('.');suffix=1
        for i in range(len(labels)):
            tail='.'.join(labels[i:])
            if tail in self.exceptions:return '.'.join(labels[max(0,i):])
            if tail in self.exact:suffix=max(suffix,len(labels)-i)
            if i>0 and tail in self.wild:suffix=max(suffix,len(labels)-i+1)
        return '.'.join(labels[-min(len(labels),suffix+1):])
