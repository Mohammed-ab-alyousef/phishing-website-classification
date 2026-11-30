// Conservative URL adapter for Apps Script, where WHATWG URL is unavailable.
// Unsupported forms are sent for review; this adapter never visits a destination.
class GmailParsedURL {
  constructor(input) {
    const m = /^(https?):\/\/([^/?#]+)([^?#]*)(?:\?([^#]*))?(?:#.*)?$/i.exec(input);
    if (!m) throw Error('Unsupported URL form');
    this.protocol = m[1].toLowerCase() + ':';
    let authority = m[2];
    const at = authority.lastIndexOf('@');
    this.username = at >= 0 && authority.slice(0, at) ? 'present' : '';
    this.password = '';
    if (at >= 0) authority = authority.slice(at + 1);
    // Unicode hosts, IPv6, encoded hosts and unusual numeric IP forms need review.
    if (/[^\x21-\x7e]|[%\[\]]/.test(authority)) throw Error('Unsupported host form');
    const hp = /^([^:]+)(?::(\d+))?$/.exec(authority);
    if (!hp) throw Error('Unsupported authority');
    this.hostname = hp[1].toLowerCase();
    this.port = hp[2] === undefined ? '' : String(Number(hp[2]));
    if (this.port && Number(this.port) > 65535) throw Error('Unsupported port');
    if ((this.protocol === 'https:' && this.port === '443') ||
        (this.protocol === 'http:' && this.port === '80')) this.port = '';
    if (/^(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+))*$/i.test(this.hostname)) {
      if (!/^\d+\.\d+\.\d+\.\d+$/.test(this.hostname) ||
          this.hostname.split('.').some(x => Number(x) > 255 || (x.length > 1 && x[0] === '0')))
        throw Error('Unsupported IP form');
    }
    const query = m[4] === undefined ? '' : m[4];
    this.search = query ? '?' + query : '';
    const keys = query.split('&').filter(Boolean).map(pair =>
      decodeURIComponent(pair.split('=')[0].replace(/\+/g, ' ')));
    this.searchParams = {keys: () => keys.values()};
  }
}


// No network calls, navigation, storage or analytics. Input is parsed as text only.
const flagsText={
  userinfo:['اسم قبل @ قد يخفي الوجهة','النطاق الحقيقي هو HOST؛ ما قبل @ ليس اسم الموقع الذي ستزوره.','high'],
  ip:['الوجهة عنوان IP','يصعب التحقق من هوية الجهة من عنوان IP وحده.','review'],
  idn:['اسم نطاق دولي مشفّر','قد يكون مشروعًا؛ راجع تهجئته لتفادي تشابه الحروف.','review'],
  http:['اتصال HTTP غير مشفّر','ليس دليل تصيّد وحده؛ لا ترسل كلمات مرور أو معلومات حساسة عبره.','review'],
  subdomains:['أجزاء كثيرة في اسم النطاق','اسم جهة مألوفة في بداية النطاق لا يثبت أنها تملكه.','review'],
  length:['رابط طويل','قد يصعب قراءة الوجهة، لكنه شائع أيضًا في روابط سليمة.','review'],
  dotpath:['مقاطع تغيّر تفسير المسار','يحتوي المسار على . أو .. وقد يطويه المتصفح قبل الوصول للوجهة. تحقق من مصدره.','review'],
  port:['منفذ غير معتاد','قد يخدم تطبيقًا مشروعًا؛ تحقق من مصدر الرابط.','review'],
  shortener:['رابط مختصر يخفي الوجهة','لم نفتح الرابط أو نتبع تحويلاته؛ الفحص غير حاسم.','review']
};
function analyzeURL(value){
  if(typeof value!=='string')throw Error('أدخل الرابط كنص.');
  let text=value.trim();
  if(!text||text.length>4096)throw Error('أدخل رابطًا بطول لا يتجاوز 4096 حرفًا.');
  text=text.replace(/^hxxps:/i,'https:').replace(/^hxxp:/i,'http:').replaceAll('[.]','.');
  if(/[\s\u0000-\u001f\u007f\\]/u.test(text))throw Error('الرابط يحتوي مسافات أو محارف غير صالحة. استخدم الرابط الأصلي المشفّر.');
  const assumed_https=!/^[a-z][a-z0-9+.-]*:/i.test(text);
  if(assumed_https)text='https://'+text;
  if(!/^https?:\/\/[^/?#]/i.test(text))throw Error('استخدم رابطًا كاملًا يبدأ بـ http:// أو https://.');
  let url;try{url=new GmailParsedURL(text);}catch{throw Error('تعذر قراءة الرابط. أدخل اسم نطاق كاملًا أو رابط http/https.');}
  if(!['https:','http:'].includes(url.protocol))throw Error('ندعم روابط http وhttps فقط.');
  const host=url.hostname.toLowerCase();
  if(!host||host.endsWith('.'))throw Error('استخدم اسم نطاق كاملًا دون نقطة أخيرة.');
  const ip4=/^\d+\.\d+\.\d+\.\d+$/.test(host),ip6=host.startsWith('[');
  if(ip4){
    const [a,b,c]=host.split('.').map(Number);
    if(a===0||a===10||a===127||a>=224||(a===100&&b>=64&&b<=127)||(a===169&&b===254)||(a===172&&b>=16&&b<=31)||(a===192&&(b===168||(b===0&&[0,2].includes(c))))||(a===198&&(b===18||b===19||(b===51&&c===100)))||(a===203&&b===0&&c===113))throw Error('العناوين المحلية والخاصة والمحجوزة خارج نطاق الفحص.');
  }else if(ip6){
    // Only global 2000::/3; mapped/loopback/link-local/ULA/documentation addresses are refused.
    if(!/^\[[23][0-9a-f]{3}:/i.test(host)||/^\[2001:db8:/i.test(host))throw Error('العناوين المحلية والخاصة والمحجوزة خارج نطاق الفحص.');
  }else{
    if(!/^[a-z0-9.-]+$/.test(host)||!host.includes('.')||host.split('.').some(p=>!p||p.length>63||p.startsWith('-')||p.endsWith('-')))throw Error('اسم النطاق غير صالح.');
    if(/\.(localhost|local|internal|invalid|test|example)$/.test(host))throw Error('هذا عنوان محلي أو محجوز للتجارب وليس نطاقًا عامًا للفحص.');
  }
  // Preserve the source path text (including dot-segments), matching training.
  // WHATWG URL.pathname silently folds those segments, which would change model input.
  const rawPath=text.replace(/^https?:\/\/[^/?#]*/i,'').split(/[?#]/)[0]||'/';
  const path=rawPath.replace(/[^A-Za-z0-9/%:@!$&'()*+,;=._~-]/gu,c=>encodeURIComponent(c));
  const keys=[...new Set([...url.searchParams.keys()])].sort().map(k=>encodeURIComponent(k).replace(/[!'()*]/g,c=>'%'+c.charCodeAt(0).toString(16).toUpperCase()));
  const model_text=host.replace(/^\[|\]$/g,'')+path+(keys.length?'?'+keys.join('&'):'');
  const flags=[];
  function flag(code){const [title,detail,level]=flagsText[code];flags.push({code,title,detail:detail.replace('HOST',host),level});}
  if(url.username||url.password)flag('userinfo');
  if(ip4||ip6)flag('ip');
  if(host.split('.').some(x=>x.startsWith('xn--')))flag('idn');
  if(url.protocol==='http:')flag('http');
  if((host.match(/\./g)||[]).length>=4)flag('subdomains');
  if(text.length>180)flag('length');
  if(/\/(?:\.|%2e)(?:\.|%2e)?(?:\/|$)/i.test(path))flag('dotpath');
  if(url.port&&!['80','443'].includes(url.port))flag('port');
  if(new Set(['bit.ly','tinyurl.com','t.co','is.gd','ow.ly','buff.ly','rb.gy','cutt.ly']).has(host))flag('shortener');
  return {host,model_text,assumed_https,flags,display_url:url.protocol+'//'+host+(url.port?':'+url.port:'')+path+(url.search?'?[القيم مخفية]':''),query_values_omitted:!!url.search,contains_credentials:!!(url.username||url.password)};
}

function prepareModel(bundle){
  return {...bundle,index:new Map(bundle.tokens.map((token,i)=>[token,i]))};
}
function lexicalScore(text,model){
  text=text.toLowerCase().replace(/\s\s+/gu,' ');
  const counts=new Map();let total=0,matched=0;
  for(let n=3;n<=5;n++)for(let j=0;j+n<=text.length;j++){
    total++;const token=text.slice(j,j+n),i=model.index.get(token);
    if(i!==undefined){counts.set(i,(counts.get(i)||0)+1);matched++;}
  }
  let norm=0;const values=[];
  for(const [i,count] of counts){const tfidf=(1+Math.log(count))*model.idf[i];values.push([i,tfidf]);norm+=tfidf*tfidf;}
  norm=Math.sqrt(norm);let z=model.intercept;const effects=[];
  for(const [i,value] of values){const effect=(value/norm)*model.coef[i];z+=effect;effects.push({pattern:model.tokens[i],effect});}
  const score=z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));
  return {score,coverage:total?matched/total:0,known_patterns:counts.size,
    positive_patterns:effects.filter(x=>x.effect>0).sort((a,b)=>b.effect-a.effect).slice(0,5),
    negative_patterns:effects.filter(x=>x.effect<0).sort((a,b)=>a.effect-b.effect).slice(0,5)};
}
function checkURL(value,model){
  const analysis=analyzeURL(value);const result=lexicalScore(analysis.model_text,model);
  const uncertain=analysis.flags.some(f=>['shortener','idn','ip'].includes(f.code))||result.coverage<.08||result.known_patterns<8;
  const hard=analysis.flags.some(f=>f.level==='high');
  const status=hard||result.score>=model.high_threshold?'high':uncertain||analysis.flags.length||result.score>=model.low_threshold?'review':'low';
  return {...analysis,...result,status,limited:uncertain,
    status_title:{high:'مؤشرات اشتباه مرتفعة',review:'يحتاج تحققًا إضافيًا',low:'لم تظهر أنماط قوية في نص الرابط'}[status],
    recommendation:status==='high'?'لا تدخل بيانات حساسة. افتح موقع الجهة من تطبيقها أو عنوانها المعروف بدل هذا الرابط.':status==='review'?'تحقق من المرسل والوجهة عبر قناة مستقلة. نتيجة النص وحدها غير كافية للحسم.':'هذه نتيجة محدودة لشكل الرابط، وليست تصريحًا بأنه آمن. تحقق من مصدره قبل إدخال بياناتك.'};
}


// Runs only inside the owner's private Google Apps Script project.
// No mail sending, deletion, archiving, attachment download, or destination visit.
const GMAIL_LAB = Object.freeze({
  expectedAccount: 'mohammed.ab.alyousef@gmail.com',
  modelURL: 'https://mohammed-ab-alyousef.github.io/phishing-lab/personal/url-model.json',
  modelSHA256: 'c8b656758e7de3312614703fdf332a15edba15865194e2daa190c00ca7e53bab',
  checked: 'PhishingLab-Checked-v1', high: 'PhishingLab-High-v1', review: 'PhishingLab-Review-v1',
  prefix: 'PL1_', maxMessages: 25, maxURLs: 40, maxBodyChars: 200000, budgetMs: 180000
});

function plProperties_() { return PropertiesService.getScriptProperties(); }
function plAssertAccount_() {
  const account = Gmail.Users.getProfile('me').emailAddress;
  if (!account || account.toLowerCase() !== GMAIL_LAB.expectedAccount)
    throw Error('ACCOUNT_MISMATCH: استخدم حساب Gmail المقصود فقط.');
}
function plDigest_(bytes) {
  return Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, bytes)
    .map(x => ((x + 256) % 256).toString(16).padStart(2, '0')).join('');
}

// Preparation downloads only a fixed public model; email data are never sent there.
function prepareGmailLab() {
  plAssertAccount_();
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(1000)) throw Error('BUSY');
  try {
    const response = UrlFetchApp.fetch(GMAIL_LAB.modelURL, {followRedirects: false, muteHttpExceptions: true});
    if (response.getResponseCode() !== 200 || plDigest_(response.getContent()) !== GMAIL_LAB.modelSHA256)
      throw Error('MODEL_INTEGRITY_FAILED');
    const raw = response.getContentText('UTF-8');
    const model = JSON.parse(raw);
    if (model.version !== 'personal-url-v1' || model.tokens.length !== model.coef.length ||
        model.tokens.length !== model.idf.length) throw Error('MODEL_SCHEMA_FAILED');
    const encoded = Utilities.base64Encode(Utilities.gzip(Utilities.newBlob(raw)).getBytes());
    if (encoded.length > 430000) throw Error('MODEL_STORAGE_LIMIT');
    const updates = {}; let count = 0;
    for (let i = 0; i < encoded.length; i += 8000) updates['PL1_MODEL_' + count++] = encoded.slice(i, i + 8000);
    updates.PL1_MODEL_COUNT = String(count);
    updates.PL1_MODEL_HASH = GMAIL_LAB.modelSHA256;
    // Model and marker are written together. No inbox labels or trigger yet.
    plProperties_().setProperties(updates, false);
    const result = {prepared: true, model: model.version, automationEnabled: false};
    console.log(JSON.stringify(result)); return result;
  } finally { lock.releaseLock(); }
}

function plModel_() {
  const p = plProperties_().getProperties();
  if (p.PL1_MODEL_HASH !== GMAIL_LAB.modelSHA256) throw Error('RUN_PREPARE_FIRST');
  const count = Number(p.PL1_MODEL_COUNT);
  if (!Number.isInteger(count) || count < 1 || count > 60) throw Error('MODEL_STORAGE_INVALID');
  let encoded = '';
  for (let i = 0; i < count; i++) {
    if (!p['PL1_MODEL_' + i]) throw Error('MODEL_STORAGE_INCOMPLETE');
    encoded += p['PL1_MODEL_' + i];
  }
  const raw = Utilities.ungzip(Utilities.newBlob(Utilities.base64Decode(encoded), 'application/x-gzip', 'model.gz')).getDataAsString('UTF-8');
  if (plDigest_(Utilities.newBlob(raw).getBytes()) !== GMAIL_LAB.modelSHA256) throw Error('MODEL_INTEGRITY_FAILED');
  return prepareModel(JSON.parse(raw));
}

function plLabels_() {
  const existing = (Gmail.Users.Labels.list('me').labels || []);
  const ids = {};
  for (const key of ['checked', 'high', 'review']) {
    const name = GMAIL_LAB[key]; let label = existing.find(x => x.name === name);
    if (!label) label = Gmail.Users.Labels.create({name, labelListVisibility: 'labelShow', messageListVisibility: 'show'}, 'me');
    ids[key] = label.id;
  }
  return ids;
}

function startGmailLab() {
  plAssertAccount_(); plModel_();
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(1000)) throw Error('BUSY');
  try {
    const p = plProperties_();
    plLabels_();
    // Preserve the initial starting point on resume; existing old mail is excluded.
    if (!p.getProperty('PL1_START_MS')) p.setProperty('PL1_START_MS', String(Date.now()));
    const active = ScriptApp.getProjectTriggers().filter(x => x.getHandlerFunction() === 'scanGmailInbox');
    if (!active.length) ScriptApp.newTrigger('scanGmailInbox').timeBased().everyMinutes(5).create();
    // Created before enabling; a concurrent first tick will simply return while disabled.
    p.setProperty('PL1_ENABLED', 'true');
    const status = {enabled: true, intervalMinutes: 5, scope: 'New inbox messages since first activation; URL text only'};
    console.log(JSON.stringify(status)); return status;
  } finally { lock.releaseLock(); }
}

function stopGmailLab() {
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(1000)) throw Error('BUSY');
  try {
    plProperties_().setProperty('PL1_ENABLED', 'false');
    for (const trigger of ScriptApp.getProjectTriggers())
      if (trigger.getHandlerFunction() === 'scanGmailInbox') ScriptApp.deleteTrigger(trigger);
    console.log(JSON.stringify({enabled: false})); return {enabled: false};
  } finally { lock.releaseLock(); }
}

function plDecodeEntities_(text) {
  const named = {amp: '&', quot: '"', apos: "'", lt: '<', gt: '>', colon: ':', sol: '/', nbsp: ' '};
  return text.replace(/&(#x[0-9a-f]+|#\d+|amp|quot|apos|lt|gt|colon|sol|nbsp);/gi, (_, entity) => {
    if (entity[0] !== '#') return named[entity.toLowerCase()];
    const hex = entity[1].toLowerCase() === 'x';
    const n = parseInt(entity.slice(hex ? 2 : 1), hex ? 16 : 10);
    return n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : '\ufffd';
  });
}

function plExtract_(payload) {
  const urls = new Set(); let incomplete = false, bodyChars = 0;
  function add(raw, fromHref) {
    let value = plDecodeEntities_(raw).trim();
    if (value.startsWith('//')) value = 'https:' + value;
    if (/^(?:mailto:|tel:|cid:|#)/i.test(value) || !value) return;
    if (!/^h(?:tt|xx)ps?:\/\//i.test(value)) { if (fromHref) incomplete = true; return; }
    if (!fromHref) value = value.replace(/[).,;!]+$/g, '');
    if (value.length > 4096) { incomplete = true; return; }
    if (urls.size >= GMAIL_LAB.maxURLs && !urls.has(value)) { incomplete = true; return; }
    urls.add(value);
  }
  function walk(part, depth) {
    if (!part || depth > 20) { incomplete = true; return; }
    const mime = (part.mimeType || '').toLowerCase();
    if (/encrypted|pkcs7-mime/.test(mime)) incomplete = true;
    // Skip all attachments, including HTML attachments. Never call Attachments.get.
    if (part.filename) return;
    if (mime === 'text/plain' || mime === 'text/html') {
      if (part.body && part.body.attachmentId && !part.body.data) incomplete = true;
      if (part.body && part.body.data) {
        try {
          const headers = part.headers || [];
          const ct = headers.find(x => String(x.name).toLowerCase() === 'content-type');
          const charset = ct && /charset\s*=\s*["']?([^\s;"']+)/i.exec(ct.value);
          let text = Utilities.newBlob(Utilities.base64DecodeWebSafe(part.body.data)).getDataAsString(charset ? charset[1] : 'UTF-8');
          const remaining = Math.max(0, GMAIL_LAB.maxBodyChars - bodyChars);
          if (text.length > remaining) { incomplete = true; text = text.slice(0, remaining); }
          bodyChars += text.length;
          if (mime === 'text/html') {
            text = text.replace(/<!--[\s\S]*?-->|<script\b[\s\S]*?<\/script\s*>|<style\b[\s\S]*?<\/style\s*>/gi, ' ');
            const href = /<a\b[^>]*?\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/gi;
            let m;
            while ((m = href.exec(text))) add(m[1] !== undefined ? m[1] : m[2] !== undefined ? m[2] : m[3], true);
            if (/<base\b/i.test(text)) incomplete = true;
            text = text.replace(/<[^>]*>/g, ' ');
          }
          text = plDecodeEntities_(text);
          for (const match of text.matchAll(/h(?:tt|xx)ps?:\/\/[^\s<>"'\u0000-\u001f]+/gi)) add(match[0], false);
        } catch (_) { incomplete = true; }
      }
    }
    for (const child of (part.parts || [])) walk(child, depth + 1);
  }
  walk(payload, 0);
  return {urls: [...urls], incomplete};
}

function plAssess_(payload, model) {
  const extracted = plExtract_(payload); let status = extracted.incomplete ? 'review' : 'checked';
  for (const url of extracted.urls) {
    try {
      const r = checkURL(url, model);
      if (r.status === 'high') status = 'high';
      else if (r.status === 'review' && status !== 'high') status = 'review';
    } catch (_) { if (status !== 'high') status = 'review'; }
  }
  // Only return counts/status. Do not persist bodies, URLs, subjects or senders.
  return {status, links: extracted.urls.length, incomplete: extracted.incomplete};
}

function plList_(since, limit) {
  return Gmail.Users.Messages.list('me', {
    q: 'in:inbox after:' + Math.floor(since / 1000) + ' -label:' + GMAIL_LAB.checked,
    maxResults: limit, includeSpamTrash: false
  });
}

function scanGmailInbox() {
  const p = plProperties_();
  if (p.getProperty('PL1_ENABLED') !== 'true') return {enabled: false};
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(1000)) return {busy: true};
  const summary = {checked: 0, high: 0, review: 0, errors: 0, backlog: false};
  try {
    plAssertAccount_();
    const started = Date.now(), since = Number(p.getProperty('PL1_START_MS'));
    if (!Number.isFinite(since) || since <= 0) throw Error('START_TIME_INVALID');
    const model = plModel_(), labels = plLabels_(), batch = plList_(since, GMAIL_LAB.maxMessages);
    summary.backlog = Boolean(batch.nextPageToken);
    for (const ref of (batch.messages || [])) {
      if (Date.now() - started > GMAIL_LAB.budgetMs) { summary.backlog = true; break; }
      try {
        const message = Gmail.Users.Messages.get('me', ref.id, {format: 'full'});
        if (Number(message.internalDate) < since || !(message.labelIds || []).includes('INBOX')) continue;
        const result = plAssess_(message.payload, model);
        const addLabelIds = [labels.checked];
        if (result.status === 'high') addLabelIds.push(labels.high);
        else if (result.status === 'review') addLabelIds.push(labels.review);
        Gmail.Users.Messages.modify({addLabelIds}, 'me', ref.id);
        summary.checked++;
        if (result.status !== 'checked') summary[result.status]++;
      } catch (_) { summary.errors++; } // Leave failed messages unmarked for retry.
    }
    p.setProperty('PL1_LAST_RUN', JSON.stringify({at: new Date().toISOString(), ...summary}));
    console.log(JSON.stringify(summary)); return summary;
  } catch (_) {
    p.setProperty('PL1_LAST_ERROR', new Date().toISOString() + ' RUN_FAILED');
    // A generic failure reaches Google trigger diagnostics without private content.
    throw Error('GMAIL_LAB_RUN_FAILED: check model preparation and Google permissions.');
  } finally { lock.releaseLock(); }
}

function previewGmailLab() {
  plAssertAccount_();
  const model = plModel_(), since = Date.now() - 24 * 60 * 60 * 1000, batch = plList_(since, 5);
  const summary = {previewOnly: true, messages: 0, high: 0, review: 0, labelsChanged: 0};
  for (const ref of (batch.messages || [])) {
    const message = Gmail.Users.Messages.get('me', ref.id, {format: 'full'});
    const result = plAssess_(message.payload, model); summary.messages++;
    if (result.status !== 'checked') summary[result.status]++;
  }
  console.log(JSON.stringify(summary)); return summary;
}

function gmailLabStatus() {
  const p = plProperties_();
  const result = {enabled: p.getProperty('PL1_ENABLED') === 'true',
    prepared: p.getProperty('PL1_MODEL_HASH') === GMAIL_LAB.modelSHA256,
    lastRun: JSON.parse(p.getProperty('PL1_LAST_RUN') || 'null'),
    lastError: p.getProperty('PL1_LAST_ERROR') || null,
    triggers: ScriptApp.getProjectTriggers().filter(x => x.getHandlerFunction() === 'scanGmailInbox').length};
  console.log(JSON.stringify(result)); return result;
}
