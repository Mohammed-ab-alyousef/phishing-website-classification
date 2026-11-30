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
