import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {dirname,resolve,join} from 'node:path';
import vm from 'node:vm';
import {createHash} from 'node:crypto';
import {gzipSync,gunzipSync} from 'node:zlib';
import {analyzeURL,checkURL,prepareModel} from '../web/url-engine.mjs';

const base=dirname(fileURLToPath(import.meta.url)), repo=resolve(base,'../..');
const raw=readFileSync(join(repo,'personal/web/url-model.json'));
const model=prepareModel(JSON.parse(raw));
const code=readFileSync(join(base,'Code.gs'),'utf8');
const state={p:{},logs:[],calls:[],labels:[],triggers:[],messages:[],failed:new Set(),account:'mohammed.ab.alyousef@gmail.com'};
function blob(input){const b=Buffer.isBuffer(input)?input:typeof input==='string'?Buffer.from(input):Buffer.from(input);return {getBytes:()=>[...b],getDataAsString:enc=>b.toString((enc||'utf8').toLowerCase().replace('-','')),bytes:b};}
const props={getProperties:()=>({...state.p}),getProperty:k=>state.p[k]??null,setProperty:(k,v)=>{state.p[k]=v;},setProperties:o=>Object.assign(state.p,o)};
const sandbox={console:{log:x=>state.logs.push(x)},PropertiesService:{getScriptProperties:()=>props},
  LockService:{getScriptLock:()=>({tryLock:()=>true,releaseLock:()=>{}})},
  Utilities:{newBlob:blob,gzip:b=>blob(gzipSync(b.bytes)),ungzip:b=>blob(gunzipSync(b.bytes)),
    base64Encode:b=>Buffer.from(b).toString('base64'),base64Decode:s=>[...Buffer.from(s,'base64')],
    base64DecodeWebSafe:s=>[...Buffer.from(s,'base64url')],DigestAlgorithm:{SHA_256:'sha256'},
    computeDigest:(_,b)=>[...createHash('sha256').update(Buffer.from(b)).digest()]},
  UrlFetchApp:{fetch:url=>{state.calls.push(['fetch',url]);assert.equal(url,'https://mohammed-ab-alyousef.github.io/phishing-lab/personal/url-model.json');return {getResponseCode:()=>200,getContent:()=>[...raw],getContentText:()=>raw.toString()};}},
  Gmail:{Users:{getProfile:()=>({emailAddress:state.account}),Labels:{list:()=>({labels:state.labels}),create:x=>{const l={...x,id:'Label_'+state.labels.length};state.labels.push(l);return l;}},Messages:{
    list:(_,q)=>{state.calls.push(['list',q]);const marked=new Set(state.calls.filter(x=>x[0]==='modify').map(x=>x[1]));return {messages:state.messages.filter(x=>!marked.has(x.id)).slice(0,q.maxResults).map(x=>({id:x.id}))};},
    get:(_,id)=>{if(state.failed.has(id))throw Error('private failure body');return state.messages.find(x=>x.id===id);},
    modify:(body,_,id)=>{state.calls.push(['modify',id,body]);assert(!('removeLabelIds' in body));}
  }}},ScriptApp:{getProjectTriggers:()=>state.triggers,newTrigger:handler=>({timeBased(){return this;},everyMinutes(n){assert.equal(n,5);return this;},create(){const t={getHandlerFunction:()=>handler};state.triggers.push(t);return t;}}),deleteTrigger:t=>{state.triggers=state.triggers.filter(x=>x!==t);}}
};
vm.createContext(sandbox);vm.runInContext(code,sandbox);
const json=x=>JSON.parse(JSON.stringify(x));
let checks=0;function test(name,fn){fn();checks++;console.log('PASS',name);}
const text=(value,mime='text/plain')=>({mimeType:mime,body:{data:Buffer.from(value).toString('base64url')}});
test('Disabled scanner makes no mail requests',()=>{assert.equal(sandbox.scanGmailInbox().enabled,false);assert.equal(state.calls.length,0);});
test('Preparation pins model and stores it within property quotas',()=>{sandbox.prepareGmailLab();assert(Number(state.p.PL1_MODEL_COUNT)>1);assert(Object.values(state.p).reduce((n,x)=>n+x.length,0)<450000);assert(Object.values(state.p).every(x=>x.length<=9000));});
test('Stored model matches frozen browser numerical scores',()=>{
  const gasModel=sandbox.plModel_();
  const fixtures=JSON.parse(readFileSync(resolve(repo,'../bank-marketing-classification/work/personal-data/parity.json')));
  for(const row of fixtures)assert(Math.abs(sandbox.lexicalScore(row.model_text,gasModel).score-row.score)<1e-10);
});
let supported=0,reviewed=0;
test('Accepted parser inputs match browser canonical model text',()=>{
  const fixtures=JSON.parse(readFileSync(resolve(repo,'../bank-marketing-classification/work/personal-data/parser-parity.json')));
  for(const row of fixtures){
    let actual;try{actual=sandbox.analyzeURL(row.input);}catch{reviewed++;continue;}
    assert.equal(actual.model_text,analyzeURL(row.input).model_text);supported++;
  }
  assert(supported>1000);
});
test('Private, encoded IP and unsupported schemes are never accepted',()=>{
  for(const url of ['http://127.0.0.1/','http://2130706433/','http://0x7f000001/','http://0177.0.0.1/','http://192.168.1.1/','http://[::1]/','https://bad domain.com/','javascript:alert(1)'])assert.throws(()=>sandbox.analyzeURL(url));
});
test('HTML anchor target is checked rather than the displayed address',()=>{
  const payload=text('<a href="https://trusted.example.com@attacker.org/login?token=PRIVATE_TOKEN">https://www.wikipedia.org/</a>','text/html');
  assert.equal(sandbox.plAssess_(payload,sandbox.plModel_()).status,'high');
  const urls=sandbox.plExtract_(payload).urls;assert(urls.some(x=>x.includes('@attacker.org')));
});
test('HTML entities and relative or unsupported targets receive review',()=>{
  assert.equal(sandbox.plExtract_(text('<a href="https&#58;//bit.ly/a?x=1&amp;y=2">go</a>','text/html')).urls[0],'https://bit.ly/a?x=1&y=2');
  for(const href of ['/login','javascript:alert(1)'])assert.equal(sandbox.plAssess_(text(`<a href="${href}">go</a>`,'text/html'),sandbox.plModel_()).status,'review');
});
test('Unsupported IDN, incomplete text, and encrypted bodies are not marked clean',()=>{
  for(const p of [text('https://مثال.com/'),text('a'.repeat(200010)),{mimeType:'multipart/encrypted'},{mimeType:'text/html',body:{attachmentId:'hidden-body'}}])assert.equal(sandbox.plAssess_(p,sandbox.plModel_()).status,'review');
});
test('Attachment bodies are never extracted or downloaded',()=>{
  const p={mimeType:'multipart/mixed',parts:[text('Hello'),{...text('https://attacker.org/','text/html'),filename:'invoice.html'}]};
  assert.equal(sandbox.plExtract_(p).urls.length,0);
});
test('URL limits are explicit incomplete assessments',()=>{
  const p=text(Array.from({length:45},(_,i)=>`https://www.wikipedia.org/path${i}`).join('\n'));
  assert.equal(sandbox.plExtract_(p).urls.length,40);assert(sandbox.plExtract_(p).incomplete);
});
test('Start is idempotent and excludes old messages',()=>{
  sandbox.startGmailLab();sandbox.startGmailLab();assert.equal(state.triggers.length,1);assert.equal(state.labels.length,3);
  const since=Number(state.p.PL1_START_MS);
  state.messages=[{id:'old',internalDate:String(since-10000),labelIds:['INBOX'],payload:text('https://www.wikipedia.org/')},
    {id:'new',threadId:'same-thread',internalDate:String(since+1000),labelIds:['INBOX','UNREAD'],payload:text('https://www.wikipedia.org/')},
    {id:'new-reply',threadId:'same-thread',internalDate:String(since+1001),labelIds:['INBOX','UNREAD'],payload:text('https://x.example.com@attacker.org/login')},
    {id:'failed',internalDate:String(since+1002),labelIds:['INBOX'],payload:text('Hello')}];
  state.failed.add('failed');const r=sandbox.scanGmailInbox();assert.equal(r.checked,2);assert.equal(r.high,1);assert.equal(r.errors,1);
  const changed=state.calls.filter(x=>x[0]==='modify').map(x=>x[1]);assert.deepEqual(changed,['new','new-reply']);
  assert(state.calls.find(x=>x[0]==='list')[1].q.includes('after:'));
});
test('Failed messages are retried; previews make no label modifications',()=>{
  state.failed.clear();const r=sandbox.scanGmailInbox();assert.equal(r.checked,1);
  const count=state.calls.filter(x=>x[0]==='modify').length;sandbox.previewGmailLab();assert.equal(state.calls.filter(x=>x[0]==='modify').length,count);
});
test('Logs and saved summary contain no message IDs, URLs or private content',()=>{
  const s=JSON.stringify(state.logs)+state.p.PL1_LAST_RUN;
  for(const forbidden of ['PRIVATE_TOKEN','attacker.org','wikipedia.org','private failure body','new-reply'])assert(!s.includes(forbidden));
});
test('Wrong Gmail account is rejected before activation',()=>{
  state.account='other@gmail.com';assert.throws(()=>sandbox.startGmailLab(),/ACCOUNT_MISMATCH/);state.account='mohammed.ab.alyousef@gmail.com';
});
test('Tampered stored model cannot run',()=>{
  const saved=state.p.PL1_MODEL_0;state.p.PL1_MODEL_0='broken';assert.throws(()=>sandbox.plModel_());state.p.PL1_MODEL_0=saved;
});
test('Stopping disables scanner and removes only its triggers',()=>{
  state.triggers.push({getHandlerFunction:()=> 'unrelatedJob'});sandbox.stopGmailLab();assert.equal(state.triggers.length,1);assert.equal(state.triggers[0].getHandlerFunction(),'unrelatedJob');assert.equal(sandbox.scanGmailInbox().enabled,false);
});
const report={checks,passed:true,parserSupported:supported,parserSentForReview:reviewed,scoreTolerance:1e-10,liveGmailAccess:false,triggerActivated:false};
writeFileSync(join(base,'verification.json'),JSON.stringify(report,null,2)+'\n');console.log(report);
