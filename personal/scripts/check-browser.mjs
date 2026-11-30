import {readFileSync,writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {analyzeURL,prepareModel,lexicalScore,checkURL} from '../web/url-engine.mjs';
const model=prepareModel(JSON.parse(readFileSync('personal/web/url-model.json','utf8')));
const fixture=JSON.parse(readFileSync('work/personal-data/parity.json','utf8'));
let maximum=0;
for(const row of fixture){const error=Math.abs(lexicalScore(row.model_text,model).score-row.score);maximum=Math.max(maximum,error);assert(error<1e-10);}
for(const value of ['','javascript:alert(1)','file:///x','http://127.0.0.1/','http://2130706433/','http://0x7f000001/','http://[::ffff:127.0.0.1]/','http://[::1]/','http://192.168.1.1/','http://169.254.169.254/latest','https://x.invalid/','http://192.0.2.1/','https://bad domain.com/'])assert.throws(()=>analyzeURL(value));
const r=analyzeURL('https://bank.example.com:secret@attacker.org/login?token=abc123&user=alice#secret');
assert.equal(r.host,'attacker.org');assert.equal(r.model_text,'attacker.org/login?token&user');assert(!JSON.stringify(r).includes('abc123'));assert(!JSON.stringify(r).includes('alice'));assert(!JSON.stringify(r).includes('secret'));
assert.equal(checkURL('https://trusted.example.com@attacker.org/',model).status,'high');
assert.notEqual(checkURL('https://bit.ly/abcdef',model).status,'low');
assert.notEqual(checkURL('https://xn--bcher-kva.de/',model).status,'low');
assert.equal(analyzeURL('hxxps://www[.]wikipedia[.]org/').host,'www.wikipedia.org');
assert.equal(analyzeURL('https://example.com/a/../login').model_text,'example.com/a/../login');
assert.notEqual(checkURL('https://example.com/a/../login',model).status,'low');
assert.throws(()=>analyzeURL('https:example.com'));
const parserFixture=JSON.parse(readFileSync('work/personal-data/parser-parity.json','utf8'));
for(const row of parserFixture)assert.equal(analyzeURL(row.input).model_text,row.text);
const report={validation_records:fixture.length,maximum_absolute_score_difference:maximum,tolerance:1e-10,
  parser_records:parserFixture.length,
  guards:['public HTTP(S) only','private/loopback/link-local and reserved addresses rejected','query values and credentials removed','high-priority userinfo flag','shortener and IDN never low-risk','no URL visit or network in inference module']};
writeFileSync('personal/reports/browser_parity.json',JSON.stringify(report,null,2)+'\n');
console.log(report);
