import fs from 'node:fs';
import assert from 'node:assert/strict';
import {predictNumeric,validateRows,parseCSV,toCSV} from '../web/engine.mjs';
const model=JSON.parse(fs.readFileSync('web/models.json','utf8'));
const fixture=JSON.parse(fs.readFileSync('work/browser-parity-fixture.json','utf8'));
const errors=[];
for(const info of model.models){
  let max=0;
  for(const [i,row] of fixture.rows.entries()){
    const got=predictNumeric(row,info),want=fixture.expected[info.name][i];
    max=Math.max(max,Math.abs(got.score-want.score));
    assert.equal(got.predicted_phishing,want.predicted_phishing,`${info.name} row ${i}`);
  }
  assert(max<1e-7,`${info.name} numeric parity error ${max}`);
  errors.push({family:info.name,validation_records:fixture.rows.length,max_absolute_score_error:max});
}
const row=Object.fromEntries(model.features.map((f,i)=>[f,fixture.rows[0][i]]));
assert.deepEqual(validateRows(parseCSV(toCSV([row],model.features)),model.features)[0],fixture.rows[0]);
assert.throws(()=>validateRows([{length_url:12}],model.features));
assert.throws(()=>validateRows([{...row,length_url:'hello'}],model.features));
assert.throws(()=>parseCSV('a,a\n1,2'));
assert.throws(()=>parseCSV('a,b\n"unterminated,2'));
fs.writeFileSync('reports/browser_parity.json',JSON.stringify({status:'passed',source:'140 validation/perturbed records, no new test predictions',models:errors,csv_and_input_validation:'passed'},null,2));
console.log(errors);
