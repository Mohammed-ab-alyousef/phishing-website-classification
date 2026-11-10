import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const sha = value => crypto.createHash('sha256').update(value).digest('hex');
const rawPath = path.join(root, 'data/raw/dataset_small.csv');
const raw = fs.readFileSync(rawPath);
// This source contains only numeric CSV cells. Reject other schemas explicitly.
const lines = raw.toString('utf8').trim().split(/\r?\n/);
const header = lines.shift().split(',');
const targetIndex = header.indexOf('phishing');
if (header.length !== 112 || targetIndex !== 111 || lines.length !== 58645) throw Error('Unexpected source schema');
const groups = new Map();
const counts = {0:0, 1:0};
const blanks = Array(112).fill(0), negativeOne = Array(112).fill(0), distinct = header.map(() => new Set());
const exactRows = new Set();
const mapping = [];
for (const [index, line] of lines.entries()) {
  const cells = line.split(',');
  if (cells.length !== header.length) throw Error(`Invalid CSV row ${index}`);
  cells.forEach((value,j) => {
    if (value.trim() === '') blanks[j]++;
    else if (!Number.isFinite(Number(value))) throw Error('Nonnumeric source value');
    if (value === '-1') negativeOne[j]++;
    distinct[j].add(value);
  });
  const y = cells[targetIndex];
  if (!['0','1'].includes(y)) throw Error('Invalid label');
  counts[y]++;
  exactRows.add(line);
  const key = sha(JSON.stringify(cells.slice(0,targetIndex).map(Number)));
  if (!groups.has(key)) groups.set(key, {key, ids:[], labels:new Set(), order:sha(`42:${key}`)});
  const group = groups.get(key);
  group.ids.push(index); group.labels.add(y);
  mapping.push({index, key, y, split:null});
}
for (const c of ['0','1']) if(counts[c]/lines.length < .4 || counts[c]/lines.length > .6) throw Error('Balance outside approved 40-60%');
for (const stratum of ['0','1','mixed']) {
  const selected = [...groups.values()].filter(g => (g.labels.size > 1 ? 'mixed' : [...g.labels][0]) === stratum)
    .sort((a,b) => a.order.localeCompare(b.order,'en') || a.key.localeCompare(b.key,'en'));
  const n = selected.reduce((s,g) => s+g.ids.length,0);
  let seen=0;
  for (const g of selected) {
    const midpoint=seen+g.ids.length/2;
    const split=midpoint <= n*.6 ? 'train' : midpoint <= n*.8 ? 'validation' : 'test';
    for(const id of g.ids) mapping[id].split=split;
    seen+=g.ids.length;
  }
}
const outputDir=path.join(root,'data/splits'); fs.mkdirSync(outputDir,{recursive:true});
const partitions={}, hashes={};
const write=(file,content) => fs.writeFileSync(path.join(root,file),content,'utf8');
write('data/processed/phishing-project.csv', [header.join(','),...lines].join('\n')+'\n');
const seenGroups = new Map();
for(const part of ['train','validation','test']) {
  const members=mapping.filter(r=>r.split===part), classCounts={0:0,1:0};
  for(const r of members) {
    classCounts[r.y]++;
    if(seenGroups.has(r.key) && seenGroups.get(r.key)!==part) throw Error('Group overlap');
    seenGroups.set(r.key,part);
  }
  const content=[header.join(','),...members.map(r=>lines[r.index])].join('\n')+'\n';
  write(`data/splits/${part}.csv`,content);
  hashes[part]=sha(content);
  partitions[part]={rows:members.length,legitimate:classCounts[0],phishing:classCounts[1],groups:new Set(members.map(r=>r.key)).size};
  if(members.length===0 || Object.values(classCounts).some(c=>c/members.length<.4 || c/members.length>.6)) throw Error('Partition balance failed');
}
if(Object.values(partitions).reduce((s,p)=>s+p.rows,0)!==lines.length || mapping.some(r=>r.split===null)) throw Error('Incomplete split');
write('data/splits/row-mapping.csv','source_row_id,group_id,split,phishing\n'+mapping.map(r=>`${r.index},${r.key},${r.split},${r.y}`).join('\n')+'\n');
write('data/column-profile.csv','column,unique_values,blank_values,minus_one_values\n'+header.map((name,j)=>`${name},${distinct[j].size},${blanks[j]},${negativeOne[j]}`).join('\n')+'\n');
const preview=[...mapping.filter(r=>r.y==='0').slice(0,5),...mapping.filter(r=>r.y==='1').slice(0,5)];
write('data/preview-10-records.csv',[header.join(','),...preview.map(r=>lines[r.index])].join('\n')+'\n');
const manifest={dataset:'Phishing Websites Dataset — published small variant',source_rows:lines.length,candidate_predictors:111,target:'phishing',labels:{0:'legitimate',1:'phishing'},class_counts:counts,seed:42,method:'SHA256 predictor groups, target-stratified approximate 60/20/20; mixed-label groups kept together',source_sha256:sha(raw),split_sha256:hashes,partitions,unique_predictor_groups:groups.size,extra_exact_duplicate_rows:lines.length-exactRows.size,blank_cells:blanks.reduce((a,b)=>a+b,0),columns_with_minus_one:header.filter((_,j)=>negativeOne[j]>0),checks:['all source rows assigned once','predictor groups disjoint','40-60% balance overall and in every split','numeric schema and binary target validated','source preserved'],trained:false};
write('data/splits/manifest.json',JSON.stringify(manifest,null,2)+'\n');
console.log(JSON.stringify({rows:lines.length,counts,partitions,duplicateRows:manifest.extra_exact_duplicate_rows,blankCells:manifest.blank_cells},null,2));
