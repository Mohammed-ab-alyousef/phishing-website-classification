import {readFileSync,writeFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {dirname,join} from 'node:path';
const root=dirname(fileURLToPath(import.meta.url));
const parser=readFileSync(join(root,'parser.js'),'utf8');
const engine=readFileSync(join(root,'../web/url-engine.mjs'),'utf8')
  .replaceAll('export function ','function ').replace('new URL(text)','new GmailParsedURL(text)');
const scanner=readFileSync(join(root,'scanner.js'),'utf8');
writeFileSync(join(root,'Code.gs'),[parser,engine,scanner].join('\n\n'),'utf8');
console.log('Built Code.gs from the existing frozen browser scorer plus Gmail adapter.');
