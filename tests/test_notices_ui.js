const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Notices list and unread badge (migration 109). Owner, 2026-12-11: every notice is also kept in a list inside FL.
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
const badge=require('../dashboard/notices-badge.js');

test('badge label caps at 99+',()=>{
 assert.equal(badge.label(1),'1');assert.equal(badge.label(99),'99');assert.equal(badge.label(100),'99+');
});

test('badge paints every counter and hides it at zero or when unknown',()=>{
 const spans=[{hidden:true,textContent:''},{hidden:true,textContent:''}];
 const doc={querySelectorAll:s=>{assert.equal(s,'[data-fl-notices-count]');return spans;}};
 badge.paint(doc,3);for(const s of spans){assert.equal(s.hidden,false);assert.equal(s.textContent,'3');}
 badge.paint(doc,0);for(const s of spans){assert.equal(s.hidden,true);assert.equal(s.textContent,'');}
 badge.paint(doc,NaN);for(const s of spans)assert.equal(s.hidden,true);
});

test('badge count asks only with a chosen name and reads only an available list',async()=>{
 const calls=[];const fetch=async(url,opts)=>{calls.push([url,opts]);return {ok:true,json:async()=>({available:true,unread:4})};};
 assert.equal(await badge.count({fetch,base:'https://api.test',headers:null}),null);
 assert.equal(calls.length,0);
 assert.equal(await badge.count({fetch,base:'https://api.test',headers:{'X-FL-Person':'Luz'}}),4);
 assert.equal(calls[0][0],'https://api.test/notices/count');assert.equal(calls[0][1].headers['X-FL-Person'],'Luz');
 const before=async()=>({ok:true,json:async()=>({available:false,unread:0})});
 assert.equal(await badge.count({fetch:before,base:'',headers:{}}),null);
 const refused=async()=>({ok:false,json:async()=>({})});
 assert.equal(await badge.count({fetch:refused,base:'',headers:{}}),null);
});

test('a notice link opens only a page of this dashboard',()=>{
 const source=read('notices.js');const line=source.match(/const safeLink=([^;]+);/);assert.ok(line,'safeLink defined');
 const safeLink=vm.runInNewContext('('+line[1]+')');
 assert.equal(safeLink('notices.html'),'notices.html');
 assert.equal(safeLink('receipt.html?id=12'),'receipt.html?id=12');
 for(const bad of ['https://evil.test/x.html','javascript:alert(1)','//evil.test/a.html','../x.html','a.html?x="><b>',null,42])assert.equal(safeLink(bad),null,String(bad));
});

test('the notices page is bilingual and loads the shared ledger scripts',()=>{
 const html=read('notices.html');
 assert.match(html,/data-en="My notices"/);assert.match(html,/data-es="Mis avisos"/);
 assert.match(html,/<script defer src="notices\.js\?v=\d+"/);
 assert.doesNotMatch(read('notices.js'),/innerHTML/,'no HTML from notice text');
});

test('dashboard sidebar, tab bar and ledger tool bar link the notices list with a badge',()=>{
 const index=read('index.html');
 assert.equal((index.match(/href="notices\.html"/g)||[]).length,2);
 assert.equal((index.match(/data-fl-notices-count/g)||[]).length,2);
 assert.match(index,/<script src="notices-badge\.js\?v=\d+"/);
 assert.match(read('receipt-shell.js'),/\['notices\.html','My notices \/ Mis avisos'\]/);
});
