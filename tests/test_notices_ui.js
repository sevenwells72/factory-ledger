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

test('a slow answer for the previous person is never shown after choosing another name',async()=>{
 // Codex review of 77ab6a2 (P2): Michael's list arriving after Luz was chosen must not fill Luz's page.
 const pending=[];const listeners=new Set();const windowListeners={};
 const made=[];const el=(tag,text,parent)=>{const n={tag,textContent:text||'',children:[],dataset:{},hidden:false,append(c){n.children.push(c);},replaceChildren(){n.children=[];}};if(parent)parent.children.push(n);made.push(n);return n;};
 const content=el('div');const notice=el('div');
 const ui={bind(){},el,t:(en)=>en,lang:'en',ready:Promise.resolve(false),notice(){},request:(path)=>new Promise(resolve=>pending.push({path,resolve}))};
 const context={FLLedger:ui,document:{getElementById:id=>id==='content'?content:notice},
  window:{addEventListener:(name,fn)=>{windowListeners[name]=fn;},FLPersonSelect:{on:fn=>{listeners.add(fn);}}},Date,Promise};
 vm.runInNewContext(read('notices.js'),context);
 const titles=()=>content.children.filter(n=>n.tag==='article').map(a=>a.children[0].textContent);
 listeners.forEach(fn=>fn({name:'Michael'}));          // Michael chosen: his list is requested
 listeners.forEach(fn=>fn({name:'Luz'}));              // then Luz, before Michael's answer arrives
 assert.equal(pending.length,2);
 pending[1].resolve({available:true,unread:1,notices:[{id:2,subject:'For Luz',body:'b',created_at:'2026-12-15T12:00:00Z',read:false}]});
 await new Promise(r=>setImmediate(r));
 pending[0].resolve({available:true,unread:1,notices:[{id:1,subject:'For Michael',body:'b',created_at:'2026-12-15T12:00:00Z',read:false}]});
 await new Promise(r=>setImmediate(r));
 assert.deepEqual(titles(),['For Luz']);
});

function pageHarness(){
 const session={actor:null};
 const pending=[];const listeners=new Set();
 const el=(tag,text,parent)=>{const n={tag,textContent:text||'',children:[],dataset:{},hidden:false,append(c){n.children.push(c);},replaceChildren(){n.children=[];}};if(parent)parent.children.push(n);return n;};
 const content=el('div');const notice=el('div');
 const ui={session,bind(){},el,t:(en)=>en,lang:'en',ready:Promise.resolve(false),notice(){},request:(path,body)=>new Promise(resolve=>pending.push({path,body,resolve}))};
 vm.runInNewContext(read('notices.js'),{FLLedger:ui,document:{getElementById:id=>id==='content'?content:notice},
  window:{addEventListener(){},FLPersonSelect:{on:fn=>{listeners.add(fn);}}},Date,Promise});
 const choose=name=>{session.actor={id:name};listeners.forEach(fn=>fn({name}));};
 content.contains=node=>content.children.includes(node);
 const find=(node,pred)=>{if(pred(node))return node;for(const c of node.children){const f=find(c,pred);if(f)return f;}return null;};
 return {pending,choose,content,find,tick:()=>new Promise(r=>setImmediate(r))};
}
const item=(id,subject)=>({id,subject,body:'b',created_at:'2026-12-15T12:00:00Z',read:false});

test('a read that finishes after another name was chosen leaves the new list alone; a double tap reads once',async()=>{
 // Codex re-check of f4e22ab (P2): Michael's slow "mark read" must not change Luz's unread count.
 const h=pageHarness();
 h.choose('Michael');h.pending[0].resolve({available:true,unread:1,notices:[item(1,'For Michael')]});await h.tick();
 const button=h.find(h.content,n=>n.tag==='button'&&n.textContent==='Mark as read');
 button.onclick();button.onclick();
 assert.equal(h.pending.filter(p=>p.path==='/notices/1/read').length,1,'one request for two taps');
 h.choose('Luz');const luzLoad=h.pending.find(p=>p.path.startsWith('/notices?')&&p!==h.pending[0]);
 luzLoad.resolve({available:true,unread:1,notices:[item(2,'For Luz')]});await h.tick();
 h.pending.find(p=>p.path==='/notices/1/read').resolve({});await h.tick();
 assert.ok(h.find(h.content,n=>n.tag==='span'&&n.textContent==='1 unread'),'Luz still has 1 unread');
});

test('the badge drops a slow count for the previous name and clears at once on a change',async()=>{
 // Codex re-check of f4e22ab (P2): Luz's 0 then Michael's late 9 must leave 0.
 const answers=[];const spans=[{hidden:true,textContent:''}];const listeners=new Set();let person='Michael';
 const root={document:{querySelectorAll:()=>spans},FLDashboard:{base:'',person:()=>({headers:()=>({'X-FL-Person':person})})},
  FLPersonSelect:{on:fn=>listeners.add(fn)},setInterval(){},fetch:(url,opts)=>new Promise(resolve=>answers.push({who:opts.headers['X-FL-Person'],resolve}))};
 root.window=root;
 vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../dashboard/notices-badge.js'),'utf8'),{window:root,globalThis:root,module:undefined,Number,String});
 const reply=(a,n)=>a.resolve({ok:true,json:async()=>({available:true,unread:n})});
 person='Luz';listeners.forEach(fn=>fn());
 assert.equal(spans[0].hidden,true);
 reply(answers[1],0);await new Promise(r=>setImmediate(r));
 reply(answers[0],9);await new Promise(r=>setImmediate(r));await new Promise(r=>setImmediate(r));
 assert.equal(spans[0].hidden,true);assert.equal(spans[0].textContent,'');
});

test('a refresh answered while a read is on its way keeps the card read and counts it once',async()=>{
 // Codex re-check of 9777562 (P2): Refresh, then Mark as read; the older list answer must not undo the read.
 const h=pageHarness();
 h.choose('Michael');h.pending[0].resolve({available:true,unread:2,notices:[item(1,'One'),item(2,'Two')]});await h.tick();
 h.find(h.content,n=>n.tag==='button'&&n.textContent==='Refresh').onclick();
 const refresh=h.pending[h.pending.length-1];
 h.find(h.content,n=>n.tag==='button'&&n.textContent==='Mark as read').onclick();   // notice 1 is listed first
 const read=h.pending.find(p=>p.path==='/notices/1/read');assert.ok(read);
 refresh.resolve({available:true,unread:2,notices:[item(1,'One'),item(2,'Two')]});await h.tick();
 read.resolve({});await h.tick();
 assert.ok(h.find(h.content,n=>n.tag==='span'&&n.textContent==='1 unread'),'one unread left');
 const buttons=[];(function walk(n){if(n.tag==='button'&&n.textContent==='Mark as read')buttons.push(n);n.children.forEach(walk);})(h.content);
 assert.equal(buttons.length,1,'only notice 2 still offers Mark as read');
});

test('refresh and read in either order, with the list taken before or after the read, show one unread',async()=>{
 // Codex re-check of c142d3b (P2): the server now returns cards and count from one snapshot; every
 // combination must end with notice 1 read, notice 2 unread and "1 unread".
 const before={available:true,unread:2,notices:[item(1,'One'),item(2,'Two')]};
 const after={available:true,unread:1,notices:[{...item(1,'One'),read:true},item(2,'Two')]};
 for(const [label,snapshot] of [['list taken before the read',before],['list taken after the read',after]]){
  for(const readFirst of [false,true]){
   const h=pageHarness();
   h.choose('Michael');h.pending[0].resolve({available:true,unread:2,notices:[item(1,'One'),item(2,'Two')]});await h.tick();
   h.find(h.content,n=>n.tag==='button'&&n.textContent==='Refresh').onclick();
   const refresh=h.pending[h.pending.length-1];
   h.find(h.content,n=>n.tag==='button'&&n.textContent==='Mark as read').onclick();
   const read=h.pending.find(p=>p.path==='/notices/1/read');
   if(readFirst){read.resolve({});await h.tick();refresh.resolve(JSON.parse(JSON.stringify(snapshot)));await h.tick();}
   else{refresh.resolve(JSON.parse(JSON.stringify(snapshot)));await h.tick();read.resolve({});await h.tick();}
   const why=label+(readFirst?', read answered first':', list answered first');
   assert.ok(h.find(h.content,n=>n.tag==='span'&&n.textContent==='1 unread'),why);
   assert.ok(h.find(h.content,n=>n.tag==='button'&&n.textContent==='Mark all as read'),why);
   const buttons=[];(function walk(n){if(n.tag==='button'&&n.textContent==='Mark as read')buttons.push(n);n.children.forEach(walk);})(h.content);
   assert.equal(buttons.length,1,why);
  }
 }
});

test('the badge sends the dashboard key with the chosen name, like every other dashboard read',async()=>{
 // Lot-history browser test: every real request must carry X-API-Key.
 const seen=[];const spans=[{hidden:true,textContent:''}];const listeners=new Set();
 const root={document:{querySelectorAll:()=>spans},FLDashboard:{base:'',key:async()=>'dash-key',person:()=>({headers:()=>({'X-FL-Person':'Luz'})})},
  FLPersonSelect:{on:fn=>listeners.add(fn)},setInterval(){},fetch:async(url,opts)=>{seen.push(JSON.parse(JSON.stringify(opts.headers)));assert.equal(opts.redirect,'error','a redirect must not carry the key elsewhere');return {ok:true,json:async()=>({available:true,unread:3})};}};
 root.window=root;
 vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../dashboard/notices-badge.js'),'utf8'),{window:root,globalThis:root,module:undefined,Number,String});
 listeners.forEach(fn=>fn());
 for(let i=0;i<5;i++)await new Promise(r=>setImmediate(r));
 assert.ok(seen.length>0);
 for(const h of seen)assert.deepEqual(h,{'X-FL-Person':'Luz','X-API-Key':'dash-key'});
 assert.equal(spans[0].textContent,'3');
});

test('only Michael sees the office email form and a name change drops the pending address',async()=>{
 const h=pageHarness(),find=text=>h.find(h.content,n=>n.textContent===text);
 const choose=async (name,edit_contact=true)=>{
   h.choose(name);h.pending.at(-1).resolve({available:true,unread:0,notices:[],edit_contact});await h.tick();
 };
 await choose('Michael',false);assert.equal(find('Edit Luz’s email'),null);
 for(const name of ['Luz','Miriam','Arturo']){
   await choose(name);assert.equal(find('Edit Luz’s email'),null);
 }
 await choose('Michael');find('Edit Luz’s email').onclick();
 const slow=h.pending.at(-1);assert.equal(slow.path,'/notices/office-contact');
 await choose('Miriam');slow.resolve({email:'desk@example.test'});await h.tick();
 assert.equal(h.find(h.content,n=>n.tag==='input'),null);
 await choose('Michael');find('Edit Luz’s email').onclick();
 h.pending.at(-1).resolve({email:'desk@example.test'});await h.tick();
 const email=h.find(h.content,n=>n.tag==='input');
 assert.equal(email.value,'desk@example.test');email.value='new@example.test';
 const form=h.find(h.content,n=>n.tag==='form');
 form.onsubmit({preventDefault(){}});
 const save=h.pending.at(-1);
 assert.equal(save.path,'/notices/office-contact');
 assert.deepEqual({...save.body},{previous:'desk@example.test',email:'new@example.test'});
 save.resolve({email:'new@example.test'});await h.tick();
 assert.ok(find('Edit Luz’s email'));
});
