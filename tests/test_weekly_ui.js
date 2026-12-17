const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Michael's weekly view (card A49): the page only shows what GET /reports/weekly answers.
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
const link=require('../dashboard/weekly-link.js');
const settle=async()=>{for(let i=0;i<10;i++)await new Promise(r=>setImmediate(r));};

const ANSWER=(start='2026-12-07',extra={})=>({week:{start,end:'2026-12-13',previous:'2026-11-30',next:'2026-12-14',current:false},
 open_now:{open:15,overdue:12},count:1,highlighted:1,rows:[{key:'receipt:ADJ-1',at:'2026-12-10T10:58:00-05:00',happened_at:null,kind:'adjust',exception_kind:null,
 who_en:'Arturo',who_es:'Arturo',what_en:'Oats, lot 7: +600 lb',what_es:'Oats, lote 7: +600 lb',details:[],reason_en:'Physical count',reason_es:'Conteo físico',reason_code:'physical_count',
 note:'<img src=x onerror=alert(1)>',highlighted:true,why:[{code:'OVER_500_LB',en:'over 500 lb',es:'más de 500 lb'}],receipt_number:'ADJ-1',voided:false,...extra}]});

function page({search='',person=true}={}){
 const pending=[],events={},urls=[];
 const element=tag=>({tag,children:[],dataset:{},hidden:false,append(n){this.children.push(n);},replaceChildren(){this.children=[];}});
 const content=element('div'),notice=element('div');
 const ui={lang:'en',bind(){},t:(en,es)=>Object.assign(new String(ui.lang==='es'?es:en),{en,es}),
  el(tag,text,parent){const n=element(tag);if(text!==undefined)n.textContent=String(text);if(parent)parent.append(n);return n;},
  codeText:value=>value,exceptionLabel:(kind,lang)=>lang+':'+kind,errorText:result=>result.detail.message,transportText:()=>null,
  session:{token:person?'person-selected':''},ready:Promise.resolve(true),request:url=>new Promise((resolve,reject)=>pending.push({url,resolve,reject}))};
 vm.runInNewContext(read('weekly.js'),{FLLedger:ui,URLSearchParams,encodeURIComponent,Date,Promise,location:{search},history:{replaceState:(a,b,url)=>urls.push(url)},
  document:{getElementById:id=>id==='content'?content:notice},window:{addEventListener:(name,fn)=>{events[name]=fn;}}});
 const all=(node=content)=>[node,...node.children.flatMap(c=>all(c))];
 return {pending,events,urls,ui,all,text:()=>all().map(n=>n.textContent||'').join('\n'),byId:id=>all().find(n=>n.id===id)};
}

test('the menu link shows only while Michael is chosen',()=>{
 const node={hidden:true},doc={querySelectorAll:()=>[node]};
 for(const [person,hidden] of [[{id:'Michael'},false],[{id:'Luz'},true],[{id:'Arturo'},true],[{id:'Miriam'},true],[null,true]]){link.paint(doc,person);assert.equal(node.hidden,hidden);}
 const index=read('index.html');
 assert.match(index,/<div data-fl-michael-only hidden><a data-fl-write-ui href="weekly\.html"/);
 assert.match(index,/<script src="weekly-link\.js\?v=\d+"/);
});

test('the page is bilingual, read-only and never builds HTML from saved text',()=>{
 const html=read('weekly.html'),source=read('weekly.js');
 assert.match(html,/<h1 data-en="Week" data-es="Semana">/);
 assert.doesNotMatch(source,/innerHTML|insertAdjacentHTML/);
 assert.equal((source.match(/ui\.request\(/g)||[]).length,1);
 assert.match(source,/ui\.request\('\/reports\/weekly'\+\(week\?'\?week='\+week:''\)\)/,'one GET, no body, nothing sent');
});

test('a line shows who, what, the typed reason and why it is highlighted, in both languages',async()=>{
 const p=page();await settle();p.pending[0].resolve(ANSWER());await settle();
 assert.equal(p.pending[0].url,'/reports/weekly');
 for(const words of ['Arturo','Correction','Oats, lot 7: +600 lb','Reason: Physical count: <img src=x onerror=alert(1)>','Highlighted: over 500 lb','Receipt ADJ-1','Review items open right now: 15, past their date: 12.'])assert.ok(p.text().includes(words),words);
 assert.equal(p.all().find(n=>n.tag==='article').className,'week-row highlighted');
 assert.equal(p.all().find(n=>n.textContent==='Receipt ADJ-1').href,'receipt.html?number=ADJ-1');
 p.ui.lang='es';p.events['ledger-language']();
 for(const words of ['Corrección','Motivo: Conteo físico','Resaltado: más de 500 lb','Recibo ADJ-1','← Semana anterior'])assert.ok(p.text().includes(words),words);
 assert.equal(p.pending.length,1,'a language change asks for nothing');
});

test('the weeks step back and forward, and a wrong address falls back to this week',async()=>{
 const p=page({search:'?week=2026-12-07'});await settle();assert.equal(p.pending[0].url,'/reports/weekly?week=2026-12-07');
 p.pending[0].resolve(ANSWER());await settle();
 p.byId('week-previous').onclick();assert.equal(p.pending[1].url,'/reports/weekly?week=2026-11-30');assert.deepEqual(p.urls,['?week=2026-11-30']);
 assert.ok(!p.text().includes('Arturo'),'the old week is gone while the next one loads');
 const last=ANSWER('2026-12-14');last.week.next=null;p.pending[1].resolve(last);await settle();
 assert.equal(p.byId('week-next').disabled,true);
 const bad=page({search:'?week=%22%3E%3Cb%3E'});await settle();assert.equal(bad.pending[0].url,'/reports/weekly');
});

test('another name sees the refusal and never the list that was open or still on its way',async()=>{
 const p=page();await settle();
 p.events['ledger-signout']();p.events['ledger-auth']();            // Luz was chosen while Michael's list was loading
 p.pending[0].resolve(ANSWER());await settle();assert.ok(!p.text().includes('Arturo'));
 p.pending[1].reject(Object.assign(Error('x'),{status:403,result:{detail:{error_code:'OWNER_ONLY',message:'Only Michael can open the weekly view.',message_es:'Solo Michael puede abrir la vista semanal.'}}}));await settle();
 assert.ok(p.text().includes('Only Michael can open the weekly view.'));
 p.events['ledger-auth']();p.pending[2].resolve(ANSWER());await settle();assert.ok(p.text().includes('Arturo'));
 p.events['ledger-signout']();assert.ok(!p.text().includes('Arturo'),'cleared at once');
});

test('nothing is asked before a name is chosen',async()=>{const p=page({person:false});await settle();assert.equal(p.pending.length,0);});

test('order changes have their own names in both languages',async()=>{
 for(const [kind,en,es] of [['order_quantity_corrected','Quantity corrected after shipping','Cantidad corregida después del envío'],['order_changed','Order changed','Pedido cambiado'],['reopen_order','Order reopened','Pedido reabierto']]){
  const p=page();await settle();p.pending[0].resolve(ANSWER('2026-12-07',{kind,reason_en:null,reason_es:null,reason_code:null,note:'Typed words',highlighted:false,why:[],details:[{en:'Granola: 50 lb → 75 lb ordered',es:'Granola: 50 lb → 75 lb pedidas'}]}));await settle();
  for(const words of [en,'Granola: 50 lb → 75 lb ordered','Reason: Typed words'])assert.ok(p.text().includes(words),words);
  p.ui.lang='es';p.events['ledger-language']();for(const words of [es,'Motivo: Typed words'])assert.ok(p.text().includes(words),words);
 }
});

test('a shipped order correction explains its highlight in either language',async()=>{
  const p=page();await settle();
  p.pending[0].resolve(ANSWER('2026-12-07',{kind:'order_quantity_corrected',why:[{code:'AFTER_SHIPPING',
    en:'Ordered quantity corrected after shipping',es:'Cantidad pedida corregida después del envío'}]}));await settle();
  assert.match(p.text(),/Highlighted: Ordered quantity corrected after shipping/);
  p.ui.lang='es';p.events['ledger-language']();
  assert.match(p.text(),/Resaltado: Cantidad pedida corregida después del envío/);
});
