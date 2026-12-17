const test=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const fs=require('node:fs');
const code=fs.readFileSync(require.resolve('../dashboard/supplier-joins.js'),'utf8');

test('empty choices, server preview, owner instruction and clearing the page on sign-out',async()=>{
  const events={}, calls=[];
  const el=(tag,text,parent)=>{
    const value={tag,text,children:[],value:'',replaceChildren(){this.children=[];}};
    parent?.children.push(value);return value;
  };
  const root=el('div');
  const ui={bind(){},session:{token:true},ready:Promise.resolve(true),t:en=>en,el,notice(){},
    async request(path,payload){
      calls.push([path,payload]);
      if(path.endsWith('/preview'))return {keep:{name:'Sample A'},duplicate:{name:'Sample B'},counts:{lots:3},
        product_names:[],search_names:['Sample B'],preview:'sample'};
      if(payload)return {id:2};
      return {suppliers:[{id:10,name:'Sample A'},{id:20,name:'Sample B'}],joins:[]};
    }};
  vm.runInNewContext(code,{FLLedger:ui,document:{getElementById:()=>root},window:{addEventListener:(key,fn)=>events[key]=fn}});
  const tick=()=>new Promise(r=>setImmediate(r));
  const all=(tag,item=root)=>[...(item.tag===tag?[item]:[]),...item.children.flatMap(n=>all(tag,n))];
  const submit=()=>all('form')[0].onsubmit({preventDefault(){}});
  await tick();
  const [a,b]=all('select');
  assert.equal(a.value+b.value,'');a.value='10';b.value='20';submit();await tick();
  assert.equal(calls[1][0],'/supplier-joins/preview');
  assert.ok(all('li').some(n=>n.text==='Lots · 3'));
  await submit();assert.equal(calls.length,2);
  const who=all('select')[0];who.value='assistant';who.onchange();
  const [reason,words]=all('textarea');assert.equal(words.required,true);
  words.value='Join two samples';reason.value='Checked sample paperwork';await submit();
  assert.equal(calls[2][0],'/supplier-joins/confirm');
  assert.equal(calls[2][1].go_ahead_words,words.value);
  assert.equal(calls[2][1].preview,'sample');
  events['ledger-signout']();await tick();assert.equal(root.children.length,0);
});
