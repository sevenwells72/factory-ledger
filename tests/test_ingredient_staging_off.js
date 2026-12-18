const test = require('node:test');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const fs = require('node:fs');
const vm = require('node:vm');

async function panelFor(script, name, response, error=false) {
  const context = {window:{}};
  vm.runInNewContext(fs.readFileSync(script,'utf8'), context);
  const parent = {children:[]};
  context.window[name]({
    t:en=>en,
    el(tag,text,parent){
      const node = {tag,children:[],setAttribute(){}};
      parent.children.push(node);
      return node;
    },
    async request(){if(error)throw Error('unavailable');return response;}
  },parent,()=>{});
  await new Promise(resolve=>setImmediate(resolve));
  return parent.children[0];
}

test('staging panel requires explicit record permission from the API', async () => {
  for (const response of [{available:false}, {available:true}, {available:true,can_stage:false}, {available:true,can_stage:true}]) {
    const panel = await panelFor('dashboard/ingredient-staging.js','ingredientStaging',response);
    assert.equal(panel.hidden, !(response.available && response.can_stage===true));
  }
});

test('both staging panels hide without their database changes or on read failure', async () => {
  for (const [script,name] of [['ingredient-staging','ingredientStaging'],['coconut-containers','coconutContainers']]) {
    for (const error of [false,true]) {
      const panel = await panelFor('dashboard/'+script+'.js',name,{available:false},error);
      assert.equal(panel.hidden,true);
    }
  }
});

test('ingredient-staging is visible only when active and recording is permitted', async () => {
  const browser = await chromium.launch({channel:process.env.PLAYWRIGHT_CHANNEL || 'chrome'});
  try {
    const page = await browser.newPage({viewport:{width:390,height:844}});
    await page.setContent('<main><button>Record</button></main>');
    await page.addScriptTag({path:'dashboard/ingredient-staging.js'});
    for (const mode of ['off','error','denied','unknown','on']) {
      await page.evaluate(mode=>{
        document.querySelector('details')?.remove();
        window.ingredientStaging({
          t: en=>en,
          el(tag,text,parent){
            const node=document.createElement(tag);
            node.textContent=text||'';
            parent.append(node);
            return node;
          },
          async request(path){
            if(path!=='/ingredient-staging?availability_only=1'||mode==='error')throw Error('unavailable');
            return {available:!['off'].includes(mode), ...(mode==='unknown'?{}:{can_stage:mode==='on'})};
          }
        },document.querySelector('main'),()=>{});
      },mode);
      assert.equal(await page.locator('summary').isVisible(),mode==='on');
      assert.equal(await page.locator('button').isEnabled(),true);
    }
  } finally { await browser.close(); }
});
