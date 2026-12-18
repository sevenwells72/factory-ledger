const test = require('node:test');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');

test('office saves optional bag counts and arrival opens only that container', async () => {
  const browser = await chromium.launch({channel:process.env.PLAYWRIGHT_CHANNEL||'chrome'});
  try {
    const page = await browser.newPage({viewport:{width:390,height:844}});
    await page.route('http://localhost/**',r=>r.fulfill({contentType:'text/html',body:'<main></main>'}));
    await page.goto('http://localhost/');
    await page.addScriptTag({path:'dashboard/coconut-containers.js'});
    await page.evaluate(()=>{
      const root=document.querySelector('main');
      const ui={
        t:en=>en,
        el(tag,text,parent){
          const node=document.createElement(tag);
          if(text!==undefined)node.textContent=text;
          parent.append(node);
          return node;
        },
        async request(path,body){
          if(body){window.saved=body;return {id:4};}
          return {available:true,edit:!window.floor,orders:[{id:2,supplier:'Supplier',product:'Coconut',expected_qty:50}],
            pending:window.saved?[{...saved,id:4,product:'Coconut'}]:[]};
        }
      };
      window.switchToFloor=()=>{
        root.replaceChildren();
        window.floor=true;
        window.coconutContainers(ui,root,path=>{window.path=path;});
      };
      window.coconutContainers(ui,root);
    });
    await page.getByText('Coconut containers').click();
    await page.locator('select').selectOption('2');
    await page.getByLabel('Container or BOL reference').fill('C123');
    await page.getByLabel('Container total (lb)').fill('50');
    await page.getByLabel('Supplier lot number').fill('009');
    await page.getByLabel('Bags if listed').fill('2');
    await page.getByText('Add supplier lot').click();
    await page.getByLabel('Supplier lot number').last().fill('B');
    await page.getByText('Save paperwork').click();
    await page.getByText('Saved. Stock changes at arrival.').waitFor();
    assert.deepEqual(await page.evaluate(()=>saved.labels),[{code:'009',bags:2},{code:'B',bags:null}]);
    await page.evaluate(()=>switchToFloor());
    await page.getByText('Coconut containers').click();
    await page.getByText('Review arrival').click();
    assert.equal(await page.evaluate(()=>window.path),'/coconut-containers/4/prepare');
  } finally {await browser.close();}
});
