const test = require('node:test');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');

test('coconut-containers stays hidden before activation and on a failed check', async () => {
  const browser = await chromium.launch({channel:process.env.PLAYWRIGHT_CHANNEL || 'chrome'});
  try {
    const page = await browser.newPage({viewport:{width:390,height:844}});
    await page.setContent('<main><button>Record</button></main>');
    await page.addScriptTag({path:'dashboard/coconut-containers.js'});
    for (const mode of ['off','error','on']) {
      await page.evaluate(mode=>{
        document.querySelector('details')?.remove();
        window.coconutContainers({
          t: en=>en,
          el(tag,text,parent){
            const node=document.createElement(tag);
            node.textContent=text||'';
            parent.append(node);
            return node;
          },
          async request(path){
            if(path!=='/coconut-containers?availability_only=1'||mode==='error')throw Error('unavailable');
            return {available:mode==='on'};
          }
        },document.querySelector('main'),()=>{});
      },mode);
      assert.equal(await page.locator('summary').isVisible(),mode==='on');
      assert.equal(await page.locator('button').isEnabled(),true);
    }
  } finally { await browser.close(); }
});
