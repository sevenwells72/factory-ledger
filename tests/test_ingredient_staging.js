const test = require('node:test');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');

test('staging requires a coconut label and submits only weekly differences', async () => {
  const browser = await chromium.launch({channel:process.env.PLAYWRIGHT_CHANNEL || 'chrome'});
  try {
    const page = await browser.newPage({viewport:{width:390,height:844}});
    await page.route('http://localhost/**', r=>r.fulfill({contentType:'text/html',body:'<main></main>'}));
    await page.goto('http://localhost/');
    await page.addScriptTag({path:'dashboard/ingredient-staging.js'});
    await page.evaluate(()=>{
      window.posts=[];
      window.ingredientStaging({
        el(tag,text,parent){
          const el=document.createElement(tag);
          if(text!==undefined)el.textContent=text;
          parent.append(el);
          return el;
        },
        t:en=>en,
        async request(path,body){
          if(body){posts.push({path,body});return {id:posts.length,over_book_lb:3,bag_warning:'excess'};}
          return {available:true,can_stage:true,bag_checks:true,labels:true,counting:true,snapshot:'shown',differences:[{name:'Oats',lot_code:'YY',transaction_id:12,difference_lb:4}],lots:[
            {name:'Coconut',id:5,lot_code:'CO',staged_lb:18,book_lb:25,coconut:true,labels:{A:10,B:8}},
            {name:'Oats',id:6,lot_code:'YY',staged_lb:7,book_lb:80,oats_section:'Yoshon'}
          ]};
        }
      },document.querySelector('main'),()=>{});
    });
    await page.getByText('Ingredient staging',{exact:true}).click();
    await page.getByText('4 lb used beyond staging',{exact:false}).waitFor();
    await page.getByRole('searchbox').fill('coco');
    assert.equal(await page.locator('select').first().locator('option').count(),2);
    await page.locator('select').first().selectOption('5');
    await page.getByLabel('Pounds',{exact:true}).fill('10');
    await page.getByText('Record movement').click();
    assert.equal(await page.evaluate(()=>posts.length),0);
    await page.getByLabel('Coconut supplier lot on bag').fill('00-ABC');
    await page.getByLabel('Bags moved (if known)').fill('3');
    await page.getByText('Record movement').click();
    await page.getByText('Saved movement #1').waitFor();
    await page.getByText('3 lb over book stock. Flagged for review.').waitFor();
    assert.equal(await page.evaluate(()=>posts[0].body.bag_label),'00-ABC');
    assert.equal(await page.evaluate(()=>posts[0].body.bags),3);
    await page.getByText('More bags than arrived. Saved for Arturo to check.').waitFor();
    await page.getByText('Weekly count',{exact:true}).click();
    const second = page.locator('fieldset').filter({hasText:'· B ·'});
    await second.getByLabel('Actual lb').fill('0');
    await second.getByLabel('Reason for difference').fill('Empty bag');
    await page.getByText('Save weekly count').click();
    await page.getByText('Saved count #2').waitFor();
    const count=await page.evaluate(()=>posts[1].body);
    assert.equal(count.snapshot,'shown');
    assert.deepEqual(count.differences,[{lot_id:5,bag_label:'B',counted_lb:'0',reason:'Empty bag'}]);
  } finally {await browser.close();}
});
