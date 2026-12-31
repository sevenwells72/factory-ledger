module.exports=({test,assert,visit})=>{
  test("Arturo’s Recorded today links reload the linked day by entry date after a different Activity filter",async t=>{
    const {page}=await visit(t,'/?layout=new&section=activity&day=2025-01-02&mode=event',{person:'Arturo',phone:true});
    await page.waitForSelector('#refresh-btn:not(.loading)',{state:'attached'});
    const date=page.locator('#daily-entries-date');
    const mode=page.locator('#daily-entries-mode');
    assert.equal(await date.inputValue(),'2025-01-02');
    assert.equal(await mode.inputValue(),'event');
    const loads=[];
    await page.route('**/activity/daily-entries?**',route=>{
      if(route.request().method()!=='GET')return route.fallback();
      const query=new URL(route.request().url()).searchParams;
      loads.push([query.get('date'),query.get('date_mode')]);
      return route.fulfill({json:{entries:[{transaction_id:1,type:'pack',created_date:query.get('date'),
        lines:[{product_name:'Sample entry '+loads.length,quantity_lb:1}]}]},headers:{'Access-Control-Allow-Origin':'*'}});
    });
    // An individual row and View all must both reload, even for a repeat visit.
    const links=page.locator('#floor-today a');
    for(const [index,link] of [links.first(),links.filter({hasText:'View all entries'})].entries()){
      await page.locator('#fl-tabbar a').first().click();
      const day=new URL(await link.getAttribute('href'),page.url()).searchParams.get('day');
      assert.match(day,/^\d{4}-\d{2}-\d{2}$/);
      await link.click();
      await page.waitForSelector('#tab-activity.active');
      assert.equal(await date.inputValue(),day);
      assert.equal(await mode.inputValue(),'entered');
      assert.equal(await page.locator('.daily-entries-toolbar [aria-pressed=true]').getAttribute('data-value'),'entered');
      const route=new URL(page.url()).searchParams;
      assert.equal(route.get('day'),day);
      assert.equal(route.get('mode'),'entered');
      await page.locator('#daily-entries-table').getByText('Sample entry '+(index+1)).waitFor();
      assert.deepEqual(loads.at(-1),[day,'entered']);
    }
    assert.equal(loads.length,2);
  });
};
