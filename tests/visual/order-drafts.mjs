import assert from 'node:assert/strict';

// Called inside the isolated order-page runner, after migration 121. No external mail.
export async function checkOrderDrafts(page, base) {
  await page.setViewportSize({width:390, height:844});
  const button = name => page.getByRole('button', {name, exact:true});
  const choose = async (field, text) => {
    const box = page.locator('[data-picker="'+field+'"]');
    await box.locator('input').fill(text);
    await box.locator('.picker-options button').first().click();
  };
  await page.goto(base + '/dashboard/office.html?action=create_order');
  await button('Save as draft').or(button('Luz')).first().waitFor();
  if (await button('Luz').isVisible()) await button('Luz').click();
  await page.locator('[name=source_note]').fill('Sample telephone request');
  await page.locator('[data-picker=customer] input').fill('River (unmatched)');
  const alert=page.locator('#fl-save-alert [role=alert]');
  for(const name of ['quantity','unit_price']){
    const field=page.locator('[name='+name+']');
    await field.click();
    await page.keyboard.type('61,50');
    await alert.waitFor();
    assert.equal(await field.inputValue(),'61,50');
    await page.keyboard.press('Escape');
    await button('Save as draft').click();
    await alert.waitFor();
    assert.match(await alert.textContent(),/point for decimals/);
    await field.fill('');
  }
  // A failed save keeps the same unsent details in the form.
  await page.route('**/order-drafts', r=>r.request().method()==='POST'?r.abort():r.fallback(), {times:1});
  await button('Save as draft').click();
  await alert.waitFor();
  assert.ok(await alert.evaluate(e=>e.getBoundingClientRect().top>=0 && e.getBoundingClientRect().bottom<=innerHeight));
  assert.equal(await page.locator('[name=source_note]').inputValue(),'Sample telephone request');
  await page.keyboard.press('Escape');
  await button('Save as draft').click();
  await page.getByText(/Saved draft · Missing/).waitFor();
  await page.reload();
  await button('Needs details').click();
  await button('Open draft').click();
  await page.getByText(/Saved draft · Missing/).waitFor();
  assert.equal(await page.locator('[name=source_note]').inputValue(), 'Sample telephone request');
  assert.equal(await page.locator('[data-picker=customer] input').inputValue(), 'River (unmatched)');
  await choose('customer', 'Person Browser Customer');
  await choose('product', 'Person Browser Cases');
  await page.locator('[name=quantity]').fill('9');
  await page.locator('[name=customer_po]').fill('Sample-900');
  await page.locator('[name=requested_ship_date]').fill('2027-09-15');
  await button('Prepare draft').click();
  await button('Record').waitFor();
  for (const box of await page.locator('#resolution input[type=checkbox]').all()) await box.check();
  const recorded = page.waitForResponse(r => r.url().endsWith('/commit'));
  await button('Record').click();
  const order = await (await recorded).json();
  assert.ok(order.order_id);
  await page.goto(base + '/dashboard/index.html?searchRecord=' + encodeURIComponent(JSON.stringify({type:'order',id:order.order_id})));
  await page.locator('#order-detail-view a[href^="order-confirmation.html?order="]').click();
  await button('Send confirmation').waitFor();
  assert.equal(await button('Send confirmation').isDisabled(), true);
  assert.match(await page.locator('main').innerText(), /Person Browser Cases/);
  await page.locator('#language').click();
  assert.equal(await button('Enviar confirmación').isDisabled(), true);
  assert.match(await page.locator('main').innerText(), /Date wanted: 2027-09-15/);
  assert.equal(await page.evaluate(() => document.body.scrollWidth <= innerWidth + 1), true);
}
