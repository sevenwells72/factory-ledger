/* The pick sheet (card B53): what Arturo prints for one order and tapes to the pallet.
   Order name, products and quantities still to ship. No prices and no notes (a note may hold a price).
   The pallet numbers are filled in by hand, so one sheet is printed for each pallet. Read only. */
(() => {
  'use strict';
  const number = value => new Intl.NumberFormat('en-US', { maximumFractionDigits: 4 }).format(value);
  const LEFT = 0.0001; // FL's own limit: anything above it is still owed (main.py BALANCE_EPSILON).
  const PAGE_ROWS = 7;   // fits a letter page even when every product name takes two lines
  const day = iso => new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' }).format(new Date(iso + 'T12:00:00Z'));

  // "Customer, Dec 18, order 412": the order's name, as the orders list says it.
  function orderName(order) {
    return [order.customer || 'Customer not recorded', order.requested_ship_date ? day(order.requested_ship_date) : 'no date wanted', 'order ' + order.order_id].join(', ');
  }

  // Whole cases, and the loose pounds that do not fill one. Without a case size: pounds only.
  function cases(pounds, caseSize) {
    if (!(caseSize > 0)) return '';
    let whole = Math.floor(pounds / caseSize + 1e-9);
    const rest = Math.round((pounds - whole * caseSize) * 10000) / 10000;
    if (rest <= LEFT) return number(whole);
    return whole ? `${number(whole)} + ${number(rest)} lb` : `${number(rest)} lb`;
  }

  // What is still to ship: cancelled lines, service lines and lines already shipped in full stay off.
  function rows(order) {
    return (order.lines || []).filter(line => line.line_status !== 'cancelled' && !line.is_service && !line.is_non_weight && line.unit !== 'each').map(line => {
      const ready = line.readiness || {};
      const ordered = Number(ready.ordered_lb ?? line.quantity_lb ?? 0);
      const shipped = Number(ready.shipped_effective_lb ?? line.shipped_effective_lb ?? 0);
      const pounds = Math.max(0, Number(ready.remaining_lb ?? line.remaining_effective_lb ?? ordered - shipped));
      return { product: line.product || line.product_name || line.name || 'Product not recorded', pounds, shipped, cases: cases(pounds, Number(line.case_size_lb)) };
    }).filter(line => line.pounds > LEFT);
  }

  const CSS = `@page{margin:12mm}*{box-sizing:border-box}body{margin:0;padding:8mm;font:16pt/1.35 system-ui,sans-serif;color:#000;background:#fff}
h1{font-size:30pt;line-height:1.15;margin:0 0 2mm;overflow-wrap:anywhere}.kind,.number,.note{margin:0 0 2mm;font-size:13pt}
.pallet{font-size:30pt;font-weight:700;margin:6mm 0;padding:5mm;border:1mm solid #000}.blank{display:inline-block;min-width:26mm;border-bottom:.6mm solid #000}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:3mm 2mm;border-bottom:.3mm solid #000;vertical-align:top;overflow-wrap:anywhere}
.page+.page{break-before:page}th{font-size:12pt}td{font-size:18pt}.num{text-align:right;white-space:nowrap}tr{break-inside:avoid}
button{font:inherit;min-height:44px;padding:8px 16px;margin:0 0 6mm}@media print{body{padding:0}button{display:none}}`;

  function build(doc, order) {
    const node = (tag, text, parent, name) => {
      const element = doc.createElement(tag);
      if (text !== undefined) element.textContent = text;
      if (name) element.className = name;
      parent.append(element);
      return element;
    };
    const lines = rows(order), body = doc.body;
    doc.title = 'Pick sheet ' + (order.order_number || order.order_id);
    doc.documentElement.lang = 'en';
    node('style', CSS, doc.head);
    body.replaceChildren();
    const print = node('button', 'Print / Imprimir', body);
    print.type = 'button';
    print.addEventListener('click', () => doc.defaultView.print());
    // A long order becomes several pages, each with the order's name and the pallet numbers.
    // (Browsers do not repeat a table heading this tall, so the pages are made here.)
    const pages = Math.max(1, Math.ceil(lines.length / PAGE_ROWS));
    for (let index = 0; index < pages; index++) {
      const page = node('section', undefined, body, 'page');
      node('p', 'Pick sheet / Hoja de surtido' + (pages > 1 ? ` · page / página ${index + 1} of / de ${pages}` : ''), page, 'kind');
      node('h1', orderName(order), page);
      node('p', order.order_number || '', page, 'number');
      const pallet = node('p', undefined, page, 'pallet');
      node('span', 'Pallet / Tarima ', pallet);
      node('span', '\u00a0', pallet, 'blank');
      node('span', ' of / de ', pallet);
      node('span', '\u00a0', pallet, 'blank');
      const table = node('table', undefined, page), head = node('tr', undefined, node('thead', undefined, table));
      node('th', 'Product / Producto', head);
      node('th', 'Cases / Cajas', head, 'num');
      node('th', 'Pounds / Libras', head, 'num');
      const rowsBody = node('tbody', undefined, table);
      for (const line of lines.slice(index * PAGE_ROWS, (index + 1) * PAGE_ROWS)) {
        const row = node('tr', undefined, rowsBody);
        node('td', line.product, row);
        node('td', line.cases, row, 'num');
        node('td', number(line.pounds), row, 'num');
      }
    }
    if ((order.lines || []).some(line => line.line_status !== 'cancelled' && Number((line.readiness || {}).shipped_effective_lb ?? line.shipped_effective_lb ?? 0) > 0 && !line.is_service)) {
      node('p', 'Part of this order already shipped. This sheet shows only what is left. / Una parte ya se envió. Esta hoja muestra solo lo que falta.', body, 'note');
    }
  }

  window.FLPickSheet = { build, rows, cases, orderName };
})();
