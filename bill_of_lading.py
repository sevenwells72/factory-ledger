"""The CNS bill of lading and the record of printed papers (migration 133; card B29).

Owner's decision of 2026-12-17: the bill of lading shows the customer and ship-to address, CNS as
shipper, the order number and the customer's purchase order number, the date, one line per pallet
(product, case count, date on the label), totals of pallets and cases, total weight per product and
in all, the carrier's name typed at printing, signature lines for the driver and CNS, the print time
and the version. No lot numbers: lots stay on the packing list. No prices.

* `POST /sales/orders/{order_id}/bill-of-lading` (body: `carrier`, `client_request_id`) records one
  row in `order_paper_prints` and answers with the PDF. The PDF holds the bill twice: copy 1 for CNS,
  copy 2 for the driver.
  - It lists the pallet lines that are on the floor now (`pallet_entry.compare`, the same set the
    packing list prints as PALLETS): not lines that left with a shipment that stands, not removed lines.
    An order with no pallet on the floor has no bill.
  - Any named person who may open the packing slip may print it; a shared key is refused, because the
    record says who printed.
  - The same click sent twice (same `client_request_id`) is one row and the same version. If the order
    or the pallets changed in between, the second answer is refused: that paper would not be the one
    on record.
  - The print lock of card B65 (`ready_short.print_locked`) refuses it exactly as it refuses the slip,
    and a cancelled order is refused as the slip refuses it. The order row is held, shared, from the
    check to the last read (`ready_short.hold_for_print`), so the check, the record and the printed
    numbers are one state of the order.
* The packing slip (`main.py::def generate_packing_slip`) asks `record_slip` for a print record when a
  named person opens the slip of an open order. A signed link and a key without a person leave no
  record and print as before. The record is written in a savepoint: if it cannot be written, the slip
  still prints, with the footer of before. A repeated open by the same person within two minutes of an
  order that did not change reuses the record (browsers fetch a PDF more than once).
* `order_fingerprint` is a short mark of what the paper showed: the order's lines and quantities, the
  customer, the ship-to address and purchase order number, what left with shipments, and the pallet
  lines on the floor. `pallet_version` is the pallet comparison of that moment (`pallet_entry._version`).
  A later reader (card B69) compares both with the order of that later moment to tell whether the
  order changed after printing. Nothing here blocks Ship or asks for a reprint: that is card B69.

Off until the markers of 125 (pallet entry) and 133 both exist. While off: no bill, no record, and the
packing slip is exactly as it was.
"""
import hashlib
import io
import json
import logging
from datetime import timedelta
from decimal import Decimal
from typing import Optional
from uuid import uuid4
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from fastapi import Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

import order_notices
import packing_list
import pallet_entry
import purchase_requests
import ready_short

logger = logging.getLogger(__name__)

MARKER = '133_shipping_papers'
PLANT_TIMEZONE = ZoneInfo('America/New_York')
BILL, SLIP = 'bill_of_lading', 'packing_slip'
COPIES = ('CNS', 'Driver')                      # copy 1 of 2 stays with CNS, copy 2 of 2 goes with the driver
SLIP_REPEAT = timedelta(minutes=2)              # the same person opening the same unchanged slip again: one record
CARRIER_MAX = 80
NO_PO = 'Not given'

ROUTE = ('POST', '/sales/orders/{order_id}/bill-of-lading')

HEADER_SQL = '''SELECT so.id, so.order_number, so.status, so.state, so.customer_po,
        c.name AS customer_name, c.address AS customer_address
    FROM sales_orders so JOIN customers c ON c.id = so.customer_id WHERE so.id = %s'''
LINES_SQL = '''SELECT sol.id, sol.product_id, p.name, sol.quantity_lb, sol.ordered_quantity, sol.ordered_unit,
        sol.ordered_case_weight_lb
    FROM sales_order_lines sol JOIN products p ON p.id = sol.product_id
    WHERE sol.sales_order_id = %s AND sol.line_status != 'cancelled' ORDER BY sol.id'''


def active(cur):
    cur.execute('SELECT count(*) AS n FROM migration_markers WHERE name IN (%s,%s)', (pallet_entry.MARKER, MARKER))
    return cur.fetchone()['n'] == 2


def _text(value):
    return None if value is None else pallet_entry._num(value) if isinstance(value, (Decimal, int, float)) else str(value)


def state_of(cur, order_id, header=None, compared=None):
    """(fingerprint, pallet version, pallet lines on the floor) of the order at this moment.

    The fingerprint covers what the papers show; the pallet version is None for an order with no
    pallet on the floor."""
    if header is None:
        cur.execute(HEADER_SQL, (order_id,))
        header = cur.fetchone()
    _rows, current, _removed, status, snapshot, _left = compared or pallet_entry.compare(cur, order_id)
    cur.execute(LINES_SQL, (order_id,))
    lines = [[_text(v) for v in line.values()] for line in cur.fetchall()]
    cur.execute(packing_list.SHIPPED_SQL, (order_id,))
    shipped = [[r['product_id'], _text(r['lb'])] for r in cur.fetchall()]
    shown = {'order': [header['order_number'], header['customer_name'], header['customer_address'], header['customer_po']],
             'lines': lines, 'shipped': shipped,
             'pallets': [[e['id'], e['pallet_number'], e['product_id'], e['product'], e['unit'], _text(e['each_lb']),
                          _text(e['on_floor_lb']), e['label_date'].isoformat() if e['label_date'] else None]
                         for e in sorted(current, key=lambda e: e['id'])]}
    fingerprint = hashlib.sha256(json.dumps(shown, sort_keys=True).encode()).hexdigest()[:20]
    return fingerprint, (pallet_entry._version(snapshot) if status != 'none' else None), current


def _printed(row):
    """The footer words of a print record: when (plant time), who and which version."""
    at = row['printed_at'].astimezone(PLANT_TIMEZONE)
    return f"Printed {at.strftime('%Y-%m-%d %I:%M %p ET')} by {row['printed_by']} · version {row['version']}"


def _row(cur, where, params):
    cur.execute(f'''SELECT r.id, r.sales_order_id, r.document, r.version, r.pallet_version, r.order_fingerprint, r.carrier, r.copies,
                           r.printed_at, r.printed_by_actor_id, {pallet_entry._name('a')} AS printed_by
                    FROM order_paper_prints r JOIN actors a ON a.id = r.printed_by_actor_id WHERE {where}''', params)
    return cur.fetchone()


def _record(api, cur, request, order_id, document, actor_id, fingerprint, pallet_version, carrier, copies, request_id, audit=True):
    """One new row, with the next version of this document for this order. Prints of one order take
    their turn here (a lock only prints take), so two at the same moment get two versions."""
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('order_paper_prints'), %s)", (order_id,))
    cur.execute('''INSERT INTO order_paper_prints(sales_order_id, document, version, pallet_version, order_fingerprint, carrier, copies,
                                                  printed_by_actor_id, client_request_id)
                   SELECT %s, %s, COALESCE(MAX(version), 0) + 1, %s, %s, %s, %s, %s, %s FROM order_paper_prints
                   WHERE sales_order_id = %s AND document = %s
                   ON CONFLICT (client_request_id) DO NOTHING RETURNING id''',
                (order_id, document, pallet_version, fingerprint, carrier, copies, actor_id, request_id, order_id, document))
    saved = cur.fetchone()
    if not saved:
        return None
    if audit:
        api._record_actor_write(cur, request, 'order_paper_prints', saved['id'])
    return _row(cur, 'r.id = %s', (saved['id'],))


def record_slip(api, cur, request, order_id, order_state):
    """For the packing slip: the footer words of its print record, or None when the slip prints as before.

    Only for a named person opening the slip of an open order while 133 is on; never for a signed
    link. In a savepoint: a record that cannot be written never stops the slip."""
    signed_link = 'sig' in request.query_params or 'receipt' in request.query_params
    actor = api.request_actor(request)
    if signed_link or actor is None or order_state != 'open':
        return None

    def work():
        if not active(cur):
            return None
        fingerprint, pallet_version, _ = state_of(cur, order_id)
        last = _row(cur, 'r.sales_order_id = %s AND r.document = %s ORDER BY r.version DESC LIMIT 1', (order_id, SLIP))
        cur.execute('SELECT clock_timestamp() AS now')
        if (last and last['printed_by_actor_id'] == actor['id'] and last['order_fingerprint'] == fingerprint
                and last['pallet_version'] == pallet_version and cur.fetchone()['now'] - last['printed_at'] < SLIP_REPEAT):
            return _printed(last)                # the same paper opened again: the record of a moment ago
        # The slip is opened with a GET, and actor_write_audit takes no GET (its method check, migration 056):
        # the print row itself names the person, so no audit row is written for a slip.
        row = _record(api, cur, request, order_id, SLIP, actor['id'], fingerprint, pallet_version, None, 1, f'slip-{uuid4().hex}', audit=False)
        return _printed(row) if row else None
    return order_notices._safely(cur, f'print record of the packing slip, order {order_id}', work)


def printed_papers(cur, order_id):
    """The papers printed for an order, the newest first."""
    cur.execute(f'''SELECT r.document, r.version, r.carrier, r.copies, r.printed_at, {pallet_entry._name('a')} AS printed_by
                    FROM order_paper_prints r JOIN actors a ON a.id = r.printed_by_actor_id
                    WHERE r.sales_order_id = %s ORDER BY r.printed_at DESC, r.id DESC LIMIT 50''', (order_id,))
    return [{'document': r['document'], 'version': r['version'], 'carrier': r['carrier'], 'copies': r['copies'],
             'printed_at': r['printed_at'].isoformat(), 'printed_by': r['printed_by']} for r in cur.fetchall()]


def for_order(cur, order_id):
    """What the order page needs: whether the bill of lading is on, whether the order has a pallet on the
    floor to list, and the papers printed so far. In a savepoint: a fault here never stops the order page."""
    off = {'bill_of_lading_available': False, 'bill_of_lading_pallets': False, 'papers_printed': []}

    def work():
        if not active(cur):
            return off
        current = pallet_entry.compare(cur, order_id)[1]
        return {'bill_of_lading_available': True, 'bill_of_lading_pallets': bool(current), 'papers_printed': printed_papers(cur, order_id)}
    return order_notices._safely(cur, f'printed papers of order {order_id}', work) or off


def for_page(cur):
    """What the Pallets page needs: whether the bill of lading is on."""
    return {'bill_of_lading_available': bool(order_notices._safely(cur, 'bill of lading switch', lambda: active(cur)))}


# ───────────────────────── what the bill shows ─────────────────────────

def _count(cases, loose_lb):
    parts = ([packing_list._count(cases, 'cases')] if cases else []) + ([packing_list._count(loose_lb, 'lb')] if loose_lb else [])
    return ' + '.join(parts) or '0'


def contents(header, current):
    """The bill as plain text ready to draw: the pallet lines, the totals and the weights. No lot, no price."""
    lines, products = [], {}
    for e in sorted(current, key=lambda e: (e['pallet_number'], e['id'])):
        in_cases = e['unit'] == 'cases'
        on_floor = e['on_floor_lb'] / e['each_lb']               # cases, or pounds for a product not in cases
        lines.append({'pallet_number': e['pallet_number'], 'product': e['product'],
                      'count': packing_list._count(on_floor, e['unit']),
                      'label_date': e['label_date'].isoformat() if e['label_date'] else packing_list.NO_DATE})
        p = products.setdefault(e['product_id'], {'product': e['product'], 'cases': Decimal(0), 'loose_lb': Decimal(0), 'lb': Decimal(0)})
        p['cases' if in_cases else 'loose_lb'] += on_floor
        p['lb'] += e['on_floor_lb']                              # cases times the case weight saved with the entry; pounds as entered
    weights = sorted(products.values(), key=lambda p: p['product'])
    address = (header['customer_address'] or 'Address on file').split('\n')
    return {'order_number': header['order_number'], 'customer_po': (header['customer_po'] or '').strip() or NO_PO,
            'customer': header['customer_name'] or '', 'address': address, 'lines': lines,
            'pallets': len({e['pallet_number'] for e in current}),
            'cases': pallet_entry._num(sum((p['cases'] for p in weights), Decimal(0))),
            'weights': [{'product': p['product'], 'count': _count(p['cases'], p['loose_lb']), 'lb': pallet_entry._num(p['lb'])} for p in weights],
            'total_lb': pallet_entry._num(sum((p['lb'] for p in weights), Decimal(0)))}


def pdf(bill, row):
    """The PDF: the bill twice (copy 1 of 2 for CNS, copy 2 of 2 for the driver), in the packing slip's style.
    Every page carries the print time, who printed, the version, the copy and "Page x of y" of its copy."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.pdfgen import canvas
    from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    dark_gray, med_gray, light_gray = HexColor('#333333'), HexColor('#666666'), HexColor('#999999')
    header_bg, white, row_alt = HexColor('#4a4a4a'), HexColor('#FFFFFF'), HexColor('#F5F5F5')
    normal = getSampleStyleSheet()['Normal']
    style = lambda name, **kw: ParagraphStyle(name, parent=normal, **kw)
    s_company = style('Company', fontSize=12, leading=14, textColor=dark_gray, fontName='Helvetica-Bold')
    s_detail = style('CompanyDetail', fontSize=8, leading=10, textColor=med_gray)
    s_title = style('BillTitle', fontSize=18, leading=22, textColor=dark_gray, fontName='Helvetica-Bold')
    s_copy = style('Copy', fontSize=10, leading=12, textColor=dark_gray, fontName='Helvetica-Bold', spaceAfter=6)
    s_label = style('Label', fontSize=7, leading=9, textColor=light_gray, fontName='Helvetica-Bold')
    s_info = style('InfoCell', fontSize=8, leading=10, textColor=dark_gray)
    s_head = style('TableHeader', fontSize=8, leading=10, textColor=white, fontName='Helvetica-Bold')
    s_cell = style('TableCell', fontSize=8, leading=10, textColor=dark_gray)
    s_bold = style('TableCellBold', fontSize=8, leading=10, textColor=dark_gray, fontName='Helvetica-Bold')
    s_section = style('SectionLabel', fontSize=10, leading=12, textColor=dark_gray, fontName='Helvetica-Bold', spaceBefore=12, spaceAfter=4)
    s_small = style('SmallGray', fontSize=7, leading=9, textColor=light_gray)
    s_sign = style('SigLine', fontSize=9, leading=12, textColor=dark_gray)
    para = lambda text, st=s_cell: Paragraph(escape(str(text)), st)
    printed_day = row['printed_at'].astimezone(PLANT_TIMEZONE).date().isoformat()
    footer = _printed(row)

    def table(data, widths, right_from, bold_last=False):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), header_bg),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 6), ('TOPPADDING', (0, 0), (-1, 0), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ('ALIGN', (right_from, 0), (-1, -1), 'RIGHT'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LINEBELOW', (0, -1), (-1, -1), 0.5, light_gray),
        ] + [('BACKGROUND', (0, i), (-1, i), row_alt) for i in range(2, len(data), 2)]
          + ([('LINEABOVE', (0, -1), (-1, -1), 0.5, dark_gray)] if bold_last else [])))
        return t

    def one_copy(number):
        out = [para(line, s_company if i == 0 else s_detail) for i, line in enumerate(packing_list.COMPANY[:4])]
        out += [Spacer(1, 0.2 * inch), para('BILL OF LADING', s_title), para(f'Copy {number} of {len(COPIES)}: {COPIES[number - 1]}', s_copy)]
        consignee = '<b>' + escape(bill['customer']) + '</b><br/>' + '<br/>'.join(escape(line) for line in bill['address'])
        shipper = '<b>' + escape(packing_list.COMPANY[0]) + '</b><br/>' + '<br/>'.join(escape(line) for line in packing_list.COMPANY[1:3])
        info = Table([[
            [para('SHIPPER', s_label), Paragraph(shipper, s_info)],
            [para('SHIP TO', s_label), Paragraph(consignee, s_info)],
            [para('SO #', s_label), Paragraph('<b>' + escape(bill['order_number']) + '</b>', s_info), Spacer(1, 4),
             para('CUSTOMER PO', s_label), para(bill['customer_po'], s_info)],
            [para('DATE', s_label), para(printed_day, s_info), Spacer(1, 4),
             para('CARRIER', s_label), para(row['carrier'], s_info)],
        ]], colWidths=[1.9 * inch, 2.1 * inch, 1.5 * inch, 1.5 * inch])
        info.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 0),
                                  ('RIGHTPADDING', (0, 0), (-1, -1), 6), ('TOPPADDING', (0, 0), (-1, -1), 0),
                                  ('BOTTOMPADDING', (0, 0), (-1, -1), 0)]))
        out += [info, Spacer(1, 0.15 * inch), para('PALLETS', s_section)]
        out.append(table([[para(h, s_head) for h in ('PALLET', 'PRODUCT', 'DATE ON LABEL', 'COUNT')]]
                         + [[para(line['pallet_number']), para(line['product']), para(line['label_date']), para(line['count'])]
                            for line in bill['lines']], [0.85 * inch, 3.35 * inch, 1.5 * inch, 1.3 * inch], 3))
        totals = [para('TOTALS', s_section),
                  para(f"Pallets: {bill['pallets']} · Cases: {bill['cases']} · Total weight: {bill['total_lb']} lb", s_bold),
                  Spacer(1, 0.08 * inch),
                  table([[para(h, s_head) for h in ('PRODUCT', 'COUNT', 'WEIGHT (LB)')]]
                        + [[para(w['product']), para(w['count']), para(w['lb'])] for w in bill['weights']]
                        + [[para('TOTAL WEIGHT', s_bold), para(''), para(bill['total_lb'], s_bold)]],
                        [4.2 * inch, 1.5 * inch, 1.3 * inch], 1, bold_last=True),
                  para('Weight is the weight of the product: cases times the pounds in a case, and pounds as entered. '
                       'Pallets and packaging are not included.', s_small)]
        out += [KeepTogether(totals)] if len(bill['weights']) <= 20 else totals      # a long table may run over pages
        signatures = [Spacer(1, 0.3 * inch)]
        for who in ('Driver', 'CNS'):
            signatures += [para(f'{who} (print name, signature, date)', s_bold), Spacer(1, 0.22 * inch),
                           para('_' * 34 + '   ' + '_' * 34 + '   ' + '_' * 16, s_sign), Spacer(1, 0.18 * inch)]
        out.append(KeepTogether(signatures))
        return out

    class Numbered(canvas.Canvas):
        """Draws the footer once the number of pages is known."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._pages = []

        def showPage(self):
            self._pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            each = max(len(self._pages) // len(COPIES), 1)       # both copies are the same pages
            for index, page in enumerate(self._pages):
                self.__dict__.update(page)
                copy = min(index // each, len(COPIES) - 1)
                self.setFont('Helvetica', 7)
                self.setFillColor(light_gray)
                self.drawString(0.6 * inch, 0.45 * inch, footer)
                self.drawRightString(letter[0] - 0.6 * inch, 0.45 * inch,
                                     f'Copy {copy + 1} of {len(COPIES)}: {COPIES[copy]} · Page {index % each + 1} of {each}')
                super().showPage()
            super().save()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5 * inch, bottomMargin=0.8 * inch,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch, title=f"Bill of lading {bill['order_number']}")
    elements = []
    for number in range(1, len(COPIES) + 1):
        if elements:
            elements.append(PageBreak())
        elements += one_copy(number)
    doc.build(elements, canvasmaker=Numbered)
    return buffer.getvalue()


class Print(BaseModel):
    carrier: Optional[str] = Field(default=None, max_length=500)       # the carrier's name, typed at printing
    client_request_id: str = Field(..., min_length=8, max_length=100)


def register_routes(app, api):
    fail = pallet_entry.fail

    # Left out of the published API description on purpose: no GPT or connector may offer it.
    @app.post('/sales/orders/{order_id}/bill-of-lading', include_in_schema=False)
    def order_bill_of_lading(order_id: int, req: Print, request: Request, _: bool = Depends(api.verify_api_key)):
        me = purchase_requests._me(api, request)                       # the record says who printed: a named person
        carrier = ' '.join((req.carrier or '').split())
        with api.get_transaction() as cur:
            if not active(cur):
                fail(409, 'BILL_OF_LADING_UNAVAILABLE', 'The bill of lading is not switched on yet. Nothing was printed or recorded.',
                     'El conocimiento de embarque aún no está activado. No se imprimió ni se registró nada.')
            if not 1 <= len(carrier) <= CARRIER_MAX:
                fail(422, 'CARRIER_REQUIRED', f"Type the carrier's name ({CARRIER_MAX} characters at most). Nothing was printed or recorded.",
                     f'Escribe el nombre del transportista ({CARRIER_MAX} caracteres como máximo). No se imprimió ni se registró nada.')
            # The order row is held, shared, from here to the last read: the lock check, the record and
            # the printed numbers are one state of the order (the packing slip holds it the same way).
            if not ready_short.hold_for_print(cur, order_id):
                cur.execute('SELECT id FROM sales_orders WHERE id=%s FOR SHARE', (order_id,))
            cur.execute(HEADER_SQL, (order_id,))
            header = cur.fetchone()
            if not header:
                fail(404, 'ORDER_NOT_FOUND', 'FL cannot find this order. Nothing was printed or recorded. Go back to the orders list and open it again.',
                     'FL no encuentra este pedido. No se imprimió ni se registró nada. Vuelve a la lista de pedidos y ábrelo otra vez.')
            if header['status'] == 'cancelled' or header['state'] == 'cancelled':
                fail(400, 'ORDER_CANCELLED', f"Order {header['order_number']} is cancelled. Check the order number and open the active order to print its bill of lading.",
                     f"El pedido {header['order_number']} está cancelado. Verifica el número y abre el pedido activo para imprimir su conocimiento de embarque.")
            if ready_short.print_locked(cur, order_id):
                fail(409, 'PRINT_LOCKED', ready_short.LOCKED_EN, ready_short.LOCKED_ES)
            compared = pallet_entry.compare(cur, order_id)
            fingerprint, pallet_version, current = state_of(cur, order_id, header, compared)
            if not current:
                if compared[5]:                                        # every pallet line left with a shipment that stands
                    fail(409, 'NO_PALLETS_ON_FLOOR', 'Every pallet of this order already left with a shipment: there is nothing on the floor to list. Nothing was printed or recorded.',
                         'Todas las tarimas de este pedido ya salieron con un envío: no hay nada en el piso para listar. No se imprimió ni se registró nada.')
                fail(409, 'NO_PALLETS_ENTERED', 'Enter the pallets first: the bill of lading lists them. Nothing was printed or recorded.',
                     'Registra primero las tarimas: el conocimiento de embarque las lista. No se imprimió ni se registró nada.')
            # The same click sent twice is one record and the same version.
            row = _row(cur, 'r.client_request_id = %s', (req.client_request_id,))
            if row:
                if (row['sales_order_id'], row['document'], row['printed_by_actor_id'], row['carrier']) != (order_id, BILL, me['id'], carrier):
                    pallet_entry._used()
                if (row['order_fingerprint'], row['pallet_version']) != (fingerprint, pallet_version):
                    fail(409, 'ORDER_CHANGED_SINCE_PRINT', 'The order or the pallets changed since this bill of lading was printed. Nothing new was recorded. Press "Bill of lading" again to print the new one.',
                         'El pedido o las tarimas cambiaron desde que se imprimió este conocimiento de embarque. No se registró nada nuevo. Pulsa "Conocimiento de embarque" otra vez para imprimir el nuevo.')
            else:
                row = _record(api, cur, request, order_id, BILL, me['id'], fingerprint, pallet_version, carrier, len(COPIES), req.client_request_id)
                if not row:
                    pallet_entry._used()
            body = pdf(contents(header, current), row)
            return Response(content=body, media_type='application/pdf', headers={
                'Content-Disposition': f'inline; filename="bill_of_lading_{header["order_number"]}_v{row["version"]}.pdf"',
                'Cache-Control': 'no-store', 'X-FL-Paper-Version': str(row['version'])})
