"""Enough stock beside each open order, and the "to make" list (cards B51 and B52; owner, 2026-12-16).

Read only. Nothing is set aside and nothing is locked: both screens are worked out
from the ledger each time they are read.

* Enough or short (`main.py::SALES_ORDER_READINESS_SQL`): stock is counted once.
  Orders marked Ready come first: the cases on their pallet are not free stock for other
  orders (card 06.2; owner, 2026-12-03). Then in order of the date wanted. Orders without a date wanted come
  last; the older order number goes first on the same date. Later orders show short, and by
  how much. Taking the Ready mark off frees the cases again.
* Batches on hold do not count. Factory Ledger refuses to ship a held batch to
  anyone, so the rule for "needs Yashan oats" customers (leave held batches out)
  holds for every customer.
* To make (`to_make`): for each product, what all open orders together are short
  (the part of an order that shipped no longer counts) and the earliest date wanted.
  Then what it takes to make it:
    - The batch is the one the Pack screen uses (products.parent_batch_product_id).
      Batch stock that is already made is used first. The rest is whole batches.
    - Ingredients are counted once too, in the same order: the product wanted first
      draws first. Water and other lines kept out of inventory are not checked.
    - A batch that must have Yashan (extra-kosher) oats counts only those lots, and
      its next delivery is one marked Yoshon, or one with no mark; never a Regular one.
    - No oat bran: extra oats are used pound for pound, as Make does by itself.
    - Granola: when the recipe's coconut (Macaroon or Medium Desiccated) runs out, the other
      one counts pound for pound, as Make allows.
    - What is left of a batch that is still to be made is used for the next product, but
      that product is short of the same ingredients as that batch.
    - What an open order of the ingredient itself still needs is not free to use.
    - An item that is bought, not made, shows the next expected delivery.
"""
import supplier_joins
import math
from collections import defaultdict
from datetime import timedelta

from fastapi import Depends

import batch_yield
import kosher_oats
import yashan_season
import kosher_tiers as a12
import lot_holds
import coconut_choice
import oat_bran_substitution as oat_bran
import receive_matching

ROUTES = frozenset({('GET', '/production/to-make')})
EPSILON = 0.01
ANY = ''


def held_lot_ids(cur):
    """Lots on hold now ([] before migration 105)."""
    if not lot_holds.active(cur):
        return []
    cur.execute('SELECT DISTINCT lot_id FROM lot_holds WHERE released_at IS NULL ORDER BY lot_id')
    return [row['lot_id'] for row in cur.fetchall()]


def _stock(cur, products, lots=None):
    """({product_id: {oats kind: lb}}, {product_id: lb on hold}). A product's lots are
    added up whole, so a lot below zero lowers what is free. Held lots with stock are left out."""
    cur.execute('''SELECT l.product_id, l.id AS lot_id, l.lot_code, l.kosher_tier, l.received_at, SUM(tl.quantity_lb) AS lb
                   FROM ledger_current_transaction_lines tl
                   JOIN ledger_current_transactions t ON t.id=tl.transaction_id AND t.effective_status='posted'
                   JOIN lots l ON l.id=tl.lot_id
                   GROUP BY l.id HAVING ABS(SUM(tl.quantity_lb)) > 0.0001''')
    rows, held_ids = cur.fetchall(), set(held_lot_ids(cur))
    regular_outputs = set(kosher_oats.regular_output_ids(cur))
    usable, held = defaultdict(lambda: defaultdict(float)), defaultdict(float)
    held_details = []
    for row in rows:
        lb = float(row['lb'])
        if lots is not None:
            lots[row['product_id']].append({
                'code': row['lot_code'], 'lb': lb, 'held': row['lot_id'] in held_ids,
                'received_at': row['received_at'], 'tier': row['kosher_tier']})
            if row['lot_id'] in held_ids:
                held_details.append((row['lot_id'], lots[row['product_id']][-1]))
        if row['lot_id'] in held_ids and lb > 0:
            held[row['product_id']] += lb
            continue
        kind = (row['kosher_tier'] or ANY) if products[row['product_id']].get('kosher_controlled') else ANY
        if row['lot_id'] in regular_outputs:
            kind = 'regular_output'
        usable[row['product_id']][kind] += lb
    if held_details:
        lot_holds.flag_pairs(cur, held_details)
    return usable, held


def _deliveries(cur, product_ids, *, catalog=None):
    """{product_id: [expected deliveries]}: the open orders that still expect something, the
    earliest date first, those without a date last. The optional Stock catalog keeps
    the unrounded outstanding weight from this same read. To make and reminders
    retain their existing next-delivery fields and precision."""
    if not product_ids:
        return {}
    delivered = receive_matching.received_filter(cur)
    supplier_joins.query(cur, f'''SELECT * FROM (
                      SELECT er.*, s.name AS supplier,
                             er.expected_qty - COALESCE((SELECT SUM(tl.quantity_lb) FROM transactions t
                                 JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
                                 JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id
                                 WHERE {delivered}),0) AS expected_lb
                      FROM expected_receipts er LEFT JOIN suppliers s ON s.id=fl_supplier_id(er.supplier_id)
                      WHERE er.status='open' AND er.product_id=ANY(%s)) open_orders
                    WHERE expected_lb > %s ORDER BY expected_date NULLS LAST, id''', (sorted(product_ids), EPSILON))
    found = {}
    for row in cur.fetchall():
        delivery = {
            'expected_date': row['expected_date'].isoformat() if row['expected_date'] else None,
            'expected_lb': round(float(row['expected_lb']), 2), 'supplier': row['supplier'],
            'reference_number': row['reference_number'], 'oats_kind': row.get('oats_kind')}
        found.setdefault(row['product_id'], []).append(delivery)
        if catalog is not None:
            catalog.setdefault(row['product_id'], []).append(dict(delivery, outstanding_lb=float(row['expected_lb'])))
    return found


def _next(deliveries, pid, kind=None):
    """The next delivery that can help. For a batch that needs Yashan oats: one marked Yoshon,
    else one with no mark (older orders have none); a Regular one cannot help."""
    rows = deliveries.get(pid) or []
    if kind != a12.EXTRA:
        return rows[0] if rows else None
    return (next((r for r in rows if r['oats_kind'] == 'yoshon'), None)
            or next((r for r in rows if r['oats_kind'] is None), None))


class _Needs:
    """Draws the needs of one product after another from the same stock, never a pound twice."""

    def __init__(self, cur, products, formulas, usable, owed):
        self.cur, self.products, self.formulas = cur, products, formulas
        self.stock = {}
        for pid, tiers in usable.items():
            taken, kinds = owed.get(pid, 0.0), dict(tiers)
            below = -sum(lb for lb in kinds.values() if lb < 0)    # a lot kind below zero is missing from the others
            taken += below
            kinds = {kind: max(0.0, lb) for kind, lb in kinds.items()}
            for kind in sorted(kinds, key=lambda k: k == a12.EXTRA):      # regular oats first
                use = min(kinds[kind], taken)
                kinds[kind] -= use
                taken -= use
            self.stock[pid] = kinds
        self.per_batch, self.rules = {}, {}
        # What is left of batches this list still asks for, and what those batches are short of.
        self.left, self.left_short, self.left_unknown = defaultdict(float), {}, set()
        self.used_left = 0.0
        self.drawn_now = 0.0
        codes = {p['odoo_code']: p['id'] for p in products.values()
                 if p['odoo_code'] in (oat_bran.BRAN_CODE, oat_bran.OATS_CODE) and p['active'] is not False}
        self.bran, self.oats = codes.get(oat_bran.BRAN_CODE), codes.get(oat_bran.OATS_CODE)
        self.coconuts = [p['id'] for p in products.values() if p['odoo_code'] in coconut_choice.TYPES
                         and p['type'] == 'ingredient' and p['active'] is not False]
        self.made = 0     # numbers each use, so a shortage reached by two ways counts once

    def output(self, product):
        pid = product['id']
        if pid not in self.per_batch:
            # As Make books it: the coconut rule, else the batch weight times its yield.
            self.per_batch[pid] = float(batch_yield.per_batch_output(self.cur, product) or
                                        float(product['default_batch_lb'] or 0) * float(product.get('yield_multiplier') or 1))
        return self.per_batch[pid]

    def free(self, pid):
        return sum(self.stock.get(pid, {}).values())

    def rule(self, batch, pid):
        """(the only oats kind this batch may use, the kind it uses first)"""
        if batch is None or not self.products[pid].get('kosher_controlled'):
            return None, None
        key = (batch['id'], pid, batch.get('customer_needs_yoshon', False))
        if key not in self.rules:
            self.rules[key] = (kosher_oats.required_tier(self.cur, batch, pid),
                               kosher_oats.preferred_tier(self.cur, batch, pid))
        return self.rules[key]

    def draw(self, pid, lb, batch=None, *, yoshon=False):
        """Take up to lb from stock; returns what is missing."""
        kinds = self.stock.setdefault(pid, {})
        only, first = self.rule(batch, pid)
        for kind in sorted(kinds, key=lambda k: (k != first, k != 'regular_output', k)):
            if yoshon and kind == 'regular_output':
                continue
            if only and kind != only:
                continue
            use = min(kinds[kind], lb)
            kinds[kind] -= use
            lb -= use
        return max(0.0, lb)

    def add(self, missing, item, need, short, kind):
        self.made += 1
        missing[(self.made, item)] = {'needed': need, 'short': short, 'kind': kind}

    @staticmethod
    def total(missing):
        """Separate shortages that a regular delivery can cover from Yoshon-only shortages."""
        found = {}
        for (_, item), entry in missing.items():
            sums = found.setdefault((item, entry['kind']), {'needed': 0.0, 'short': 0.0, 'kind': None})
            sums['needed'] += entry['needed']
            sums['short'] += entry['short']
            sums['kind'] = sums['kind'] or entry['kind']
        return found

    def swaps(self, product, wanted):
        """The same {ingredient: lb}, as Make would use it now: missing oat bran becomes extra
        oats, and a granola's missing coconut the other coconut as far as there is any."""
        wanted = dict(wanted)
        if product['type'] == 'batch' and self.bran in wanted and self.oats:
            have = min(wanted[self.bran], self.free(self.bran))
            wanted[self.oats] = wanted.get(self.oats, 0.0) + wanted[self.bran] - have
            wanted[self.bran] = have
        named = [c for c in self.coconuts if c in wanted]
        if product['type'] == 'batch' and 'granola' in product['name'].lower() and len(named) == 1 and len(self.coconuts) == 2:
            [mine], [other] = named, [c for c in self.coconuts if c not in named]
            swap = min(max(0.0, wanted[mine] - self.free(mine)), self.free(other))
            wanted[mine] -= swap
            wanted[other] = swap
        return {item: lb for item, lb in wanted.items() if lb > 0}

    def make(self, pid, lb, missing, path=(), *, yoshon=False):
        """Cover lb of batch `pid`: stock, then what is left of batches already asked for above,
        then whole batches. Adds each use of an ingredient to `missing` (see total); returns
        the number of batches, or None when FL cannot tell."""
        yoshon = yoshon or ('needs_yoshon' in self.products[pid] and kosher_oats.uses_kosher_oats(self.products[pid]) and yashan_season.in_season(self.cur))
        wanted_lb = lb
        lb = self.draw(pid, lb, yoshon=yoshon)
        if not path:  # Only existing source stock, never a planned leftover or nested ingredient.
            self.drawn_now += wanted_lb - lb
        unknown = False
        # Leftovers from a planned regular batch cannot cover a Yoshon order.
        # Ordinary orders can still use either kind. Keep the shortage with its batch.
        for key in ([(pid, True)] if yoshon else [(pid, False), (pid, True)]):
            if lb <= EPSILON or self.left[key] <= EPSILON:
                continue
            use = min(self.left[key], lb)
            self.left[key] -= use
            lb -= use
            if not path:
                self.used_left += use
            unknown |= key in self.left_unknown
            missing.update(self.left_short.get(key, {}))
        if lb <= EPSILON:
            return None if unknown else 0
        product, formula = self.products[pid], self.formulas.get(pid)
        if not formula or pid in path or self.output(product) <= 0:
            return None
        if yoshon:
            product = dict(product, customer_needs_yoshon=True)
        batches = math.ceil(lb / self.output(product) - 1e-9)
        known, mine = True, {}
        wanted, inner = defaultdict(float), defaultdict(float)
        for line in formula:
            if not line['excluded']:
                item = line['product_id']
                batch = self.products[item]['type'] == 'batch' and self.formulas.get(item)
                (inner if batch else wanted)[item] += line['quantity_lb'] * batches
        for item, need in inner.items():          # first: a batch inside this one draws from the same stock
            known = self.make(item, need, mine, path + (pid,), yoshon=yoshon) is not None and known
        for item, need in self.swaps(product, wanted).items():
            self.add(mine, item, need, self.draw(item, need, batch=product, yoshon=yoshon), self.rule(product, item)[0])
        missing.update(mine)
        left = batches * self.output(product) - lb
        if left > EPSILON:
            key = (pid, yoshon)
            self.left[key] += left
            self.left_short[key] = {use: e for use, e in mine.items() if e['short'] > EPSILON}
            (self.left_unknown.discard if known else self.left_unknown.add)(key)
        return batches if known and not unknown else None


def _open_orders(api, cur):
    """(open orders in the order stock is counted for the list, {order_id: readiness},
    {line_id: readiness line}, {line_id: product_id}): the count the orders screen shows."""
    cur.execute('''SELECT so.id, so.order_number, so.requested_ship_date, so.state, c.name AS customer,
                          (to_jsonb(c)->>'needs_yoshon')::boolean AS needs_yoshon,
                          COALESCE(f.ready,false) AS ready
                   FROM sales_orders so JOIN customers c ON c.id=so.customer_id
                   LEFT JOIN sales_order_flags f ON f.so_number=so.order_number
                   WHERE so.state='open' ORDER BY so.requested_ship_date NULLS LAST, so.id''')
    orders = {row['id']: row for row in cur.fetchall()}
    by_order, lines = api._load_sales_order_readiness(cur, list(orders.values()))
    cur.execute('''SELECT sol.id, sol.product_id FROM sales_order_lines sol WHERE sol.sales_order_id=ANY(%s)''',
                (list(orders),))
    product_of = {row['id']: row['product_id'] for row in cur.fetchall()}
    return orders, by_order, lines, product_of


def _overview(api, cur, products, formulas, needs, owed, usable, held, lots, orders, by_order, packable, deliveries):
    """Additional read model for Stock. Keep To make's demand and lot decisions intact."""
    today = api._factory_today()
    cur.execute('''SELECT tl.product_id, -SUM(tl.quantity_lb) AS used_lb
                   FROM ledger_current_transaction_lines tl
                   JOIN ledger_current_transactions t ON t.id=tl.transaction_id
                   WHERE t.effective_status='posted' AND t.type IN ('make','pack')
                     AND tl.quantity_lb < 0 AND t.business_date BETWEEN %s AND %s
                   GROUP BY tl.product_id''', (today - timedelta(days=29), today))
    used = {r['product_id']: float(r['used_lb']) for r in cur.fetchall()}
    ids = {pid for pid, p in products.items() if p['type'] in ('ingredient', 'finished', 'batch')
           and not p.get('is_service')}
    # Configuration is only a hint for exceptional pallet sizes. It never selects the rows.
    panels = {name: panel.get('id') for panel in (api._load_dashboard_config() or {}).get('finished_goods_panels', [])
              for name in panel.get('skus', [])}
    catalog = []
    for pid in sorted(ids, key=lambda i: products[i]['name'].casefold()):
        p = products[pid]
        recipe = [line['product_id'] for line in formulas.get(pid, [])
                  if not line['excluded'] and line['product_id'] in ids]
        parent = p['parent_batch_product_id']
        family = api._production_family_from_name(p['name'])
        if family == 'other' and parent in products:
            family = api._production_family_from_name(products[parent]['name'])
        catalog.append({
            'product_id': pid, 'name': p['name'], 'sku': p['odoo_code'], 'kind': p['type'],
            'family': family, 'panel': panels.get(p['name']), 'archived': p['active'] is False,
            'case_size_lb': p['case_size_lb'] or p.get('default_case_weight_lb'),
            'parent': parent, 'recipe': recipe, 'batch_lb': needs.output(p) if recipe else None,
            'on_hand_lb': round(sum(usable.get(pid, {}).values()), 4),
            'held_lb': round(held.get(pid, 0), 4), 'lots': lots.get(pid, []),
            'owed_lb': round(owed.get(pid, 0), 2), 'used_lb': used.get(pid, 0),
            'deliveries': deliveries.get(pid, []), 'packable_lb': packable.get(pid, 0)
        })
    due = [order['requested_ship_date'] for oid, order in orders.items()
           if order['requested_ship_date'] and not api.so_nothing_to_ship(by_order[oid])]
    # Overdue is supplied by the sales board, never independently counted here.
    return {'catalog': catalog, 'today': today.isoformat(),
            'next_due': min((d for d in due if d >= today), default=None)}


def to_make(api, cur, *, stock=False):
    orders, by_order, lines, product_of = _open_orders(api, cur)
    cur.execute('SELECT * FROM products')     # kosher_controlled and batch_yield_factor came with 101 and 110
    products = {row['id']: dict(row) for row in cur.fetchall()}
    cur.execute('''SELECT product_id AS batch, ingredient_product_id AS product_id, quantity_lb,
                          COALESCE(exclude_from_inventory,false) AS excluded FROM batch_formulas ORDER BY id''')
    formulas = defaultdict(list)
    for row in cur.fetchall():
        formulas[row['batch']].append(dict(row, quantity_lb=float(row['quantity_lb'])))

    owed, short = defaultdict(float), {}
    marked_lb = defaultdict(float)
    position = {order_id: n for n, order_id in enumerate(orders)}
    for line_id, line in sorted(lines.items(), key=lambda kv: (position[kv[1]['sales_order_id']], kv[0])):
        if line['is_service']:
            continue
        numbers, pid, order = line['readiness'], product_of[line_id], orders[line['sales_order_id']]
        owed[pid] += numbers['remaining_lb']
        if numbers['shortage_lb'] <= EPSILON:
            continue
        item = short.setdefault(pid, {'short_lb': 0.0, 'first_date': None, 'planned_lb': 0.0, 'orders': []})
        item['short_lb'] += numbers['shortage_lb']
        if order['needs_yoshon'] or ('needs_yoshon' in products[pid] and kosher_oats.uses_kosher_oats(products[pid])):
            marked_lb[pid] += numbers['shortage_lb']
        item['planned_lb'] += min(numbers['shortage_lb'], numbers['covered_lb'])
        wanted = order['requested_ship_date']
        item['first_date'] = min((d for d in (item['first_date'], wanted) if d), default=None)
        item['orders'].append({'order_id': order['id'], 'order_number': order['order_number'],
                               'customer': order['customer'],
                               'requested_ship_date': wanted.isoformat() if wanted else None,
                               'remaining_lb': round(numbers['remaining_lb'], 2),
                               'short_lb': round(numbers['shortage_lb'], 2)})

    lots = defaultdict(list) if stock else None
    packable = {}
    usable, held = _stock(cur, products, lots)
    needs = _Needs(cur, products, formulas, usable, owed)
    ranked = sorted(short.items(), key=lambda kv: (kv[1]['first_date'] is None, kv[1]['first_date'] or 0,
                                                   products[kv[0]]['name'])) if short else []
    items, buy = [], set()
    for pid, item in ranked:
        product = products[pid]
        case = float(product['case_size_lb'] or 0)
        source = pid if formulas.get(pid) else product['parent_batch_product_id']
        missing, batches, free_before = {}, None, None
        needs.used_left = needs.drawn_now = 0.0
        if source is None:
            how, status = 'buy', 'buy'
            buy.add(pid)
        else:
            how = 'make' if formulas.get(source) or products[source]['type'] == 'batch' else 'repack'
            free_before = needs.free(source) if source != pid else None
            # Plan marked demand first, including repacks of finished stock.
            marked = marked_lb[pid]
            if marked and not yashan_season.in_season(cur):
                marked = 0
            if how == 'make':
                counts = [needs.make(source, lbs, missing, yoshon=required)
                          for lbs, required in ((marked, True), (item['short_lb'] - marked, False))
                          if lbs > EPSILON]
                batches = None if None in counts else sum(counts)
                status = ('unknown' if batches is None else
                          'short' if any(m['short'] > EPSILON for m in missing.values()) else 'enough')
            else:
                lacking = needs.draw(source, marked, yoshon=True)
                lacking += needs.draw(source, item['short_lb'] - marked)
                needs.add(missing, source, item['short_lb'], lacking, None)
                status = 'short' if lacking > EPSILON else 'enough'
            if stock and source != pid:
                drawn = needs.drawn_now if how == 'make' else item['short_lb'] - lacking
                packable[pid] = round(max(0, drawn), 4)
        lacking = {i: n for i, n in needs.total(missing).items() if n['short'] > EPSILON}
        buy.update(pid for pid, kind in lacking)
        items.append({
            'product_id': pid, 'product': product['name'], 'sku': product['odoo_code'],
            'short_lb': round(item['short_lb'], 2),
            'short_cases': math.ceil(item['short_lb'] / case - 1e-6) if case > 0 else None,
            'owed_lb': round(owed[pid], 2), 'on_hand_lb': round(sum(usable.get(pid, {}).values()), 2),
            'held_lb': round(held.get(pid, 0.0), 2), 'planned_lb': round(item['planned_lb'], 2),
            'first_date': item['first_date'].isoformat() if item['first_date'] else None, 'orders': item['orders'],
            'how': how, 'ingredients': status, 'batches': batches, 'leftover_lb': round(needs.used_left, 2),
            'source': None if source is None or source == pid else {
                'product_id': source, 'product': products[source]['name'], 'free_lb': round(free_before, 2)},
            'missing': [{'product_id': i, 'product': products[i]['name'], 'needed_lb': round(n['needed'], 2),
                         'short_lb': round(n['short'], 2), 'kind': n['kind']}
                        for (i, _), n in sorted(lacking.items(), key=lambda kv: -kv[1]['short'])]})
    # Stock also shows every open delivery for ingredients, even when no order is
    # blocked. Include purchased shortages and repack sources already in buy.
    catalog_deliveries = {} if stock else None
    if stock:
        buy.update(pid for pid, p in products.items() if p['type'] == 'ingredient' and not p.get('is_service'))
    deliveries = _deliveries(cur, buy, catalog=catalog_deliveries)
    for item in items:
        item['next_delivery'] = _next(deliveries, item['product_id']) if item['how'] == 'buy' else None
        for row in item['missing']:
            row['next_delivery'] = _next(deliveries, row['product_id'], row['kind'])
            row['yoshon_only'] = row.pop('kind') == a12.EXTRA
    result = {'items': items, 'orders_checked': len(orders), 'as_of': api.get_plant_now().isoformat()}
    if stock:
        result.update(_overview(api, cur, products, formulas, needs, owed, usable, held, lots, orders,
                                by_order, packable, catalog_deliveries))
        # Packaging and other noncatalog needs have no catalog row on which to
        # expose this list. Keep the ordinary next_delivery response intact.
        catalog_ids = {p['product_id'] for p in result['catalog']}
        for item in items:
            for need in [item, *item['missing']]:
                pid = need['product_id']
                if pid not in catalog_ids and pid in buy:
                    need['deliveries'] = catalog_deliveries.get(pid, [])
    return result


def short_orders(api, cur):
    """{order_id: [short product, ...]} for every open order the orders screen calls short
    (order_notices.short_by_date_reminders).

    The same rule as "Short N lb" beside the order (`dashboard/so-list.js::stockText`): something
    is left to ship and the order's shortage, added up over its lines, is above 0.01 lb. Every
    line that lacks anything is kept, also one too small to be on the To make list by itself.
    Each product: pounds still to ship on all the order's lines of that product (a line that is
    covered counts too: two 50 lb lines with 75 lb in stock are 100 lb to ship, short 25) and
    pounds short, not rounded (the text rounds once, as the screen does), and the next expected
    delivery when the item is bought."""
    orders, by_order, lines, product_of = _open_orders(api, cur)
    totals = {}
    for line_id, line in sorted(lines.items()):
        if line['is_service']:
            continue
        whole = by_order[line['sales_order_id']]
        if not (whole['shortage_lb'] > EPSILON and whole['remaining_effective_lb'] > EPSILON):
            continue
        pid = product_of[line_id]
        entry = totals.setdefault(line['sales_order_id'], {}).setdefault(pid, {
            'product_id': pid, 'product': line['product'], 'to_ship_lb': 0.0, 'short_lb': 0.0, 'next_delivery': None})
        entry['to_ship_lb'] += line['readiness']['remaining_lb']
        entry['short_lb'] += line['readiness']['shortage_lb']
    found = {order_id: {pid: entry for pid, entry in products.items() if entry['short_lb'] > 0}
             for order_id, products in totals.items()}
    if found:
        # Bought, as `to_make` decides it: no recipe of its own and not packed from a batch.
        cur.execute('''SELECT p.id FROM products p WHERE p.id=ANY(%s) AND p.parent_batch_product_id IS NULL
                         AND NOT EXISTS (SELECT 1 FROM batch_formulas bf WHERE bf.product_id=p.id)''',
                    (sorted({pid for products in found.values() for pid in products}),))
        deliveries = _deliveries(cur, {row['id'] for row in cur.fetchall()})
        for products in found.values():
            for pid, entry in products.items():
                entry['next_delivery'] = _next(deliveries, pid)
    return {order_id: sorted(products.values(), key=lambda p: (p['product'], p['product_id']))
            for order_id, products in found.items()}


def register_routes(app, api):
    # Left out of the published API description: no GPT or connector offers it.
    @app.get('/production/to-make', include_in_schema=False)
    def production_to_make(stock: bool = False, _: bool = Depends(api.verify_api_key)):
        """Read only: what all open orders together are short, per product (card B52)."""
        with api.get_transaction() as cur:
            return to_make(api, cur, stock=stock)
