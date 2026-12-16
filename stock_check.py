"""Enough stock beside each open order, and the "to make" list (cards B51 and B52; owner, 2026-12-16).

Read only. Nothing is set aside and nothing is locked: both screens are worked out
from the ledger each time they are read.

* Enough or short (`main.py::SALES_ORDER_READINESS_SQL`): stock is counted once, in
  order of the date wanted. Orders without a date wanted come last; the older order
  number goes first on the same date. Later orders show short, and by how much.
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
    - A batch that must have Yashan (extra-kosher) oats counts only those lots.
    - What an open order of the ingredient itself still needs is not free to use.
    - An item that is bought, not made, shows the next expected delivery.
"""
import math
from collections import defaultdict

from fastapi import Depends

import batch_yield
import kosher_oats
import kosher_tiers as a12
import lot_holds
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


def _stock(cur, products):
    """({product_id: {oats kind: lb}}, {product_id: lb on hold}). A product's lots are
    added up whole, so a lot below zero lowers what is free. Held lots with stock are left out."""
    cur.execute('''SELECT l.product_id, l.id AS lot_id, l.kosher_tier, SUM(tl.quantity_lb) AS lb
                   FROM ledger_current_transaction_lines tl
                   JOIN ledger_current_transactions t ON t.id=tl.transaction_id AND t.effective_status='posted'
                   JOIN lots l ON l.id=tl.lot_id
                   GROUP BY l.id HAVING ABS(SUM(tl.quantity_lb)) > 0.0001''')
    rows, held_ids = cur.fetchall(), set(held_lot_ids(cur))
    usable, held = defaultdict(lambda: defaultdict(float)), defaultdict(float)
    for row in rows:
        lb = float(row['lb'])
        if row['lot_id'] in held_ids and lb > 0:
            held[row['product_id']] += lb
            continue
        usable[row['product_id']][(row['kosher_tier'] or ANY) if products[row['product_id']].get('kosher_controlled') else ANY] += lb
    return usable, held


def _deliveries(cur, product_ids):
    """{product_id: next expected delivery}: the open order with the earliest date that still
    expects something; one without a date only when no other has one."""
    if not product_ids:
        return {}
    delivered = receive_matching.received_filter(cur)
    cur.execute(f'''SELECT * FROM (
                      SELECT er.id, er.product_id, er.reference_number, er.expected_date, s.name AS supplier,
                             er.expected_qty - COALESCE((SELECT SUM(tl.quantity_lb) FROM transactions t
                                 JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
                                 JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id
                                 WHERE {delivered}),0) AS expected_lb
                      FROM expected_receipts er LEFT JOIN suppliers s ON s.id=er.supplier_id
                      WHERE er.status='open' AND er.product_id=ANY(%s)) open_orders
                    WHERE expected_lb > %s ORDER BY expected_date NULLS LAST, id''', (sorted(product_ids), EPSILON))
    found = {}
    for row in cur.fetchall():
        found.setdefault(row['product_id'], {
            'expected_date': row['expected_date'].isoformat() if row['expected_date'] else None,
            'expected_lb': round(float(row['expected_lb']), 2), 'supplier': row['supplier'],
            'reference_number': row['reference_number']})
    return found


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
        self.made, self.per_batch, self.rules = defaultdict(float), {}, {}

    def output(self, product):
        pid = product['id']
        if pid not in self.per_batch:
            self.per_batch[pid] = float(batch_yield.per_batch_output(self.cur, product)
                                        or product['default_batch_lb'] or 0)
        return self.per_batch[pid]

    def free(self, pid):
        return sum(self.stock.get(pid, {}).values()) + self.made[pid]

    def draw(self, pid, lb, batch=None):
        """Take up to lb from stock; returns what is missing."""
        kinds = self.stock.setdefault(pid, {})
        only, first = None, None
        if batch is not None and self.products[pid].get('kosher_controlled'):
            key = (batch['id'], pid)
            if key not in self.rules:
                self.rules[key] = (kosher_oats.required_tier(self.cur, batch, pid),
                                   kosher_oats.preferred_tier(self.cur, batch, pid))
            only, first = self.rules[key]
        for kind in sorted(kinds, key=lambda k: (k != first, k)):
            if only and kind != only:
                continue
            use = min(kinds[kind], lb)
            kinds[kind] -= use
            lb -= use
        use = min(self.made[pid], lb)
        self.made[pid] -= use
        return max(0.0, lb - use)

    def make(self, pid, lb, missing, path=()):
        """Cover lb of batch `pid`: stock, then whole batches. Adds {ingredient: [needed, short]}
        to `missing`; returns the number of batches, or None when FL cannot tell."""
        lb = self.draw(pid, lb)
        if lb <= EPSILON:
            return 0
        product, formula = self.products[pid], self.formulas.get(pid)
        if not formula or pid in path or self.output(product) <= 0:
            return None
        batches = math.ceil(lb / self.output(product) - 1e-9)
        known = True
        for line in formula:
            if line['excluded']:
                continue
            item, need = line['product_id'], line['quantity_lb'] * batches
            if self.products[item]['type'] == 'batch' and self.formulas.get(item):
                known = self.make(item, need, missing, path + (pid,)) is not None and known
                continue
            short = self.draw(item, need, batch=product)
            entry = missing.setdefault(item, [0.0, 0.0])
            entry[0] += need
            entry[1] += short
        self.made[pid] += batches * self.output(product) - lb
        return batches if known else None


def to_make(api, cur):
    cur.execute('''SELECT so.id, so.order_number, so.requested_ship_date, so.state, c.name AS customer,
                          COALESCE(f.ready,false) AS ready
                   FROM sales_orders so JOIN customers c ON c.id=so.customer_id
                   LEFT JOIN sales_order_flags f ON f.so_number=so.order_number
                   WHERE so.state='open' ORDER BY so.requested_ship_date NULLS LAST, so.id''')
    orders = {row['id']: row for row in cur.fetchall()}
    _, lines = api._load_sales_order_readiness(cur, list(orders.values()))
    cur.execute('''SELECT sol.id, sol.product_id FROM sales_order_lines sol WHERE sol.sales_order_id=ANY(%s)''',
                (list(orders),))
    product_of = {row['id']: row['product_id'] for row in cur.fetchall()}
    cur.execute('SELECT * FROM products')     # kosher_controlled and batch_yield_factor came with 101 and 110
    products = {row['id']: dict(row) for row in cur.fetchall()}
    cur.execute('''SELECT product_id AS batch, ingredient_product_id AS product_id, quantity_lb,
                          COALESCE(exclude_from_inventory,false) AS excluded FROM batch_formulas ORDER BY id''')
    formulas = defaultdict(list)
    for row in cur.fetchall():
        formulas[row['batch']].append(dict(row, quantity_lb=float(row['quantity_lb'])))

    owed, short = defaultdict(float), {}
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
        item['planned_lb'] += min(numbers['shortage_lb'], numbers['covered_lb'])
        wanted = order['requested_ship_date']
        item['first_date'] = min((d for d in (item['first_date'], wanted) if d), default=None)
        item['orders'].append({'order_id': order['id'], 'order_number': order['order_number'],
                               'customer': order['customer'],
                               'requested_ship_date': wanted.isoformat() if wanted else None,
                               'remaining_lb': round(numbers['remaining_lb'], 2),
                               'short_lb': round(numbers['shortage_lb'], 2)})

    usable, held = _stock(cur, products)
    needs = _Needs(cur, products, formulas, usable, owed)
    ranked = sorted(short.items(), key=lambda kv: (kv[1]['first_date'] is None, kv[1]['first_date'] or 0,
                                                   products[kv[0]]['name'])) if short else []
    items, buy = [], set()
    for pid, item in ranked:
        product = products[pid]
        case = float(product['case_size_lb'] or 0)
        source = pid if formulas.get(pid) else product['parent_batch_product_id']
        missing, batches, free_before = {}, None, None
        if source is None:
            how, status = 'buy', 'buy'
            buy.add(pid)
        else:
            how = 'make' if formulas.get(source) or products[source]['type'] == 'batch' else 'repack'
            free_before = needs.free(source) if source != pid else None
            if how == 'make':
                batches = needs.make(source, item['short_lb'], missing)
                status = ('unknown' if batches is None else
                          'short' if any(s > EPSILON for _, s in missing.values()) else 'enough')
            else:
                lacking = needs.draw(source, item['short_lb'])
                missing[source] = [item['short_lb'], lacking]
                status = 'short' if lacking > EPSILON else 'enough'
        lacking = {i: n for i, n in missing.items() if n[1] > EPSILON}
        buy.update(lacking)
        items.append({
            'product_id': pid, 'product': product['name'], 'sku': product['odoo_code'],
            'short_lb': round(item['short_lb'], 2),
            'short_cases': math.ceil(item['short_lb'] / case - 1e-6) if case > 0 else None,
            'owed_lb': round(owed[pid], 2), 'on_hand_lb': round(sum(usable.get(pid, {}).values()), 2),
            'held_lb': round(held.get(pid, 0.0), 2), 'planned_lb': round(item['planned_lb'], 2),
            'first_date': item['first_date'].isoformat() if item['first_date'] else None, 'orders': item['orders'],
            'how': how, 'ingredients': status, 'batches': batches,
            'source': None if source is None or source == pid else {
                'product_id': source, 'product': products[source]['name'], 'free_lb': round(free_before, 2)},
            'missing': [{'product_id': i, 'product': products[i]['name'], 'needed_lb': round(n[0], 2),
                         'short_lb': round(n[1], 2)} for i, n in sorted(lacking.items(), key=lambda kv: -kv[1][1])]})
    deliveries = _deliveries(cur, buy)
    for item in items:
        item['next_delivery'] = deliveries.get(item['product_id']) if item['how'] == 'buy' else None
        for row in item['missing']:
            row['next_delivery'] = deliveries.get(row['product_id'])
    return {'items': items, 'orders_checked': len(orders), 'as_of': api.get_plant_now().isoformat()}


def register_routes(app, api):
    # Left out of the published API description: no GPT or connector offers it.
    @app.get('/production/to-make', include_in_schema=False)
    def production_to_make(_: bool = Depends(api.verify_api_key)):
        """Read only: what all open orders together are short, per product (card B52)."""
        with api.get_transaction() as cur:
            return to_make(api, cur)
