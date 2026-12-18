"""B36. A pending list never changes a stock alert."""
from decimal import Decimal
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from psycopg2.extras import execute_values
from pydantic import BaseModel, Field

import permissions
import person_notices
from supplies import PRODUCT_CATEGORIES

ROUTES = frozenset({('GET', '/stock-levels'), ('POST', '/stock-levels'),
                    ('POST', '/stock-levels/{proposal_id}/approve')})


class Amount(BaseModel):
    amount: Decimal = Field(ge=0, max_digits=14, decimal_places=4, allow_inf_nan=False)


class Item(Amount):
    product_id: int = Field(gt=0)


class Proposal(BaseModel):
    list_id: UUID
    items: list[Item] = Field(min_length=1)


def person(api, cur, request, required=None):
    me = api._actor_identity(request)
    name = person_notices.name_of(cur, me.get('id'))
    if (name not in ('Arturo', 'Michael') or (required and name != required)
            or (name == 'Michael' and permissions.role_of(me) not in (permissions.OWNER, permissions.SELECTED_OWNER))):
        raise HTTPException(403, dict(message='Arturo proposes levels. Only Michael approves them.',
                                      message_es='Arturo propone los niveles. Solo Michael los aprueba.'))
    cur.execute("SELECT 1 FROM migration_markers WHERE name='180_stock_levels'")
    if not cur.fetchone():
        raise HTTPException(409, dict(message='Low stock review is not available yet.',
                                      message_es='La revisión de existencias bajas aún no está disponible.'))
    return name, me['id']


def conflict():
    raise HTTPException(409, dict(message='The list changed. Reload before saving.',
                                  message_es='La lista cambió. Vuelve a cargarla antes de guardar.'))


def register_routes(app, api):
    @app.get('/stock-levels')
    def levels(request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            name, _ = person(api, cur, request)
            cur.execute("""SELECT p.id,p.name,p.uom,p.type,p.low_stock_threshold AS current,
                                  s.id AS proposal,s.proposed
                           FROM products p LEFT JOIN stock_level_proposals s
                             ON s.product_id=p.id AND s.approved_at IS NULL
                           WHERE COALESCE(p.active,true) AND p.type IN %s
                           ORDER BY s.id IS NULL,p.name,p.id""", (PRODUCT_CATEGORIES,))
            return dict(person=name, items=[dict(r, unit=api.ledger_quantity_unit(r['uom'])) for r in cur.fetchall()])

    @app.post('/stock-levels')
    def propose(body: Proposal, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            _, actor = person(api, cur, request, 'Arturo')
            key = str(body.list_id)
            amounts = {i.product_id: i.amount for i in body.items}
            if len(amounts) != len(body.items):
                conflict()
            cur.execute("SELECT pg_advisory_xact_lock(180,1)")
            cur.execute("SELECT product_id,proposed FROM stock_level_proposals WHERE list_id=%s", (key,))
            previous = {r['product_id']: r['proposed'] for r in cur.fetchall()}
            if previous:
                if previous != amounts:
                    conflict()
                return dict(saved=len(previous))
            cur.execute("""SELECT id FROM products WHERE id=ANY(%s) AND COALESCE(active,true)
                           AND type IN %s ORDER BY id FOR SHARE""", (list(amounts), PRODUCT_CATEGORIES))
            if len(cur.fetchall()) != len(amounts):
                conflict()
            execute_values(cur, """INSERT INTO stock_level_proposals(list_id,product_id,proposed,submitted_by)
                                   VALUES %s ON CONFLICT DO NOTHING RETURNING id""",
                           [(key, product_id, amount, actor) for product_id, amount in amounts.items()],
                           page_size=len(amounts))
            if len(cur.fetchall()) != len(amounts):
                conflict()
            person_notices.notify(api, cur, to=['Michael'], kind='stock_levels',
                    source_key='stock_levels:'+key, subject='Low stock amounts are ready for review',
                    body='Arturo sent a list. Review each amount and approve or change it.',
                    subject_es='Hay niveles de existencias bajas para revisar',
                    body_es='Arturo envió una lista. Revisa cada cantidad y apruébala o cámbiala.',
                    link='stock-levels.html')
            return dict(saved=len(amounts))

    @app.post('/stock-levels/{proposal_id}/approve')
    def approve(proposal_id: int, body: Amount, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            _, actor = person(api, cur, request, 'Michael')
            cur.execute("""UPDATE stock_level_proposals SET approved=%s,approved_by=%s,approved_at=clock_timestamp()
                           WHERE id=%s AND approved_at IS NULL RETURNING product_id""",
                        (body.amount, actor, proposal_id))
            row = cur.fetchone()
            if not row:
                conflict()
            cur.execute("""UPDATE products SET low_stock_threshold=%s
                           WHERE id=%s AND COALESCE(active,true) AND type IN %s RETURNING id""",
                        (body.amount, row['product_id'], PRODUCT_CATEGORIES))
            if not cur.fetchone():
                conflict()
            return dict(approved=proposal_id)
