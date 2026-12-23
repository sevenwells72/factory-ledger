"""Deterministic navigation for supported Office work outside chat recording."""
import re
import unicodedata
from urllib.parse import urlencode

from assistant_voice import normalize_order_code


def plain_words(text):
    return ''.join(char for char in unicodedata.normalize('NFKD', text.lower())
                   if not unicodedata.combining(char))


def customer_creation(text):
    """Recognize creation intent after the model has identified a customer name."""
    text = plain_words(text)
    creation = r'(?:add|create|register|agrega(?:r|lo|la)?|agregue|anad[ea](?:lo|la)?|anadir|crea(?:r)?|cree|registra(?:r)?)'
    explicit = re.search(r'\b(?:new customer|nuevo cliente|cliente nuevo)\b', text)
    explicit = explicit or re.search(r'\b' + creation + r'\s+(?:(?:a|an|un|el)\s+)?(?:customer|cliente)\b', text)
    return bool(explicit or customer_only(text) and re.search(r'\b' + creation + r'\b', text))


def customer_only(text):
    """A customer-only choice can finish locally; requested orders must continue."""
    return not re.search(r'\b(?:orders?|pedidos?|orden(?:es)?|cases?|cajas?|bags?|bolsas?|lb|lbs|pounds?|libras?)\b', plain_words(text))


_PAPER = r'(?:(?:bol|b\.o\.l\.|bill of lading|document|paper|printed|reference|receipt|slip)\s+)?'
NO_PAPER_NUMBER = re.compile(
    r"\b(?:no\s+" + _PAPER + r"(?:number|numero)|unnumbered|not numbered|without\s+(?:a\s+|any\s+)?" + _PAPER + r"number"
    r"|(?:does not|doesn't|did not|didn't)\s+(?:have|show|say)\s+(?:a\s+|any\s+)?" + _PAPER + r"number"
    r"|(?:is not|isn't)\s+(?:a|any)\s+" + _PAPER + r"number"
    r"|sin\s+(?:ningun\s+)?numero|no\s+(?:le\s+)?(?:tiene|hay|lleva|trae|aparece)\s+(?:ningun\s+|el\s+|un\s+)?numero)\b")
# Short answers count only right after FL asked which number is printed on the paper.
NO_NUMBER_ANSWER = re.compile(
    r"(?:no,? )?(?:no|nope|none|nothing|blank|it's blank|(?:it |there |there's |it's )(?:has |have |is )?(?:none|nothing)"
    r"|there (?:is not|isn't)(?: one| any)?|(?:it )?(?:does not|doesn't)(?: have)?(?: one| any)?"
    r"|(?:i )?(?:do not|don't) see (?:one|any|a number|any number)"
    r"|ninguno|nada|en blanco|no (?:tiene|hay|trae|lleva)(?: ninguno| uno| nada)?"
    r"|no veo (?:ninguno|uno|numero|ningun numero))")
# A number actually given wins over an earlier "no number", also when both are in one message.
NUMBER_GIVEN = re.compile(
    r"(?<!no )(?<!order )(?<!without a )\b(?:number|numero|bol)\s*(?:is|was|es|era|:)?\s*(?:the |el )?#?[a-z-]*\d"
    r"|^(?:[a-z ]+,? )?(?:it's|it is|es)\s+(?:the |el )?#?[a-z-]*\d[\w-]*$|^#?[a-z-]*\d[\w-]*$")
# A number that cannot be read in a photo may still be on the paper. So once a photo is mentioned, in any
# wording or order, only "the photo is attached" beside a plain statement about the paper itself counts.
PHOTO = re.compile(r"\b(?:photos?|pictures?|pics?|images?|scans?|camera|visible|fotos?|fotografia|imagen|imagenes|camara)\b")
PHOTO_ATTACHED = re.compile(
    r"(?:^|[,.;]\s*)(?:(?:the |my )?(?:photo|picture) is attached|i(?:'ve| have)? attached (?:the|a|my) (?:photo|picture)"
    r"|here(?:'s| is) (?:the|a|my) (?:photo|picture)|(?:la )?foto (?:esta |va )?adjunta|adjunto (?:la |una )?foto"
    r"|aqui (?:esta|va) la foto)(?=$|[,.;])")
THE_PAPER = re.compile(r"\b(?:paper|document|slip|receipt|bol|bill of lading|papel|documento|recibo|nota)\b")
PAPER_HAS_NUMBER = re.compile(
    r"\b(?:has|have|got|tiene|trae|lleva|hay|found|encontre)\s+(?:a\s+|the\s+|un\s+|el\s+)?" + _PAPER + r"(?:number|numero)\b")


def unnumbered_paper(text, asked=False):
    """True: the worker says the shipping paper has no number. False: it has one. None: not mentioned.
    `asked`: FL's last message asked for that number."""
    text = re.sub(r'\s+', ' ', plain_words(text).replace('’', "'")).strip(' .!?')
    if NUMBER_GIVEN.search(text):
        return False
    if PHOTO.search(text):
        text, asked = PHOTO_ATTACHED.sub(' ', text), False
        if PHOTO.search(text) or not THE_PAPER.search(text):
            return None
    if NO_PAPER_NUMBER.search(text) or (asked and NO_NUMBER_ANSWER.fullmatch(text)):
        return True
    return False if PAPER_HAS_NUMBER.search(text) else None


ORDER_END = {
    'cancel_order': r'cancel|cancela|cancelar|cancele|anula|anular|anule',
    'close_order': r'close|cierra|cerrar|cierre',
    'reopen_order': r're-?open|reabre|reabrir|reabra',
}


def order_end_request(text):
    """Which end of a whole order the message asks for (cancel, close or reopen), or None.

    Shipping completes an order by itself, so "ship it and close the order" is a shipment."""
    text = plain_words(normalize_order_code(text))
    for action, verbs in ORDER_END.items():
        if not re.search(r'\b(?:' + verbs + r')\b(?:\s+[\w#-]+){0,3}?\s+(?:orders?|pedidos?|orden(?:es)?|so-\d{6}-\d{3,})\b', text):
            continue
        if action == 'close_order' and re.search(r'\b(?:ship|envia|enviar|envie|despacha|despachar|despache)\b', text):
            return None
        return action
    return None


def office_handoff(text, language='en'):
    es = language == 'es'
    text = normalize_order_code(text)
    words = plain_words(text)
    create_verb = r'(?:create|add|new|crea(?:r|lo|la)?|agrega(?:r|lo|la)?|anad[ea](?:lo|la)?|anadir|nueva|nuevo|registra(?:r|lo|la)?)'
    # A customer order may mention the customer's purchase order number.
    # Keep explicit sales references on the existing sales and Office paths.
    sales = re.search(r'\b(?:so-\w+|customers?|clientes?)\b', words)
    purchase = r'(?:purchase\s+orders?|pedidos?\s+de\s+compra)\b'
    if not sales and re.search(r'\b' + purchase, words):
        if re.search(r'\b(?:' + ORDER_END['cancel_order'] + r')\b', words):
            message = ('Abra el pedido de compra y elija Cancelar pedido.' if es else
                       'Open the purchase order and choose Cancel order.')
        elif re.search(r'\b(?:change|update|modify|edit|(?:cambi|modific|edit|actualiz)(?:a|ar|e)|modifique)\b', words):
            message = ('Abra el pedido de compra y elija Editar pedido.' if es else
                       'Open the purchase order and choose Edit order.')
        elif re.search(r'\b(?:' + create_verb + r'|cree|agregue|registre)\s+'
                       r'(?:(?:a|the|un|el|una|la)\s+)?' + purchase, words):
            message = ('En Pedidos de compra, elija Nuevo pedido de compra.' if es else
                       'In Purchase orders, choose New purchase order.')
        else:
            return None
        return {'kind': 'handoff', 'message': message, 'actions': [{
            'href': '/dashboard/purchase-orders.html',
            'label': 'Pedidos de compra' if es else 'Purchase orders'}]}
    change = re.search(r'\b(change|update|modify|edit|cancel|cancela|cancelar|cancele|cambia|cambiar|cambie|modifica|modificar)\b', text, re.I)
    order = re.search(r'\bSO-\d{6}-\d{3,}\b', text, re.I)
    if change and (order or re.search(r'\b(?:order|pedido|orden)\b', text, re.I)):
        code = order[0].upper() if order else None
        action = 'cancel_order' if re.match(r'cancel', change[0], re.I) else 'update_order_line'
        params = {'action': action}
        if code:
            params['order'] = code
        message = ('Los pedidos se cambian o cancelan en la pantalla Oficina' if es else
                   'Changing or cancelling an order is done on the Office screen')
        message += (' — abra ' if es else ' — open ') + code + '.' if code else '.'
        return {'kind': 'handoff', 'message': message, 'actions': [{
            'href': '/dashboard/office.html?' + urlencode(params),
            'label': ('Abrir ' if es else 'Open ') + (code or ('Oficina' if es else 'Office'))}]}
    expected = re.search(r'\b(?:expected deliver(?:y|ies)|expected receipt|entrega esperada|entregas esperadas)\b', words)
    future = re.search(r'\b(?:is sending|will send|will deliver|is delivering|esta enviando|va a enviar|enviara|va a entregar|entregara|va a mandar|mandara)\b', words)
    goods = re.search(r'\b(?:cases?|cajas?|bags?|bolsas?|lb|lbs|pounds?|libras?|pallets?|tarimas?)\b', words)
    create = re.search(r'\b' + create_verb + r'\b', words)
    if (expected and create) or (future and goods):
        return {'kind': 'handoff', 'message': ('Cree el pedido de compra en la pantalla Oficina.' if es else
            'Create the purchase order on the Office screen.'), 'actions': [{
            'href': '/dashboard/office.html?action=create_expected_receipt',
            'label': 'Crear pedido de compra' if es else 'Create purchase order'}]}
    return None


def is_receive_continuation(text):
    return text.strip().lower().rstrip('.').replace('ú', 'u') in {
        'continue the next queued receive', 'continua la siguiente recepción pendiente',
        'continua la siguiente recepcion pendiente'}
