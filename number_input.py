"""Reject commas in numeric input without interpreting free text, lot or PO references."""
import re
from fastapi import HTTPException
from fastapi.routing import APIRoute

_NUMBER = re.compile(
    r'(?:^|_)(?:qty|quantity|pounds|lb|lbs|lb_per_unit|oz|cases|bags|boxes|batches|pans|price|amount|count|units_per_case|bags_per_case|counted|weight|cost|rate|multiplier|yield_pct)$'
)


def comma_in_number(value):
    if isinstance(value, list):
        return any(comma_in_number(item) for item in value)
    if isinstance(value, dict):
        for field, item in value.items():
            if isinstance(item, str) and ',' in item and _NUMBER.search(field):
                return True
            if isinstance(item, (dict, list)) and comma_in_number(item):
                return True
    return False


def refusal():
    return dict(error_code='NUMBER_COMMA',
                message='Not saved. Use a point for decimals (12.5) and no comma for thousands (1000).',
                message_es='No se guardó. Usa punto para decimales (12.5) y no uses comas para miles (1000).')


class NumericInputRoute(APIRoute):
    """Read the same cached JSON as FastAPI. Leave uploads and non-JSON bodies alone."""
    def get_route_handler(self):
        handler = super().get_route_handler()
        if not self.methods.intersection({'POST', 'PATCH', 'PUT'}) or not self.body_field:
            return handler

        async def checked(request):
            content = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
            if not content or content == 'application/json' or content.endswith('+json'):
                try:
                    data = await request.json()
                except ValueError:
                    return await handler(request)
                if comma_in_number(data):
                    raise HTTPException(422, detail=refusal())
            return await handler(request)

        return checked
