# Refusals on floor and office screens

A26 part 2 · Source review against `05c9bead` on December 16, 2026

Use the file and original line to trace a message back to the decision that produced it. The table in the pull request pairs each change with its replacement. These tables preserve the old wording. **EN** means the source supplies no separate Spanish string there. The Assistant may have its own translation. Names are masked. Braces indicate inserted values.

This is a source inventory. It covers the dashboard scripts, the Assistant’s answer tables, Python route errors, draft blockers, and validation helpers. Multiple routes may show the same sentence. It includes some warnings and fallback text alongside refusals so reviewers can check ambiguous cases. A message can be hidden by permissions, an inactive feature, a translation, or a screen that replaces a server error. Runtime values, browser validation, and provider responses cannot be enumerated from these files. No real sessions were used.

- **Changed** collects wording that hid the problem, the next step, or both. See the pull request for proposed English and Spanish.
- **Order review** groups order maintenance and nearby shared order messages for A53. Leave them unchanged here.
- **Parsed wording** contains phrases used by the Assistant for matching or translation. See `assistant_replies.py` and `dashboard/assistant-display.js`.
- **Other wording** includes messages already giving a next step, role and configuration notices, and secondary paths that need context to assess.
- **API or admin** includes backend details that may be replaced by a screen message or restricted by role.
- **Runtime or fragment** collects partial and composed messages and validation errors. Treat them as leads for a screen walkthrough.

## Changed (239)

| Source at base | Code or display path | English or source template | Spanish |
|---|---|---|---|
| `attachments.py L30` | ROLE_NOT_ALLOWED | Evidence requires a named actor. | EN |
| `attachments.py L44` | STORAGE_NOT_CONFIGURED | Local evidence storage is forbidden in production. | EN |
| `attachments.py L47` | STORAGE_NOT_CONFIGURED | Evidence volume must be an absolute private directory. | EN |
| `attachments.py L61` | STORAGE_FAILED | Private evidence bucket could not be created. | EN |
| `attachments.py L64` | STORAGE_NOT_PRIVATE | Evidence bucket must be private. | EN |
| `attachments.py L66` | STORAGE_FAILED | Private evidence storage is unavailable. | EN |
| `attachments.py L81` | STORAGE_FAILED | Evidence upload failed. | EN |
| `attachments.py L83` | STORAGE_FAILED | Evidence upload failed. | EN |
| `attachments.py L91` | STORAGE_FAILED | Evidence file is unavailable. | EN |
| `attachments.py L97` | STORAGE_FAILED | Evidence download failed. | EN |
| `attachments.py L100` | STORAGE_FAILED | Evidence download failed. | EN |
| `attachments.py L102` | ATTACHMENT_CORRUPT | Evidence integrity check failed. | EN |
| `attachments.py L111` | ATTACHMENT_SIZE_LIMIT | Evidence must be nonempty and at most 15 MiB. | EN |
| `attachments.py L113` | ATTACHMENT_TYPE_INVALID | Upload a JPEG, PNG, WebP or PDF with matching content type. | EN |
| `attachments.py L115` | ATTACHMENT_TYPE_INVALID | This evidence kind requires a photo. | EN |
| `attachments.py L122` | ATTACHMENT_NOT_FOUND | Upload evidence first; a reference alone is not evidence. | EN |
| `attachments.py L124` | ATTACHMENT_WRONG_ACTOR | Evidence must belong to the authenticated actor. | EN |
| `attachments.py L128` | ATTACHMENT_WRONG_CONTEXT | Evidence belongs to another ticket or exception. | EN |
| `attachments.py L130` | ATTACHMENT_KIND_INVALID | Upload the required evidence kind. | EN |
| `attachments.py L143` | ATTACHMENT_WRONG_ACTOR | You may only read your own evidence. | EN |
| `attachments.py L155` | SHIPMENT_NOT_FOUND | Shipment not found. | EN |
| `attachments.py L157` | ROLE_NOT_ALLOWED | Only the shipping actor or office/owner may attach shipment evidence. | EN |
| `attachments.py L160` | ATTACHMENT_WRONG_CONTEXT | Evidence belongs to another shipment. | EN |
| `attachments.py L210` | EXTRACTED_INVALID | Extracted information must be a JSON object. | EN |
| `attachments.py L212` | EXTRACTED_INVALID | Extracted information must be a small JSON object. | EN |
| `attachments.py L218` | ATTACHMENT_WRONG_CONTEXT | Upload only to your own ticket. | EN |
| `attachments.py L229` | ATTACHMENT_NOT_FOUND | Attachment not found. | EN |
| `coconut_choice.py L90` | COCONUT_CHOICE_NOT_ALLOWED | This recipe has no choice of coconut. | Esta receta no permite elegir el coco. |
| `coconut_choice.py L106` | DUPLICATE_INGREDIENT_LINE | Send the coconut once. | Envía el coco una sola vez. |
| `coconut_choice.py L109` | DUPLICATE_LOT_SELECTION | Select one coconut lot. | Elige un solo lote de coco. |
| `customer_tickets.py L111` | UNUSED_LOT_CONFIRMATION | Creating a customer does not use ingredient lots. | EN |
| `customer_tickets.py L113` | UNUSED_ATTACHMENT | Creating a customer does not use photo evidence. | EN |
| `customer_tickets.py L120` | ACTOR_INACTIVE | The preparing actor is no longer active. | EN |
| `customer_tickets.py L123` | DRAFT_BLOCKED | Prepare again after resolving the draft blockers. | EN |
| `dashboard/entry.js L194` | screen | A shipped lot exceeds its available lb. | Un lote enviado supera sus lb disponibles. |
| `dashboard/ledger-ticket.js L34` | screen | FL did not return a draft / FL no devolvió un borrador | EN |
| `dashboard/ledger-ticket.js L93` | screen | NOT recorded — resolve the blockers below. | NO registrado — resuelve los bloqueos abajo. |
| `dashboard/ledger-ui.js L6` | screen | Request failed | La solicitud falló |
| `dashboard/ledger-ui.js L51` | screen | Invalid entry | EN |
| `dashboard/ledger-ui.js L219` | screen | Recording is unavailable | El registro no está disponible |
| `dashboard/ledger-ui.js L259` | screen | Recording is unavailable | El registro no está disponible |
| `dashboard/notices.js L14` | screen | Notices are not switched on yet. | Los avisos aún no están activados. |
| `dashboard/purchase-requests.js L93` | screen | Purchase requests are not switched on yet. | Las solicitudes de compra aún no están activadas. |
| `dashboard/receipt.js L104` | screen | No receipt with this number | No hay recibo con este número |
| `dashboard/receipt.js L110` | screen | No receipt with this number | No hay recibo con este número |
| `dashboard/unmatched-deliveries.js L44` | screen | PO number matching is not switched on yet. | La búsqueda por número de PO aún no está activada. |
| `device_pins.py L206` | PIN_INVALID | Wrong PIN. | PIN incorrecto. |
| `device_pins.py L406` | DEVICE_NOT_FOUND | That phone is not set up (or was already removed). | Ese teléfono no está configurado (o ya fue quitado). |
| `device_pins.py L439` | PERSON_NOT_FOUND | No such person. | No existe esa persona. |
| `exceptions_enforcement.py L342` | REASON_CODE_REQUIRED | A correction needs a reason_code from the fixed list. | Una corrección necesita un reason_code de la lista fija. |
| `exceptions_enforcement.py L511` | SHORTAGE_CLOSE_REASON | Only a physical_count correction can close a shortage. | Solo una corrección por conteo físico puede cerrar un faltante. |
| `exceptions_enforcement.py L514` | COUNT_NEGATIVE | A physical count cannot leave the lot at {float(new_balance_lb)} lb. | Un conteo físico no puede dejar el lote en negativo. |
| `exceptions_enforcement.py L520` | SHORTAGE_SET_CHANGED | Name exactly the open shortages on this lot; prepare again. | Indique exactamente los faltantes abiertos de este lote; prepare de nuevo. |
| `exceptions_enforcement.py L913` | AMBIGUOUS_ATTACHMENT | Supply attachment_id or attachment_ref. | EN |
| `exceptions_enforcement.py L956` | RECEIPT_NOT_FOUND | No recorded receipt has this number. | EN |
| `exceptions_enforcement.py L990` | COUNT_REQUIRED | Resolving as 'counted' needs counted_lb: what is physically on the lot now. | Para resolver como 'contado' indique counted_lb: lo que hay físicamente en el lote. |
| `exceptions_enforcement.py L993` | LOT_REQUIRED | This exception names no lot to count. | EN |
| `exceptions_enforcement.py L999` | LOT_NOT_FOUND | The short lot is missing or merged; resolve it on the surviving lot. | EN |
| `exceptions_enforcement.py L1032` | CORRECTION_BLOCKED | The counted correction is blocked by the product rules. | EN |
| `exceptions_enforcement.py L1046` | RECEIPT_REQUIRED | Resolving as 'missing_movement' needs receipt_number: the receive/make that was never entered. | Para resolver como 'movimiento faltante' indique receipt_number del movimiento que faltaba. |
| `exceptions_enforcement.py L1245` | EXCEPTION_NOT_FOUND | No exception has this id. | EN |
| `exceptions_enforcement.py L1249` | EXCEPTION_NOT_FOUND | No exception has this id. | EN |
| `exceptions_enforcement.py L1354` | USE_APPROVE_OR_REJECT | A held correction is approved or rejected, not resolved. | EN |
| `exceptions_enforcement.py L1357` | EXCEPTION_CLOSED | Exception #{row['id']} is already {row['status']}. | EN |
| `exceptions_enforcement.py L1412` | ATTACHMENT_KIND_INVALID | BOL photo evidence is required. | EN |
| `exceptions_enforcement.py L1421` | NAMED_PERSON_REQUIRED | A hold is released by a named person, not a shared key. | EN |
| `exceptions_enforcement.py L1513` | EXCEPTION_NOT_FOUND | No exception has this id. | EN |
| `exceptions_enforcement.py L1522` | TICKET_NOT_FOUND | The held ticket is missing. | EN |
| `exceptions_enforcement.py L1532` | ACTOR_INACTIVE | This actor is no longer active. | EN |
| `exceptions_enforcement.py L1661` | TICKET_NOT_HELD | The ticket is no longer awaiting approval. | EN |
| `exceptions_enforcement.py L1664` | TICKET_PAYLOAD_MISMATCH | The held ticket no longer matches the approval request. | EN |
| `exceptions_enforcement.py L1673` | KOSHER_ATTESTATION_REQUIRED | Only the signed-in owner may attest this entry. | EN |
| `exceptions_enforcement.py L1699` | RESOLUTION_KIND_INVALID | Rejecting a held correction uses resolution_kind 'declined'. | EN |
| `exceptions_enforcement.py L1714` | TICKET_NOT_HELD | The ticket is no longer awaiting approval. | EN |
| `fl_assistant.py L175` | ASSISTANT_NOT_CONFIGURED | OpenAI is unavailable. | EN |
| `fl_assistant.py L193` | OPENAI_UNAVAILABLE | OpenAI request failed. | EN |
| `fl_assistant.py L196` | OPENAI_UNAVAILABLE | OpenAI connection failed. | EN |
| `fl_assistant.py L247` | FL_RESPONSE_INVALID | FL returned no usable response. | EN |
| `fl_assistant.py L257` | SESSION_NOT_FOUND | Chat not found for this person | Chat no encontrado para esta persona. |
| `fl_assistant.py L269` | DRAFT_NOT_FOUND | Draft not found for this person | Borrador no encontrado. |
| `fl_assistant.py L288` | ATTACHMENT_NOT_FOUND | Attachment unavailable | Adjunto no disponible. |
| `fl_assistant.py L380` | ASSISTANT_DISABLED | FL Assistant is not enabled / FL Assistant no está habilitado. | EN |
| `fl_assistant.py L1028` | TOOL_NOT_ALLOWED | No permitted FL tool completed | Ninguna herramienta FL completó. |
| `fl_assistant.py L1284` | NO_MORE_CHOICES | No more choices | No hay más opciones. |
| `fl_assistant.py L1400` | TOOL_REQUIRED | No FL tool completed. | EN |
| `fl_assistant.py L1460` | TOOL_LIMIT | Please give more precise details. | EN |
| `fl_assistant.py L1553` | ALREADY_RECORDED | This draft already has an FL receipt | Este borrador ya tiene recibo FL. |
| `fl_assistant.py L1593` | ATTACHMENT_NOT_FOUND | Attachment unavailable | Adjunto no disponible. |
| `fl_assistant.py L1610` | AUDIO_INVALID | Audio must be at most 20 MB | Audio de hasta 20 MB. |
| `formula_entry.py L157` | DUPLICATE_INGREDIENT_LINE | Send each ingredient once. | Envía cada ingrediente una sola vez. |
| `formula_entry.py L162` | DUPLICATE_BAG | Choose each bag once per ingredient. | Elige cada bolsa una sola vez por ingrediente. |
| `lot_confirmation.py L53` | LOT_CONFIRMATION_MISMATCH | The entered code does not match {label}. | El código no coincide con el lote {lot['lot_code']} de {lot['product_name']}. Revise la etiqueta. |
| `lot_confirmation.py L66` | PALLET_MOVE_REQUIRED | {label} needs a confirmed move to production within the last 24 hours. | EN |
| `lot_confirmation.py L78` | DUPLICATE_LOT_CONFIRMATION | Supply one confirmation per lot. | EN |
| `lot_confirmation.py L80` | UNUSED_LOT_CONFIRMATION | Confirm only the lots in this draft input plan. | EN |
| `lot_confirmation.py L120` | DUPLICATE_LOT_CONFIRMATION | Supply one confirmation per lot. | EN |
| `lot_confirmation.py L211` | LOT_CONFIRMATION_MISMATCH | A pallet move must record the typed or scanned lot code. | EN |
| `lot_confirmation.py L251` | DUPLICATE_EXCLUSION | Exclude each ingredient only once. | EN |
| `lot_confirmation.py L253` | SUBSTITUTION_REASON_REQUIRED | Manually excluded ingredients need a reason_code. | EN |
| `lot_confirmation.py L257` | INVALID_EXCLUSION | An excluded ingredient is not in this batch formula. | EN |
| `lot_confirmation.py L262` | SUBSTITUTION_REASON_REQUIRED | Every substitution needs a reason_code. | EN |
| `lot_confirmation.py L270` | INVALID_SUBSTITUTION | The substitute must be an active ingredient or batch product. | EN |
| `lot_confirmation.py L444` | SUPPLIER_REQUIRED | Choose a real supplier through /resolve kind=supplier. | EN |
| `lot_confirmation.py L451` | SUPPLIER_REQUIRED | Choose an active real supplier through /resolve kind=supplier; use found inventory for stock without a vendor. | EN |
| `lot_holds.py L425` | HOLD_ITEM_NOT_FOUND | No released hold has this number. | No hay una retención liberada con este número. |
| `lot_holds.py L428` | HOLD_NOT_RELEASED | This hold has not been released, so the batch is still on hold. | Esta retención no se ha liberado, así que la tanda sigue retenida. |
| `lot_holds.py L432` | HOLD_ITEM_NOT_FOUND | This review item has no hold on record. | Este elemento no tiene una retención registrada. |
| `lot_holds.py L455` | REHOLD_NOT_AVAILABLE | Putting a batch back on hold is not switched on yet (migration 112). | Volver a retener una tanda aún no está activado (migración 112). |
| `lot_holds.py L508` | REHOLD_BUSY | A Make, Pack, shipment or void on this batch is being saved right now. Nothing was changed. Try again in a minute. | Se está guardando ahora una producción, empaque, envío o anulación de esta tanda. No se cambió nada. Inténtalo de nuevo en un minuto. |
| `main.py L3852` | OCCURRED_AT_IN_FUTURE | occurred_at cannot be more than 5 minutes in the future. | EN |
| `main.py L3862` | OCCURRED_AT_BACKFILL_REQUIRED | occurred_at is more than 14 days old. Set backfill=true to record an intentional historical entry. | EN |
| `main.py L6671` | INVALID_QUANTITY | expected_qty must be a finite number &gt; 0 (lb) | EN |
| `main.py L6675` | DOCUMENT_NOT_FOUND | Purchase document {source_document_id} not found | EN |
| `main.py L6698` | INVALID_QUANTITY | expected_qty must be &gt; 0 (lb) | EN |
| `main.py L6700` | PRODUCT_REQUIRED | product_id or product_name is required | EN |
| `main.py L6707` | PRODUCT_NOT_FOUND | Product id {req.product_id} not found | EN |
| `main.py L6783` | EXPECTED_RECEIPT_NOT_FOUND | Expected receipt {expected_receipt_id} not found | EN |
| `main.py L7629` | PDF_UNREADABLE | The PDF could not be parsed: {str(exc)[:150]} | EN |
| `main.py L7635` | PDF_TOO_MANY_PAGES | PDF has {page_count} pages; limit is {extraction.MAX_PDF_PAGES} | EN |
| `main.py L7727` | EMPTY_FILE | The uploaded file is empty | EN |
| `main.py L7729` | FILE_TOO_LARGE | File exceeds the {extraction.MAX_FILE_BYTES // (1024 * 1024)} MB limit | EN |
| `main.py L7739` | UNSUPPORTED_FILE_TYPE | File content is not PNG, JPEG, or PDF (client said '{claimed}'). | EN |
| `main.py L7894` | DOCUMENT_NOT_FOUND | Purchase document {document_id} not found | EN |
| `main.py L7896` | DOCUMENT_ALREADY_APPROVED | Purchase document {document_id} is already approved | EN |
| `main.py L7925` | NO_LINES | At least one line is required | EN |
| `main.py L7933` | INVALID_QUANTITY | Line {idx}: {field_name} must be a finite number &gt; 0 | EN |
| `main.py L7959` | DOCUMENT_NOT_FOUND | Purchase document {req.document_id} not found | EN |
| `main.py L7961` | DOCUMENT_ALREADY_APPROVED | Purchase document {req.document_id} was already approved | EN |
| `main.py L7966` | DOCUMENT_NOT_EXTRACTED | Purchase document {req.document_id} has status '{doc['status']}' — approval requires a successful extraction | EN |
| `main.py L7975` | SUPPLIER_NOT_FOUND | Supplier id {req.supplier_id} not found | EN |
| `main.py L7977` | SUPPLIER_INACTIVE | Supplier '{supplier['name']}' is inactive. | EN |
| `main.py L7996` | PRODUCT_NOT_FOUND | Product id {line.product_id} not found | EN |
| `main.py L8042` | DOCUMENT_NOT_FOUND | Document not found. | EN |
| `main.py L8054` | DOCUMENT_NOT_FOUND | Purchase document {document_id} not found | EN |
| `main.py L18466` | 400 | Use lot_id alone for a batch trace | EN |
| `main.py L18470` | 400 | product_id, start_date and end_date are required | EN |
| `main.py L18472` | 400 | Date range must be ordered and at most 31 days | EN |
| `main.py L19217` | 404 | Lot '{lot_code}' not found | EN |
| `main.py L19219` | 409 | Lot code '{lot_code}' matches multiple products | EN |
| `pack_lot_list.py L162` | DUPLICATE_LOT_SELECTION | Each source lot may appear only once. | Cada lote de origen puede aparecer una sola vez. |
| `person_notices.py L549` | NOTICES_UNAVAILABLE | Notices are not switched on yet. | Los avisos aún no están activados. |
| `person_notices.py L554` | NOTICE_NOT_FOUND | That notice is not in your list. | Ese aviso no está en tu lista. |
| `person_notices.py L562` | NOTICES_UNAVAILABLE | Notices are not switched on yet. | Los avisos aún no están activados. |
| `person_notices.py L575` | NOTICES_UNAVAILABLE | Notices are not switched on yet. | Los avisos aún no están activados. |
| `purchase_requests.py L333` | PURCHASE_REQUEST_NOT_FOUND | No purchase request has that number. | Ninguna solicitud de compra tiene ese número. |
| `purchase_requests.py L353` | ORDER_PRODUCT_MISMATCH | That order is for another item. | Ese pedido es de otro artículo. |
| `purchase_requests.py L368` | PURCHASE_REQUEST_NOT_FOUND | No purchase request has that number. | Ninguna solicitud de compra tiene ese número. |
| `purchase_requests.py L374` | NOT_LINKED | This request is not linked to an order by hand. | Esta solicitud no está vinculada a mano a un pedido. |
| `purchase_requests.py L503` | PURCHASE_REQUESTS_UNAVAILABLE | Purchase requests are not switched on yet. | Las solicitudes de compra aún no están activadas. |
| `ready_check.py L120` | READY_CHECK_UNAVAILABLE | The Ready check is not switched on yet. Nothing was recorded. | La revisión de pedidos listos aún no está activada. No se registró nada. |
| `ready_check.py L125` | ORDER_NOT_FOUND | This order does not exist. | Este pedido no existe. |
| `receive_matching.py L340` | ATTACHMENT_KIND_INVALID | A photo is required. | Se requiere una foto. |
| `receive_matching.py L342` | ATTACHMENT_WRONG_CONTEXT | That photo belongs to another entry. | Esa foto pertenece a otra entrada. |
| `receive_matching.py L370` | DELIVERY_NOT_FOUND | No delivery recorded under PO matching has that number. | No hay una entrega registrada con búsqueda por PO con ese número. |
| `receive_matching.py L375` | DELIVERY_VOIDED | This delivery was voided; it cannot be linked. | Esta entrega fue anulada; no se puede vincular. |
| `receive_matching.py L378` | DELIVERY_ALREADY_MATCHED | This delivery was matched to its order at the dock. | Esta entrega ya se vinculó a su pedido en el muelle. |
| `receive_matching.py L394` | ORDER_OTHER_SUPPLIER | That order is another supplier's; it cannot take this delivery. | Ese pedido es de otro proveedor; no puede recibir esta entrega. |
| `receive_matching.py L397` | ORDER_PRODUCT_MISMATCH | That order is for another item. | Ese pedido es de otro artículo. |
| `receive_matching.py L421` | LINK_NOT_FOUND | Link not found. | Vínculo no encontrado. |
| `receive_matching.py L423` | LINK_ALREADY_UNDONE | This link was already undone. | Este vínculo ya se deshizo. |
| `receive_matching.py L658` | RECEIVE_MATCHING_UNAVAILABLE | PO number matching is not switched on yet. | La búsqueda por número de PO aún no está activada. |
| `resolution_receipts.py L71` | ACTOR_INACTIVE | This actor is no longer active. | EN |
| `resolution_receipts.py L84` | TRANSACTION_NOT_FOUND | Transaction not found. | EN |
| `resolution_receipts.py L88` | VOID_OWNER_REQUIRED | Floor may void only their own posts on the same plant day. | EN |
| `resolution_receipts.py L117` | COUNT_REQUIRED | A counted resolution needs counted_lb. | EN |
| `resolution_receipts.py L119` | LOT_REQUIRED | This exception names no lot to count. | EN |
| `resolution_receipts.py L127` | LOT_NOT_FOUND | The short lot is missing. | EN |
| `resolution_receipts.py L180` | TRANSACTION_VOIDED | This transaction is already voided. | EN |
| `resolution_receipts.py L193` | UNUSED_EVIDENCE | Resolution evidence belongs in its prepared payload. | EN |
| `shift_summary.py L1068` | ACTOR_UNKNOWN | No actor matches {raw}. | Ningún actor coincide con {raw}. |
| `shift_summary.py L1190` | ACTOR_NOT_ALLOWED | {caller.get('name')} may only view their own shift summary. | {caller.get('name')} solo puede ver su propio resumen del turno. |
| `shift_summary.py L1202` | DATE_IN_FUTURE | {day.isoformat()} is after today's plant day ({today.isoformat()}). | {day.isoformat()} es posterior al día de planta de hoy ({today.isoformat()}). |
| `shift_summary.py L1222` | OUTCOME_INVALID | outcome must be 'match' or 'discrepancy'. | outcome debe ser 'match' o 'discrepancy'. |
| `ship_tickets.py L46` | AMBIGUOUS_EVENT_TIME | Supply one event time. | EN |
| `ship_tickets.py L48` | IDS_REQUIRED | Use customer_id from /resolve. | EN |
| `ship_tickets.py L102` | SHIP_NOT_SAME_DAY | Only owner or floor may acknowledge a shipment outside the same America/New_York plant day. | EN |
| `ship_tickets.py L147` | LINE_NOT_FOUND | Line does not belong to this order. | EN |
| `ship_tickets.py L151` | UNUSED_LOT_SELECTION | Service charges do not consume lots. | EN |
| `ship_tickets.py L153` | LINE_ALREADY_FULFILLED | Line is already fulfilled. | EN |
| `ship_tickets.py L155` | QTY_EXCEEDS_REMAINING | Quantity must be positive and within the remaining order quantity. | EN |
| `ship_tickets.py L173` | SERVICE_STANDALONE_UNSUPPORTED | Service charges ship against an order. | EN |
| `ship_tickets.py L174` | ORDER_ALREADY_FULFILLED | No remaining lines to ship. | EN |
| `ship_tickets.py L225` | ROLE_NOT_ALLOWED | Only office/owner may acknowledge open sales orders. | EN |
| `ship_tickets.py L269` | SIGNING_NOT_CONFIGURED | Packing slip signing is unavailable. | EN |
| `ship_tickets.py L291` | PACKING_SLIP_SIGNATURE_INVALID | Invalid packing slip link. | EN |
| `ship_tickets.py L293` | PACKING_SLIP_SIGNATURE_INVALID | Packing slip link is invalid or expired. | EN |
| `ship_tickets.py L301` | PACKING_SLIP_SIGNATURE_INVALID | Receipt does not identify this order shipment. | EN |
| `ship_tickets.py L307` | ACTOR_INACTIVE | Preparing actor is inactive. | EN |
| `ship_tickets.py L309` | UNUSED_ATTACHMENT | Use attachment_ids for shipment evidence. | EN |
| `ship_tickets.py L315` | WARNING_NOT_ACKNOWLEDGED | Acknowledge current shipment warnings. | EN |
| `ship_tickets.py L334` | SHIPMENT_REQUIRED | Shipping must record a shipment. | EN |
| `ship_tickets.py L441` | LINE_NOT_FOUND | The order line does not match this product. | EN |
| `ship_tickets.py L473` | DUPLICATE_LINE | Supply each order line once. | EN |
| `stock_counts.py L51` | COUNT_UNAVAILABLE | Counts are not switched on yet. Nothing was recorded. | Los conteos aún no están activados. No se registró nada. |
| `stock_counts.py L146` | LOT_NOT_FOUND | This lot is missing or merged. | Este lote no existe o fue fusionado. |
| `stock_counts.py L216` | COUNT_NOT_FOUND | This count does not exist. | Este conteo no existe. |
| `stock_counts.py L235` | COUNT_NOT_FOUND | This count does not exist. | Este conteo no existe. |
| `stock_counts.py L278` | COUNT_NOT_FOUND | This count does not exist. | Este conteo no existe. |
| `stock_counts.py L280` | NOTHING_TO_REVIEW | This count has no difference to review. | Este conteo no tiene diferencia que revisar. |
| `supplier_lot_tickets.py L88` | LOT_NOT_FOUND | Lot is missing; resolve an existing lot. | EN |
| `supplier_lot_tickets.py L99` | SUPPLIER_LOT_NOT_APPLICABLE | Supplier-lot identity applies to purchased ingredients. | EN |
| `supplier_lot_tickets.py L102` | COMMINGLED_LOT_REQUIRES_REVIEW | This lot has component supplier codes; one code cannot identify all components. | EN |
| `ticket_actions.py L33` | PRODUCT_NOT_FOUND | Product is missing; resolve an active product. | EN |
| `ticket_actions.py L45` | LOT_NOT_FOUND | Lot is missing; resolve an existing lot. | EN |
| `ticket_actions.py L96` | LOT_NOT_FOUND | Lot is missing; resolve an existing lot. | EN |
| `ticket_actions.py L182` | DUPLICATE_LOT_SELECTION | Select one override lot per ingredient. | EN |
| `ticket_actions.py L192` | INVALID_OUTPUT | {p['name']} requires a positive configured batch weight. | EN |
| `ticket_actions.py L220` | UNUSED_LOT_SELECTION | An ingredient override is not part of this batch. | EN |
| `ticket_actions.py L272` | INVALID_PACK | Source and target products must differ. | EN |
| `ticket_actions.py L286` | DUPLICATE_LOT_SELECTION | Each source lot may appear only once. | EN |
| `ticket_actions.py L450` | TICKET_ACTION_UNAVAILABLE | Unsupported action. | EN |
| `ticket_actions.py L470` | INPUT_PLAN_CHANGED | The pinned input quantities do not match current requirements. | EN |
| `ticket_actions.py L501` | KOSHER_NEW_BATCH_LOT_REQUIRED | Every extra-kosher make or found entry needs a new lot and its own attestation. | EN |
| `write_tickets.py L99` | AMBIGUOUS_ATTACHMENT | Supply attachment_id or attachment_ref. | EN |
| `write_tickets.py L107` | IDS_REQUIRED | Use product_id and supplier_id from the resolution endpoints. | EN |
| `write_tickets.py L153` | AMBIGUOUS_EVENT_TIME | Supply only happened_at or occurred_at. | EN |
| `write_tickets.py L156` | IDS_REQUIRED | Use product_id from the resolution endpoints. | EN |
| `write_tickets.py L170` | AMBIGUOUS_EVENT_TIME | Supply only happened_at or occurred_at. | EN |
| `write_tickets.py L299` | AMBIGUOUS_REASON | Supply reason or reason_code, not both. | EN |
| `write_tickets.py L329` | AMBIGUOUS_ATTACHMENT | Supply attachment_id or attachment_ref. | EN |
| `write_tickets.py L405` | PRODUCT_NOT_FOUND | Product is missing or inactive; resolve an active product. | EN |
| `write_tickets.py L465` | EXPECTED_RECEIPT_NOT_OPEN | The prepared expected receipt is no longer open or no longer matches. | EN |
| `write_tickets.py L556` | RECEIPT_NOT_FOUND | No recorded receipt has this number. | EN |
| `write_tickets.py L769` | ACTOR_INACTIVE | The preparing actor is no longer active. | EN |
| `write_tickets.py L788` | DRAFT_BLOCKED | Prepare again after resolving the draft blockers. | EN |
| `write_tickets.py L1152` | TICKET_NOT_FOUND | Ticket not found. | EN |
| `write_tickets.py L1162` | TICKET_WRONG_USER | Only the preparing identity can commit this ticket. | EN |
| `write_tickets.py L1164` | TICKET_PAYLOAD_MISMATCH | The payload hash does not match the prepared draft. | EN |
| `write_tickets.py L1190` | TICKET_NOT_COMMITTABLE | Prepare a new ticket. | EN |
| `write_tickets.py L1217` | WARNING_NOT_ACKNOWLEDGED | Acknowledge the draft warnings. | Confirme las advertencias del borrador antes de registrar. |
| `write_tickets.py L1226` | UNUSED_ATTACHMENT | Use attachment_id for a correction, attachment_ids for shipments or receive photos. | EN |
| `write_tickets.py L1236` | TICKET_ACTION_UNAVAILABLE | Unsupported ticket action. | EN |
| `write_tickets.py L1239` | UNUSED_LOT_CONFIRMATION | This action does not consume ingredient lots. | EN |
| `write_tickets.py L1241` | UNUSED_ATTACHMENT | Only corrections (adjust, found) take photo evidence. | EN |
| `write_tickets.py L1276` | RECEIPT_NOT_FOUND | No ticket receipt is recorded for this transaction. | EN |
| `wrong_lot.py L133` | WRONG_LOT_UNAVAILABLE | Naming the other lot is not switched on yet. Nothing was recorded. | Indicar el otro lote aún no está activado. No se registró nada. |
| `wrong_lot.py L136` | WRONG_LOT_ONLY | The other lot and the wrong entry belong to the reason "Wrong lot used". | El otro lote y la entrada equivocada son del motivo "Lote equivocado". |
| `wrong_lot_holds.py L904` | CORRECTION_HOLD_NOT_FOUND | No hold from a wrong-lot correction has this number. | No hay una retención por corrección de lote con este número. |
| `wrong_lot_holds.py L952` | CORRECTION_HOLDS_RELEASED | Nothing from this correction is on hold anymore. Nothing was changed. | Ya no hay nada retenido por esta corrección. No se cambió nada. |

## Order review (176)

| Source at base | Code or display path | English or source template | Spanish |
|---|---|---|---|
| `assistant_replies.py L152` | ORDER_NOT_OPEN | This order is closed. Review it in Office. | Este pedido está cerrado. Revíselo en Oficina. |
| `assistant_replies.py L154` | LINE_CANCELLED | This order line was cancelled and cannot ship. | Esta línea del pedido fue cancelada y no se puede enviar. |
| `assistant_replies.py L230` | SHORTAGE_CLOSE_REASON | Para cerrar un faltante debe registrar un conteo físico. | EN |
| `dashboard/dashboard.js L2886` | screen | Couldn’t load line items. Collapse and reopen to try again. | EN |
| `dashboard/dashboard.js L3078` | ORDER_HEADER_LOCKED | The ledger has locked this order’s header. Close this edit and ask the office to update the ship-by date or notes. | EN |
| `dashboard/dashboard.js L3079` | QTY_BELOW_SHIPPED_EFFECTIVE | The quantity cannot be lower than the pounds already shipped. Check the line’s shipment total and try again. | EN |
| `dashboard/dashboard.js L3080` | INVALID_LINE_QUANTITY | Enter a line quantity greater than zero. | EN |
| `dashboard/dashboard.js L3081` | LINE_NOT_FOUND | This line changed or can no longer be edited. Refresh the order before trying again. | EN |
| `dashboard/dashboard.js L3082` | ORDER_NOT_OPEN | This order is no longer open. Refresh the order to see its current state. | EN |
| `dashboard/dashboard.js L3087` | screen | The change could not be confirmed. Refresh the order and try again. | EN |
| `dashboard/dashboard.js L3291` | screen | View only: Factory Ledger could not confirm who is signed in. Reload the page to edit. | EN |
| `dashboard/dashboard.js L3319` | Error | FL did not return a draft. | EN |
| `dashboard/dashboard.js L3322` | Error | (stop && stop.message) \|\| 'FL could not prepare this change. | EN |
| `dashboard/dashboard.js L3350` | Error | FL did not confirm the change. | EN |
| `dashboard/dashboard.js L3370` | screen | The ship-by date cannot be removed here. Choose a date. | EN |
| `dashboard/dashboard.js L3404` | screen | Price must be a valid number. | EN |
| `dashboard/dashboard.js L3410` | screen | Price cannot be blank for a line edit. | EN |
| `dashboard/office-logic.js L26` | Error | Choose a record | Elige un registro |
| `dashboard/office-logic.js L46` | Error | Nothing was changed, so there is nothing to save. | No se cambió nada, así que no hay nada que guardar. |
| `dashboard/office-logic.js L60` | Error | Unsupported action | EN |
| `dashboard/office-logic.js L65` | Error | result?.ask\|\|result?.note\|\|'Resolve the unit | Resuelve la unidad |
| `dashboard/office-logic.js L66` | Error | FL returned a different quantity / FL devolvió otra cantidad | EN |
| `dashboard/office-logic.js L83` | Error | Enter cases and lb per case | Ingresa cajones y lb por cajón |
| `dashboard/office-logic.js L85` | Error | Enter a valid expected weight | Ingresa un peso esperado válido |
| `dashboard/office.js L17` | screen | Shipped, not recorded (legacy) | EN |
| `dashboard/office.js L29` | screen | picker-missing | EN |
| `dashboard/office.js L30` | screen | picker-missing | EN |
| `dashboard/office.js L61` | problem | Choose '+en | Elige '+es |
| `dashboard/office.js L125` | t | Check the extracted quantity against the source document; enter the reviewed pounds. | Verifica la cantidad extraída contra el documento; ingresa las libras revisadas. |
| `dashboard/office.js L154` | problem | The ready-to-ship note could not be loaded. Choose the order again. | No se pudo cargar la nota de listo para enviar. Elige el pedido otra vez. |
| `dashboard/office.js L160` | notice | FL offers no close reason for this order. | FL no ofrece un motivo de cierre para este pedido. |
| `dashboard/office.js L184` | notice | Nothing on this order has shipped, so there is nothing to correct here. Use "Update order line" instead. | Nada de este pedido se ha enviado, así que aquí no hay nada que corregir. Usa "Modificar línea". |
| `dashboard/office.js L225` | problem | Choose an extracted document of this type. | Elige un documento extraído de este tipo. |
| `dashboard/office.js L271` | notice | Customer recorded. Open the receipt to check the customer, then search for it above. | Cliente registrado. Abre el recibo para verificar el cliente y búscalo arriba. |
| `dashboard/office.js L282` | notice | Finish or cancel the new customer first. | Termina o cancela el cliente nuevo primero. |
| `dashboard/office.js L293` | problem | Choose and load the sales order first. | Elige y carga el pedido primero. |
| `dashboard/office.js L294` | problem | Choose and load the sales order first. | Elige y carga el pedido primero. |
| `dashboard/office.js L295` | problem | Load and review the extracted document first. | Carga y revisa el documento primero. |
| `dashboard/office.js L296` | problem | Load the expected delivery first. | Carga la entrega esperada primero. |
| `dashboard/office.js L298` | problem | Add at least one line. | Agrega al menos una línea. |
| `dashboard/office.js L316` | problem | Attach a photo of the paperwork. | Adjunta una foto del papel. |
| `dashboard/office.js L350` | screen | Change the original (if the suggestion is wrong or missing) | EN |
| `dashboard/office.js L365` | t | when+' · by '+(order.created_by\|\|'(not recorded)') | when+' · por '+(order.created_by\|\|'(no registrado)') |
| `dashboard/office.js L418` | t | NOT CONFIRMED — the connection dropped, so '+duplicateCode+' may or may not be cancelled. Press "Check again"; it re-sends the same request and cannot cancel twice. | NO CONFIRMADO — se cortó la conexión; '+duplicateCode+' puede o no estar cancelado. Presiona "Verificar otra vez"; reenvía la misma solicitud y no puede cancelar dos veces. |
| `dashboard/office.js L432` | problem | FL did not return a draft. | FL no devolvió un borrador. |
| `dashboard/office.js L439` | problem | FL did not say which reservations the cancel releases. Nothing was cancelled. | FL no indicó qué reservas libera la cancelación. No se canceló nada. |
| `dashboard/so-list-actions.js L8` | screen | Shipped, not recorded | EN |
| `dashboard/so-list-actions.js L32` | screen | Add a note explaining why this order closed as “Shipped, not recorded” is being reopened. | EN |
| `dashboard/so-list-actions.js L35` | screen | Add a note explaining why this order is being closed as “Shipped, not recorded”. | EN |
| `dashboard/so-list-actions.js L58` | screen | This order is already closed or cancelled. Refresh the list to see its current state. | EN |
| `dashboard/so-list-actions.js L60` | t | Some pounds have already shipped, so this order cannot be cancelled. | Ya se enviaron algunas libras, así que este pedido no puede cancelarse. |
| `dashboard/so-list-actions.js L62` | t | This order has no recorded shipment, so it cannot be reopened with its saved shipped or invoiced status. Record the shipment first. | Este pedido no tiene un envío registrado, así que no puede reabrirse con su estado guardado de enviado o facturado. Registra el envío primero. |
| `dashboard/so-list-actions.js L63` | t | This order has no recorded shipment, so it cannot be closed as shipped. Record the shipment first. | Este pedido no tiene un envío registrado, así que no puede cerrarse como enviado. Registra el envío primero. |
| `dashboard/so-list-actions.js L65` | t | This order was created on or after the cutover date and cannot be reopened from “Shipped, not recorded”. | Este pedido se creó en la fecha de corte o después y no puede reabrirse desde “Enviado, no registrado”. |
| `dashboard/so-list-actions.js L66` | t | This order was created on or after the cutover date. It cannot be closed as “Shipped, not recorded”; record the shipment first. | Este pedido se creó en la fecha de corte o después. No puede cerrarse como “Enviado, no registrado”; registra el envío primero. |
| `dashboard/so-list-actions.js L69` | t | Only the owner can reopen an order closed as “Shipped, not recorded”. | Solo el propietario puede reabrir un pedido cerrado como “Enviado, no registrado”. |
| `dashboard/so-list-actions.js L70` | t | Only the owner can close an order as “Shipped, not recorded”. | Solo el propietario puede cerrar un pedido como “Enviado, no registrado”. |
| `dashboard/so-list-actions.js L76` | t | The related sales order was not found. Check its SO number and try again. | No se encontró el pedido relacionado. Revisa su número de SO e inténtalo otra vez. |
| `dashboard/so-list-actions.js L77` | t | That order is already cancelled, so it cannot be the original. Enter the SO number of the order that stays. | Ese pedido ya está cancelado, así que no puede ser el original. Ingresa el número de SO del pedido que se queda. |
| `dashboard/so-list-actions.js L83` | t | This sales order could not be found. Refresh the list and try again. | No se encontró este pedido. Actualiza la lista e inténtalo otra vez. |
| `dashboard/so-list-actions.js L84` | t | Your connection does not allow this change. Check your access and try again. | Tu conexión no permite este cambio. Revisa tu acceso e inténtalo otra vez. |
| `dashboard/so-list-actions.js L85` | t | Sales orders are temporarily unavailable. Wait a moment, then try again. | Los pedidos no están disponibles temporalmente. Espera un momento e inténtalo otra vez. |
| `dashboard/so-list-actions.js L86` | t | This order changed while you were working. Refresh the list and try again. | Este pedido cambió mientras trabajabas. Actualiza la lista e inténtalo otra vez. |
| `dashboard/so-list-actions.js L87` | t | Some details could not be accepted. Check the reason, note, and related SO, then preview again. | No se aceptaron algunos datos. Revisa el motivo, la nota y el SO relacionado, y vuelve a previsualizar. |
| `dashboard/so-list-actions.js L88` | t | The change could not be confirmed. Refresh the list before trying again. | No se pudo confirmar el cambio. Actualiza la lista antes de intentarlo otra vez. |
| `dashboard/so-list-actions.js L90` | t | The related sales order could not be checked. Check your connection and try again. | No se pudo verificar el pedido relacionado. Revisa tu conexión e inténtalo otra vez. |
| `dashboard/so-list-actions.js L91` | t | The request could not be confirmed. Check your connection and refresh the list before trying again. | No se pudo confirmar la solicitud. Revisa tu conexión y actualiza la lista antes de intentarlo otra vez. |
| `dashboard/so-list-actions.js L230` | t | Note (required) | Nota (obligatoria) |
| `dashboard/so-list-actions.js L290` | Error | Related SO lookup unavailable | EN |
| `dashboard/so-list-actions.js L304` | Error | Preview unavailable | EN |
| `dashboard/so-list-actions.js L307` | Error | Preview totals unavailable | EN |
| `dashboard/so-list-actions.js L340` | t | &#96;Order &#36;{pastFor(action)}. The list could not refresh; use Refresh to see the updated order.&#96; | &#96;Pedido &#36;{pastFor(action)}. No se pudo actualizar la lista; usa Actualizar para ver el pedido actualizado.&#96; |
| `dashboard/so-list.js L14` | screen | shipped, not recorded | EN |
| `dashboard/so-list.js L40` | screen | pallet estimate unavailable | EN |
| `dashboard/so-list.js L57` | screen | Customer not recorded | EN |
| `dashboard/so-list.js L64` | screen | Order date not recorded. | EN |
| `dashboard/so-list.js L67` | screen | reason not recorded | EN |
| `dashboard/so-list.js L81` | screen | Customer not recorded. | EN |
| `dashboard/unmatched-deliveries.js L35` | screen |  · order was already closed | EN |
| `main.py L14371` | ORDER_NOT_OPEN | Order {order_number} is '{state}' — {action} requires an open order. Reopen it first: POST /sales/orders/{order_id}/reopen | EN |
| `main.py L15480` | ORDER_NOT_FOUND | Order #{order_id} not found | EN |
| `main.py L15506` | blocker['code'] | blocker['message'] | EN |
| `main.py L15521` | NOTE_REQUIRED | A note is required to reopen an order closed as shipped_not_recorded. | EN |
| `main.py L15526` | LEGACY_CLOSE_CUTOFF | Orders created on or after the cutover date cannot be reopened from shipped_not_recorded, including by the owner. | EN |
| `main.py L15533` | blocker['code'] | blocker['message'] | EN |
| `main.py L15560` | RELATED_SO_NOT_APPLICABLE | related_so_id is only meaningful for reason {' or '.join(SO_RELATED_REQUIRED_REASONS)}, not '{reason}' | EN |
| `main.py L15571` | RELATED_SO_INVALID | related_so_id cannot be the order itself | EN |
| `main.py L15585` | RELATED_SO_NOT_FOUND | related_so_id #{related_so_id} does not exist | EN |
| `main.py L15591` | RELATED_SO_CANCELLED | Order {related['order_number']} is already cancelled, so it cannot be the original this order duplicates. Choose the order that stays. | EN |
| `main.py L15684` | CHANGED_BY_TOO_LONG | changed_by must be {SO_CHANGED_BY_MAX} characters or fewer (got {len(supplied)}); it is stored verbatim and is never truncated | EN |
| `main.py L15774` | ORDER_NOT_OPEN | Order {order['order_number']} is already '{order['state']}' — only an open order can be closed. | EN |
| `main.py L15849` | 500 | str(e) | EN |
| `main.py L15858` | ORDER_NOT_OPEN | Order {order['order_number']} is already '{order['state']}' — only an open order can be cancelled. | EN |
| `main.py L15866` | ORDER_ALREADY_SHIPPED | Order {order['order_number']} is '{order['fulfillment']}' — pounds have already shipped, so it cannot be cancelled. Close it instead: POST /sales/orders/{order_id}/close with reason 'short_closed'. | EN |
| `main.py L15941` | 500 | str(e) | EN |
| `main.py L15950` | ORDER_NOT_CLOSED | Order {order['order_number']} is '{order['state']}' — only a closed or cancelled order can be reopened. | EN |
| `main.py L16017` | 500 | str(e) | EN |
| `main.py L16654` | ORDER_ALREADY_SHIPPED | Order {order['order_number']} is '{order['fulfillment']}' — pounds have already shipped, so it cannot be cancelled. Close it instead: POST /sales/orders/{order_id}/close with reason 'short_closed'. | EN |
| `main.py L16670` | 400 | Order {order['order_number']} is '{current}' — this is a terminal status. No further status changes are allowed. | EN |
| `main.py L16674` | 400 | Invalid status transition: '{current}' → '{req.status}'. Allowed transitions from '{current}': {allowed}. | EN |
| `main.py L16774` | 500 | str(e) | EN |
| `main.py L16786` | ORDER_NOT_FOUND | Order #{order_id} not found | EN |
| `main.py L16797` | ORDER_HEADER_LOCKED | Order {order['order_number']} is '{order['status']}' — header edits only allowed when status is 'new' or 'confirmed'. | EN |
| `main.py L16821` | CUSTOMER_NOT_FOUND | Customer ID {req.customer_id} not found | EN |
| `main.py L16848` | NO_FIELDS_TO_UPDATE | No fields to update | EN |
| `main.py L16906` | error | str(e) | EN |
| `main.py L16908` | 500 | str(e) | EN |
| `main.py L16912` | 500 | str(e) | EN |
| `main.py L16933` | ORDER_LINES_LOCKED | Cannot add lines to {row['status']} order | EN |
| `main.py L16969` | CASE_WEIGHT_REQUIRED | case_weight_lb is required for '{prod_name}' when ordering in {used_unit}. No default case weight is set for this product. | EN |
| `main.py L17012` | 500 | str(e) | EN |
| `main.py L17032` | LINE_PARTLY_SHIPPED | {text} lb of this line already shipped, so the line cannot be cancelled. To stop the rest, lower its quantity to what shipped (on a line sold by the case: the whole cases that covers it). | Ya se enviaron {text} lb de esta línea, así que no se puede cancelar. Para no enviar el resto, baja la cantidad a lo enviado (en una línea por caja: las cajas enteras que lo cubren). |
| `main.py L17040` | LINE_PRICE_LOCKED_SHIPPED | {text} lb of this line already shipped at its price, so the price cannot change. | Ya se enviaron {text} lb de esta línea a su precio, así que el precio no puede cambiar. |
| `main.py L17051` | ORDER_NOT_CORRECTABLE | Order {order['order_number']} is {order['state']}, so its quantities cannot be corrected. | El pedido {order['order_number']} está cancelado, así que sus cantidades no se pueden corregir. |
| `main.py L17056` | LINE_NOT_CORRECTABLE | Only a product line that shipped can be corrected here, not a cancelled line or a service. | Aquí solo se corrige una línea de producto que ya se envió, no una línea cancelada ni un servicio. |
| `main.py L17062` | LINE_NOT_SHIPPED | Nothing of this line has shipped. Change its quantity with "Update order line" instead. | Nada de esta línea se ha enviado. Cambia la cantidad con "Modificar línea". |
| `main.py L17114` | 404 | Line not found or already fulfilled | EN |
| `main.py L17143` | CANCEL_REASON_REQUIRED | Cancel the line on the order page or in Office, where the reason is kept. Nothing was changed. | Cancela la línea en la página del pedido o en Oficina, donde se guarda el motivo. No se cambió nada. |
| `main.py L17157` | 500 | str(e) | EN |
| `main.py L17183` | LINE_NOT_FOUND | Line not found or already fulfilled/cancelled | EN |
| `main.py L17201` | 422 | Service counts cannot be edited as quantity_lb | EN |
| `main.py L17203` | INVALID_LINE_QUANTITY | quantity_lb must be greater than zero | EN |
| `main.py L17214` | QTY_BELOW_SHIPPED_EFFECTIVE | Line #{line_id} cannot be reduced below {shipped_effective} lb already shipped | EN |
| `main.py L17228` | NO_FIELDS_TO_UPDATE | Nothing to update | EN |
| `main.py L17328` | 500 | str(e) | EN |
| `main.py L17696` | 400 | Order {order['order_number']} is cancelled — cannot generate packing slip | EN |
| `order_tickets.py L72` | IDS_REQUIRED | Use customer_id from the resolution endpoint. | EN |
| `order_tickets.py L74` | SELF_REPORTED_IDENTITY_REJECTED | The person is the authenticated key; by/changed_by are not accepted. | EN |
| `order_tickets.py L93` | QUANTITY_REQUIRED | Give quantity (with unit) or quantity_lb for every line. | EN |
| `order_tickets.py L136` | CORRECTION_REASON_REQUIRED | Type why the quantity changes (at least {SHIPPED_REASON_MIN} characters). Nothing was recorded. | Escribe por qué cambia la cantidad (al menos {SHIPPED_REASON_MIN} caracteres). No se registró nada. |
| `order_tickets.py L140` | CORRECTION_PHOTO_REQUIRED | Attach a photo of the paperwork that shows the right quantity. Nothing was recorded. | Adjunta una foto del papel que muestra la cantidad correcta. No se registró nada. |
| `order_tickets.py L156` | CANCEL_REASON_REQUIRED | Type why this line is cancelled. | Escribe por qué se cancela esta línea. |
| `order_tickets.py L210` | ORDER_NOT_FOUND | Order #{order_id} not found. | EN |
| `order_tickets.py L226` | CUSTOMER_NOT_FOUND | Customer is missing; resolve an active customer. | EN |
| `order_tickets.py L228` | CUSTOMER_INACTIVE | {row['name']} is inactive; resolve an active customer. | EN |
| `order_tickets.py L254` | EXTERNAL_ORDER_REFERENCE_CONFLICT | This reference belongs to a different create request; retry the original request. | EN |
| `order_tickets.py L286` | PERSON_NOT_ALLOWED | {who} cannot correct an ordered quantity after shipping. (name) or (name) can. Nothing was recorded. | {who} no puede corregir la cantidad pedida después del envío. (name) o (name) pueden hacerlo. No se registró nada. |
| `order_tickets.py L299` | ATTACHMENT_WRONG_CONTEXT | This photo already belongs to a shipment. Upload the paperwork photo again. | Esta foto ya pertenece a un envío. Sube otra vez la foto del papel. |
| `order_tickets.py L302` | CORRECTION_PHOTO_REQUIRED | Attach a photo of the paperwork, not a PDF. | Adjunta una foto del papel, no un PDF. |
| `order_tickets.py L330` | NOTICE_NOT_RECORDED | FL could not queue the email to (name), so nothing was recorded. Try again. | FL no pudo preparar el correo para (name), así que no se registró nada. Inténtalo otra vez. |
| `order_tickets.py L347` | NOTICE_UNAVAILABLE | This correction emails (name), and his email is not set up here. Nothing was recorded. | Esta corrección le envía un correo a (name) y su correo no está configurado aquí. No se registró nada. |
| `order_tickets.py L406` | EXTERNAL_ORDER_REFERENCE_EXISTS | Order {existing['order_number']} already carries reference '{reference}' for {cust['name']}; look it up instead of creating it again. | EN |
| `order_tickets.py L423` | ORDER_LINES_LOCKED | Cannot add lines to {order['status']} order {order['order_number']}. | EN |
| `order_tickets.py L434` | LINE_NOT_FOUND | Line #{payload['line_id']} is not on order {order['order_number']}. | EN |
| `order_tickets.py L439` | QUANTITY_UNCHANGED | The order already has this quantity for the line. | El pedido ya tiene esa cantidad en la línea. |
| `order_tickets.py L447` | LINE_NOT_EDITABLE | Line #{line['id']} is already {line['line_status']}. | EN |
| `order_tickets.py L454` | CUSTOMER_REQUIRED | An order must keep its customer, so the customer cannot be cleared. Choose a customer or leave the customer field as it is. | Un pedido debe tener su cliente, así que el cliente no se puede borrar. Elige un cliente o deja el campo de cliente como está. |
| `order_tickets.py L464` | NOTES_ENGLISH_REQUIRED | The Spanish note needs the English note. Clear both notes, or keep an English note. | La nota en español necesita la nota en inglés. Borra las dos notas, o deja una nota en inglés. |
| `order_tickets.py L486` | ORDER_NOT_OPEN | Order {order['order_number']} is '{order['state']}'; ready can only be set on an open order. | EN |
| `order_tickets.py L581` | TICKET_ACTION_UNAVAILABLE | Unsupported ticket action. | EN |
| `order_tickets.py L750` | NO_PO | This order has no customer PO; it will be flagged 'No PO'. | Este pedido no tiene PO del cliente; quedará marcado 'No PO'. |
| `order_tickets.py L757` | DUPLICATE_CUSTOMER_PO | f"This customer already has order {numbers} with PO '{customer_po}'. " + ('allow_duplicate_po is set; saving anyway.' if allow_duplicate_po else 'Acknowledge DUPLICATE_CUSTOMER_PO at commit (or set allow_duplicate_po) to save anyway.') | f"Este cliente ya tiene el pedido {numbers} con PO '{customer_po}'. " + ('allow_duplicate_po está activo; se guarda igual.' if allow_duplicate_po else 'Confirme DUPLICATE_CUSTOMER_PO al registrar (o active allow_duplicate_po) para guardarlo igual.') |
| `order_tickets.py L792` | POSSIBLE_DUPLICATE | The same lines were recorded {minutes} minutes ago as {row['receipt_number']} (order {ref.get('order_number')}) by {row['operator_id']}. | Las mismas líneas se registraron hace {minutes} {'minuto' if minutes == 1 else 'minutos'} como {row['receipt_number']} (pedido {ref.get('order_number')}) por {row['operator_id']}. |
| `order_tickets.py L843` | SIMILAR_ORDER | This customer already has an order with the same products around the same date: {en}. Tick to save this one too. | Este cliente ya tiene un pedido con los mismos productos alrededor de la misma fecha: {es}. Marca la casilla para guardar este también. |
| `order_tickets.py L855` | MICHAEL_EMAILED | (name) gets an email about this correction. | (name) recibe un correo sobre esta corrección. |
| `order_tickets.py L861` | ORDERED_ABOVE_SHIPPED | f'{left} lb more than what shipped. ' + ('The order goes back to Partly shipped and FL expects the rest to ship.' if is_open else 'The order stays closed, so FL does not expect the rest to ship.') | f'{left} lb más de lo que se envió. ' + ('El pedido vuelve a Enviado en parte y FL espera que se envíe el resto.' if is_open else 'El pedido sigue cerrado, así que FL no espera que se envíe el resto.') |
| `order_tickets.py L870` | ORDERED_BELOW_SHIPPED | {over} lb less than what shipped. The shipment does not change: if it is the shipment that is wrong, stop here and ask (name). | {over} lb menos de lo que se envió. El envío no cambia: si lo que está mal es el envío, detente y pregúntale a (name). |
| `order_tickets.py L912` | UNUSED_LOT_CONFIRMATION | This action does not consume ingredient lots. | EN |
| `order_tickets.py L914` | UNUSED_ATTACHMENT | Only corrections (adjust, found) take photo evidence. | EN |
| `order_tickets.py L925` | ACTOR_INACTIVE | The preparing actor is no longer active. | EN |
| `order_tickets.py L928` | DRAFT_BLOCKED | Prepare again after resolving the draft blockers. | EN |
| `order_tickets.py L931` | ctx['blockers'][0]['code'] | ctx['blockers'][0]['message'] | EN |
| `order_tickets.py L935` | ORDER_CHANGED | The order changed after this draft was prepared. Prepare it again and read it again. | El pedido cambió después de preparar este borrador. Prepáralo otra vez y vuelve a leerlo. |
| `order_tickets.py L982` | EXTERNAL_ORDER_REFERENCE_CONFLICT | An order already has this external_order_reference. | EN |
| `order_tickets.py L989` | TICKET_STALE | Draft no longer valid; prepare again. | EN |
| `order_tickets.py L1041` | NO_FIELDS_TO_UPDATE | Give at least one header field to change. | EN |
| `order_tickets.py L1076` | DOCUMENT_ALREADY_APPROVED | Document #{payload['document_id']} was already approved. | El documento #{payload['document_id']} ya fue aprobado. |
| `order_tickets.py L1130` | ORDER_NOT_FOUND | Order #{order_id} not found. | EN |
| `order_tickets.py L1134` | ORDER_NOT_OPEN | {order['order_number']} is already {order['state']}; only an open order can be cancelled. | EN |
| `order_tickets.py L1137` | ORDER_ALREADY_SHIPPED | {order['order_number']} has recorded shipments ({_lb(order['shipped_lb'])}); an order with shipped pounds cannot be cancelled. Close it instead. | EN |
| `order_tickets.py L1154` | RELATED_SO_NOT_FOUND | Order {original} was not found. | EN |
| `order_tickets.py L1157` | RELATED_SO_INVALID | An order cannot be a duplicate of itself. Choose the order that stays. | EN |
| `order_tickets.py L1160` | RELATED_SO_CANCELLED | {chosen['order_number']} is already cancelled. Choose the order that stays. | EN |
| `order_tickets.py L1163` | DIFFERENT_CUSTOMER | {chosen['order_number']} is for {chosen['customer']}, not {order['customer']}. | EN |
| `ship_tickets.py L410` | LEGACY_CLOSE_CUTOFF | Orders created on or after the cutover date require a recorded shipment, including for the owner. | EN |
| `ship_tickets.py L412` | SHIPMENT_REQUIRED | Record a shipment before closing this order as shipped. | EN |

## Parsed wording (12)

| Source at base | Code or display path | English or source template | Spanish |
|---|---|---|---|
| `exceptions_enforcement.py L654` | INSUFFICIENT_STOCK | {source['name']} needs {total} lb and has no lot to record the shortage against; make it first. | EN |
| `main.py L1851` | LOT_PRODUCT_MISMATCH | Lot #{lot_id} does not belong to line #{line['line_id']}'s product | EN |
| `main.py L5718` | 409 | Lot code '{new_code}' normalizes to the same code as existing lot '{norm_conflict['lot_code']}' (lot id {norm_conflict['id']}) for product {product_id} — a casing/whitespace/'Lot'-suffix variant of the same code. | EN |
| `main.py L5855` | 409 | Lot code '{lot_code}' normalizes to the same code as existing lot '{twin['lot_code']}' (lot id {twin['id']}) for this product — a casing/whitespace/'Lot'-suffix variant of the same code. Use the existing lot's exact code to add to it, or a genuinely different code. | EN |
| `main.py L9600` | 400 | Case weight required. Product '{target['name']}' has no case_size_lb set. Provide case_weight_lb parameter to override. | EN |
| `pack_lot_list.py L42` | 400 | Case weight required. Product '{target['name']}' has no case_size_lb set. Provide case_weight_lb parameter to override. | EN |
| `ticket_actions.py L35` | PRODUCT_NOT_FOUND | {row['name']} is inactive; resolve an active product. | EN |
| `ticket_actions.py L49` | LOT_NOT_FOUND | {label} does not belong to {expected['name']}. | EN |
| `ticket_actions.py L100` | LOT_NOT_FOUND | {label} does not belong to {expected['name']}. | EN |
| `ticket_actions.py L138` | INSUFFICIENT_STOCK | {name} needs {api._fmt_quantity(needed)} lb and has no lot to record the shortage against; receive it first. | {name} necesita {api._fmt_quantity(needed)} lb y no tiene un lote para registrar el faltante. Registre primero la recepción. |
| `ticket_actions.py L194` | SKU_CONFIRMATION_REQUIRED | Confirm {p['name']} as the output SKU and prepare again. | EN |
| `write_tickets.py L302` | INVALID_QUANTITY | Adjustment must be nonzero. | EN |

## Other wording (864)

| Source at base | Code or display path | English or source template | Spanish |
|---|---|---|---|
| `assistant_replies.py L144` | KOSHER_BATCH_RECEIVE_REFUSED | Extra-kosher batches must be made; they cannot be received. | Las tandas extra kosher deben elaborarse; no se pueden recibir. |
| `assistant_replies.py L145` | KOSHER_ATTESTATION_REQUIRED | Extra-kosher stock needs approved packing or a found entry approved by the owner. | Las existencias extra kosher deben provenir de un empaque autorizado o de una entrada de producto encontrado aprobada por el dueño. |
| `assistant_replies.py L146` | KOSHER_BATCH_PACK_REFUSED | Make this extra-kosher batch with owner approval; packing cannot create it. | Elabore esta tanda extra kosher con aprobación del dueño; un empaque no puede crearla. |
| `assistant_replies.py L147` | KOSHER_SOURCE_REQUIRED | This product requires an extra-kosher source lot. Check the lot or make the required batch first. | Este producto requiere un lote de origen extra kosher. Revise el lote o elabore primero la tanda necesaria. |
| `assistant_replies.py L148` | LOT_KOSHER_TIER_MISMATCH | This output lot has a different kosher tier. Use a new lot. | Este lote de salida tiene una clasificación kosher diferente. Use un lote nuevo. |
| `assistant_replies.py L149` | KOSHER_NEW_BATCH_LOT_REQUIRED | This extra-kosher entry needs a new lot and owner approval. | Esta entrada extra kosher necesita un lote nuevo y la aprobación del dueño. |
| `assistant_replies.py L150` | INSUFFICIENT_STOCK | There is not enough stock for this quantity. Receive the missing stock or change the quantity. | No hay existencias suficientes para esta cantidad. Registre la recepción faltante o cambie la cantidad. |
| `assistant_replies.py L151` | ORDER_NOT_SHIPPABLE | Confirm this order in Office before shipping. | Confirme este pedido en Oficina antes de enviarlo. |
| `assistant_replies.py L153` | LINE_ALREADY_FULFILLED | This order line is already fully shipped. | Esta línea del pedido ya está completamente enviada. |
| `assistant_replies.py L155` | QTY_EXCEEDS_REMAINING | The quantity must be positive and no greater than what remains on the order. | La cantidad debe ser positiva y no superar lo que queda pendiente del pedido. |
| `assistant_replies.py L156` | PRODUCT_INACTIVE | This product is inactive. Ask the office which product to use. | Este producto está inactivo. Pregunte en la oficina qué producto debe usar. |
| `assistant_replies.py L157` | CUSTOMER_INACTIVE | This customer is inactive. Ask the owner to reactivate it. | Este cliente está inactivo. Pida al dueño que lo reactive. |
| `assistant_replies.py L158` | REASON_CODE_REQUIRED | Choose a correction reason. | Elija el motivo de la corrección. |
| `assistant_replies.py L159` | REASON_CODE_INVALID | Choose one of the listed correction reasons. | Elija uno de los motivos de corrección de la lista. |
| `assistant_replies.py L161` | CASE_SIZE_REQUIRED | Enter the weight of one case in pounds. | Escriba el peso de una caja en libras. |
| `assistant_replies.py L163` | TICKET_STALE | This draft changed. Prepare it again using the current details. | Los datos de este borrador cambiaron. Prepárelo otra vez con los datos actuales. |
| `assistant_replies.py L164` | FORBIDDEN | Your sign-in cannot record this action. Ask the office. | Su usuario no tiene permiso para registrar esta acción. Consulte en la oficina. |
| `assistant_replies.py L165` | PHYSICAL_LOT_KOSHER_REVIEW_REQUIRED | This physical lot needs review before it can be used for this product. | Este lote físico necesita revisión antes de usarse para este producto. |
| `assistant_replies.py L166` | ORDER_ALREADY_FULFILLED | This order is already fully shipped. | Este pedido ya está completamente enviado. |
| `assistant_replies.py L167` | ORDER_NOT_FOUND | I could not find that order. Give its order number. | No encontré ese pedido. Escriba su número de pedido. |
| `assistant_replies.py L168` | LOT_NOT_FOUND | I could not find that lot. Give the code on its tag. | No encontré ese lote. Escriba el código de su etiqueta. |
| `assistant_replies.py L169` | PRODUCT_NOT_FOUND | I could not find that product. Give its name, product number or SKU. | No encontré ese producto. Escriba su nombre, número de producto o SKU. |
| `assistant_replies.py L170` | RECEIVE_CORRECTION_UNAVAILABLE | This draft can no longer be changed. Look up its receipt to request a correction. | Este borrador ya no se puede cambiar. Consulte su recibo para solicitar una corrección. |
| `assistant_replies.py L171` | SUPPLIER_REQUIRED | Choose the supplier that delivered this ingredient. | Elija el proveedor que entregó este ingrediente. |
| `assistant_replies.py L172` | LOT_CONFIRMATION_MISMATCH | That tag does not match the suggested lot. Check the tag or choose Different lot. | Esa etiqueta no coincide con el lote sugerido. Revise la etiqueta o elija Otro lote. |
| `assistant_replies.py L173` | LOT_NOT_CONFIRMED | Type the last 4 characters from the tag on each bag you used. | Escriba los últimos 4 caracteres de la etiqueta de cada bolsa que usó. |
| `assistant_replies.py L174` | AMBIGUOUS_SUFFIX | That tag ending matches more than one lot. Enter the full tag code. | Esa terminación coincide con más de un lote. Escriba el código completo de la etiqueta. |
| `assistant_replies.py L175` | BOL_REQUIRED | Enter the BOL number before recording. | Escriba el número de BOL antes de registrar. |
| `assistant_replies.py L176` | SKU_CONFIRMATION_REQUIRED | Choose the product you made. | Elija el producto que elaboró. |
| `assistant_replies.py L186` | LOT_IDENTITY_REQUIRES_CORRECTION | Actualice el lote del proveedor mediante una corrección con motivo; otra recepción no cambia su identidad. | EN |
| `assistant_replies.py L187` | LOT_IDENTITY_MISMATCH | La identidad de esta entrega no coincide con el lote elegido. Use un lote nuevo para esta entrega. | EN |
| `assistant_replies.py L188` | EXPECTED_RECEIPT_NOT_OPEN | La entrega esperada ya no está abierta o ya no coincide con esta recepción. Revísela en Oficina. | EN |
| `assistant_replies.py L189` | EXPECTED_RECEIPT_NOT_FOUND | No se encontró esa entrega esperada. Revise su número en Oficina. | EN |
| `assistant_replies.py L190` | INVALID_OUTPUT | El producto no tiene un peso de tanda válido. Pida a la oficina que configure un peso mayor que cero. | EN |
| `assistant_replies.py L193` | PRIVATE_LABEL_MERGE | No se puede fusionar ni retirar un producto de marca privada. Si hubo un reempaque físico, use el motivo de reempaque. | EN |
| `assistant_replies.py L194` | RECIPE_MISSING | No hay una receta utilizable para descontar los ingredientes. Pida al dueño que restaure la receta. | EN |
| `assistant_replies.py L195` | DUPLICATE_LOT_SELECTION | El mismo lote o ingrediente se eligió más de una vez. Elija cada uno una sola vez. | EN |
| `assistant_replies.py L196` | UNUSED_LOT_SELECTION | Uno de los lotes elegidos no corresponde a los ingredientes de esta tanda. | EN |
| `assistant_replies.py L201` | INVALID_EXCLUSION | El ingrediente excluido no aparece en la receta de esta tanda. | EN |
| `assistant_replies.py L203` | INVALID_SUBSTITUTION | La sustitución no coincide con los ingredientes de la receta o con el lote elegido. Revise la sustitución. | EN |
| `assistant_replies.py L204` | ROLE_NOT_ALLOWED | Su usuario no tiene permiso para registrar esta acción. Pida ayuda a la oficina. | EN |
| `assistant_replies.py L205` | ACTOR_INACTIVE | Este usuario ya no está activo. Pida al dueño que revise su acceso. | EN |
| `assistant_replies.py L213` | CUSTOMER_NOT_FOUND | No se encontró ese cliente. Elija un cliente activo. | EN |
| `assistant_replies.py L216` | RECEIPT_NOT_FOUND | No hay un recibo registrado con ese número. Revise el número del recibo. | EN |
| `assistant_replies.py L217` | LINE_NOT_FOUND | Esa línea no pertenece al pedido elegido. Abra el pedido correcto. | EN |
| `assistant_replies.py L225` | INVALID_QUANTITY | La cantidad indicada no es válida para esta acción. Corrija la cantidad antes de registrar. | EN |
| `assistant_replies.py L228` | REASON_WORDS_REQUIRED | Diga con sus propias palabras por qué la cantidad no cuadra. | EN |
| `assistant_replies.py L229` | REASON_SIGN_MISMATCH | El motivo elegido no corresponde a agregar o quitar existencias. Elija el motivo correcto. | EN |
| `assistant_replies.py L231` | COUNT_NEGATIVE | El conteo físico no puede dejar una cantidad negativa en el lote. | EN |
| `assistant_replies.py L236` | UNUSED_ATTACHMENT | Esta foto no corresponde al tipo de entrada. Elija una foto del tipo solicitado. | EN |
| `assistant_replies.py L237` | ATTACHMENT_NOT_FOUND | No se encontró la foto adjunta. Vuelva a adjuntarla. | EN |
| `assistant_replies.py L238` | ATTACHMENT_KIND_INVALID | La foto adjunta no es del tipo requerido para esta entrada. | EN |
| `assistant_replies.py L242` | ATTACHMENT_TYPE_INVALID | El archivo no es una foto del tipo requerido. Adjunte una foto JPEG, PNG o WebP. | EN |
| `assistant_replies.py L246` | TICKET_NOT_COMMITTABLE | Este borrador ya no se puede registrar. Prepare otro borrador. | EN |
| `assistant_replies.py L248` | TICKET_PAYLOAD_MISMATCH | La confirmación no corresponde al borrador guardado. Abra el borrador actual. | EN |
| `assistant_replies.py L249` | TICKET_NOT_FOUND | No se encontró este borrador. Prepare otro borrador. | EN |
| `assistant_replies.py L250` | TICKET_ACTION_UNAVAILABLE | Esta acción no se puede registrar desde este borrador. Abra Oficina para revisarla. | EN |
| `assistant_replies.py L252` | PRODUCT_UNCERTAIN | No se pudo identificar el producto con certeza. Escriba su nombre completo o número. | EN |
| `assistant_replies.py L254` | SELF_REPORTED_IDENTITY_REJECTED | La persona que registra debe ser quien inició sesión; no se puede indicar otra persona. | EN |
| `assistant_replies.py L309` | VALIDATION_FAILED | Los datos no cumplen los requisitos para registrar | EN |
| `assistant_replies.py L311` | NOT_FOUND | No se encontró el registro indicado | EN |
| `batch_yield.py L138` | NOT_NAMED | {source['name']}: no batch lot was named, so nothing is settled. Choose the batch on the tag to finish it. | {source['name']}: no se eligió el lote, así que no se ajusta nada. Elige el lote de la etiqueta para terminarlo. |
| `batch_yield.py L181` | TOO_LARGE | {lot['product_name']} lot {lot['lot_code']}: packing {_fmt(short)} lb more than the batch has would make its yield difference {entry['difference_pct']}% of the {_fmt(entry['booked_lb'])} lb booked, over the {AUTO_LIMIT_PCT}% limit, so a shortage opens instead. | {lot['product_name']} lote {lot['lot_code']}: empacar {_fmt(short)} lb más de lo que tiene el lote deja una diferencia de {entry['difference_pct']}%, más del límite de {AUTO_LIMIT_PCT}%; se abre un faltante. |
| `batch_yield.py L192` | TOO_LARGE | {lot['product_name']} lot {lot['lot_code']}: finishing the batch now would write off {_fmt(after)} lb ({entry['difference_pct']}% of the {_fmt(entry['booked_lb'])} lb booked), more than the {AUTO_LIMIT_PCT}% limit. If more of this batch will be packed later, untick "This finishes the batch". Otherwise count the batch first. | {lot['product_name']} lote {lot['lot_code']}: terminar el lote ahora daría de baja {_fmt(after)} lb ({entry['difference_pct']}% de {_fmt(entry['booked_lb'])} lb), más del límite de {AUTO_LIMIT_PCT}%. Si se empacará más después, desmarca "Esto termina el lote"; si no, cuenta el lote primero. |
| `batch_yield.py L224` | TOO_LARGE | blockers[0]['message'] | blockers[0]['message_es'] |
| `batch_yield.py L295` | YIELD_DIFFERENCE_FOLLOWS_PACK | Transaction #{transaction_id} is the batch yield difference of pack #{row['pack_transaction_id']}; {event_type} the pack instead and this follows it. | La transacción #{transaction_id} es la diferencia de rendimiento del empaque #{row['pack_transaction_id']}; corrige el empaque y esta lo sigue. |
| `batch_yield.py L328` | BATCH_ALREADY_FINISHED | Pack #{transaction_id} settled its batch, but pack #{row['other']} has settled the same batch since. Void pack #{row['other']} first, or enter this pack again. | El empaque #{transaction_id} ajustó su lote, pero el empaque #{row['other']} lo ajustó después. Anula primero el empaque #{row['other']}, o vuelve a registrar este empaque. |
| `batch_yield.py L344` | BATCH_RESTORE_BELOW_ZERO | Restoring pack #{transaction_id} would leave batch {code} at {_fmt(after)} lb, because the batch has changed since that pack settled it. Enter the pack again instead. | Restaurar el empaque #{transaction_id} dejaría el lote {code} en {_fmt(after)} lb, porque el lote cambió desde que ese empaque lo ajustó. Vuelve a registrar el empaque. |
| `coconut_choice.py L88` | INPUT_PLAN_CHANGED | The recipe changed; prepare again. | La receta cambió; prepara de nuevo. |
| `coconut_choice.py L95` | INPUT_PLAN_CHANGED | The recipe changed; prepare again. | La receta cambió; prepara de nuevo. |
| `coconut_choice.py L103` | COCONUT_CHOICE_NOT_ALLOWED | Choose Macaroon or Medium Desiccated coconut. | Elige coco Macaroon o Medium Desiccated. |
| `customer_tickets.py L37` | CUSTOMER_NAME_REQUIRED | Enter the customer name. | EN |
| `customer_tickets.py L43` | SELF_REPORTED_IDENTITY_REJECTED | The person is the authenticated key; do not supply a creator. | EN |
| `customer_tickets.py L83` | CUSTOMER_ALREADY_EXISTS | Customer '{row['name']}' already exists (customer #{row['id']}). {advice} | f"El cliente '{row['name']}' ya existe (cliente #{row['id']}). " + ('Use este cliente.' if row['active'] else 'Pida al dueño que lo reactive.') |
| `customer_tickets.py L98` | existing['code'] | existing['message'] | EN |
| `customer_tickets.py L142` | TICKET_STALE | Draft no longer valid; prepare again. | EN |
| `dashboard/assistant-display.js L43` | choose | Factory Ledger is temporarily unavailable — try again in a minute. | Factory Ledger no está disponible temporalmente — inténtalo de nuevo en un minuto. |
| `dashboard/assistant-display.js L71` | choose | Time unavailable | Hora no disponible |
| `dashboard/assistant-display.js L80` | choose | Please add the missing details and try again. | Agrega los datos que faltan e inténtalo otra vez. |
| `dashboard/assistant-display.js L82` | choose | FL could not complete this request. | FL no pudo completar esta solicitud. |
| `dashboard/assistant-display.js L83` | choose | FL could not complete this request. | FL no pudo completar esta solicitud. |
| `dashboard/assistant-display.js L120` | choose | Quantity not supplied — check the draft | Cantidad no indicada — revisa el borrador |
| `dashboard/assistant-display.js L263` | choose | Quantity unavailable | Cantidad no disponible |
| `dashboard/counts.js L52` | t | Show only what is not reviewed | Mostrar solo lo que falta revisar |
| `dashboard/dashboard.js L2164` | showError | notes-error | Toggle failed: ' + err.message |
| `dashboard/dashboard.js L2194` | showError | notes-error | Delete failed: ' + err.message |
| `dashboard/dashboard.js L2281` | alert | Title is required | EN |
| `dashboard/dashboard.js L2315` | alert | Save failed: ' + err.message | EN |
| `dashboard/dashboard.js L2376` | Error | res.status &gt;= 500 ? "Couldn’t reach the ledger. Please try again." : res.status === 403 ? (['GET','HEAD'].includes((options.method\|\|'GET').toUpperCase())?FLDashboard.accessMessage():"You don’t have permission to make this change.") : res.status === 404 ? "This record could not be found. Refresh and try again." : "This change could not be saved. Check the details and try again. | EN |
| `dashboard/dashboard.js L2530` | showError | orders-error | EN |
| `dashboard/dashboard.js L2569` | showError | orders-error | EN |
| `dashboard/dashboard.js L2628` | showError | orders-error | Couldn’t load sales orders. Please try Refresh. |
| `dashboard/dashboard.js L2761` | showError | orders-error | EN |
| `dashboard/dashboard.js L2812` | showError | orders-error | Couldn’t save the ready-to-ship note. Please try again. |
| `dashboard/dashboard.js L2839` | showError | orders-error | Couldn’t update Ready to ship. Please try again. |
| `dashboard/dashboard.js L2920` | showError | order-detail-error | Failed to load order detail: ' + e.message |
| `dashboard/dashboard.js L3487` | Error | Another name was chosen at the top while saving, so the rest was not saved. Choose your name again and save what is left. | EN |
| `dashboard/dashboard.js L4012` | Error | Ready details unavailable | EN |
| `dashboard/dashboard.js L4036` | Error | Packing slip unavailable | EN |
| `dashboard/dashboard.js L4393` | showError | er-error | &#96;Could not open the source document: &#36;{e.message}&#96; |
| `dashboard/dashboard.js L4433` | showError | er-error | &#96;Failed to &#36;{verb.toLowerCase()} &#36;{label}: &#36;{e.message}&#96; |
| `dashboard/dashboard.js L4562` | showError | er-modal-error | EN |
| `dashboard/dashboard.js L4569` | showError | er-modal-error | Expected qty must be a positive number of pounds. |
| `dashboard/dashboard.js L4586` | showError | er-modal-error | Pick a product from the search results. |
| `dashboard/dashboard.js L4587` | showError | er-modal-error | Pick a supplier. |
| `dashboard/dashboard.js L4611` | showError | er-modal-error | EN |
| `dashboard/dashboard.js L4773` | showError | er-review-error | &#96;Matching failed: &#36;{(e.message \|\| '').slice(0, 300)} — line matches were reset; fix the connection and re-select the supplier (or press Retry matching) before approving.&#96; |
| `dashboard/dashboard.js L4963` | showError | er-review-error | &#96;Could not open the document: &#36;{err.message}&#96; |
| `dashboard/dashboard.js L5002` | showError | er-review-error | (d.detail && d.detail.message) \|\| d.message \|\| err.message |
| `dashboard/dashboard.js L5084` | showError | er-review-error | Matching is still running — one moment. |
| `dashboard/dashboard.js L5087` | showError | er-review-error | The last matching attempt failed — retry matching before approving. |
| `dashboard/dashboard.js L5089` | showError | er-review-error | Pick a supplier before approving. |
| `dashboard/dashboard.js L5093` | showError | er-review-error | Every included line needs a product and a positive expected-lb value. |
| `dashboard/dashboard.js L5128` | showError | er-review-error | d.message \|\| 'Duplicate reference — approve again to create anyway. |
| `dashboard/dashboard.js L5130` | showError | er-review-error | d.message \|\| e.message |
| `dashboard/dashboard.js L5195` | showError | er-modal-error | Expected qty must be a number \u2014 "' + e.target.value + '" is not. Enter digits only, e.g. 2000. |
| `dashboard/dashboard.js L5372` | showError | so-review-error | EN |
| `dashboard/dashboard.js L5549` | showError | so-review-error | &#96;Could not open the document: &#36;{err.message}&#96; |
| `dashboard/dashboard.js L5673` | showError | so-review-error | Matching is still running — one moment. |
| `dashboard/dashboard.js L5674` | showError | so-review-error | The last matching attempt failed — retry matching before approving. |
| `dashboard/dashboard.js L5676` | showError | so-review-error | Pick a customer before approving. |
| `dashboard/dashboard.js L5678` | showError | so-review-error | The customer PO number is required. |
| `dashboard/dashboard.js L5682` | showError | so-review-error | Every included line needs a product and a positive order-lb value. |
| `dashboard/dashboard.js L5707` | showError | orders-error | &#96;&#36;{data.order_number} created. &#36;{data.warnings.join(' ')}&#96; |
| `dashboard/dashboard.js L5715` | showError | so-review-error | d.message \|\| 'Duplicate PO — approve again to create anyway. |
| `dashboard/dashboard.js L5717` | showError | so-review-error | d.message \|\| e.message |
| `dashboard/dashboard.js L5836` | showError | supplies-inventory-error | Failed to load supplies: ' + supplyApiErrorMessage(e) |
| `dashboard/dashboard.js L6046` | showError | supply-requests-error | Failed to load supply requests: ' + supplyApiErrorMessage(e) |
| `dashboard/dashboard.js L6110` | showError | supply-requests-error | Failed to mark request done: ' + supplyApiErrorMessage(e) |
| `dashboard/dashboard.js L6156` | showError | supply-request-modal-error | Select a product or choose Product not listed. |
| `dashboard/dashboard.js L6162` | showError | supply-request-modal-error | Quantity must be greater than zero when provided. |
| `dashboard/dashboard.js L6167` | showError | supply-request-modal-error | Select who is requesting this supply. |
| `dashboard/dashboard.js L6173` | showError | supply-request-modal-error | Enter the requester name. |
| `dashboard/dashboard.js L6187` | showError | supply-request-modal-error | Enter the item name. |
| `dashboard/dashboard.js L6191` | showError | supply-request-modal-error | Enter a unit for the unlisted item. |
| `dashboard/dashboard.js L6212` | showError | supply-request-modal-error | EN |
| `dashboard/dashboard.js L6359` | Error | Dispatch checks missing | EN |
| `dashboard/entry.js L49` | problem | The search took too long. Check the connection and try again. | La búsqueda tardó demasiado. Revisa la conexión y vuelve a intentar. |
| `dashboard/entry.js L50` | t | Search failed: '+en2 | La búsqueda falló: '+es2 |
| `dashboard/entry.js L50` | t | Try again | Intentar de nuevo |
| `dashboard/entry.js L68` | problem | Choose '+en | Elige '+es |
| `dashboard/entry.js L103` | t | Removing stock: choose where it went. If it was never really on this lot, choose Wrong lot used or Data-entry error and write a note. | Para quitar inventario: elige a dónde se fue. Si en realidad nunca estuvo en este lote, elige Lote equivocado o Error de captura y escribe una nota. |
| `dashboard/entry.js L119` | t | Note (required for Other) | Nota (obligatoria para Otro) |
| `dashboard/entry.js L125` | t | No batch chosen yet. For cases, enter the baking date or choose the batch. For pouches, FL uses the oldest batch first unless you choose. | Aún no hay lote elegido. Para cajones, escribe la fecha de horneado o elige el lote. Para bolsas, FL usa primero el lote más antiguo si no eliges. |
| `dashboard/entry.js L135` | t | No batch of this product was baked that day in FL. Check the date, or choose the batch below. | En FL no hay lote de este producto horneado ese día. Revisa la fecha o elige el lote abajo. |
| `dashboard/entry.js L139` | t | That day could not be looked up. Choose the batch below. | No se pudo buscar ese día. Elige el lote abajo. |
| `dashboard/entry.js L145` | t | Recent batches could not be loaded. Use FIFO or choose a source lot below. | No se pudieron cargar los lotes recientes. Usa FIFO o elige un lote abajo. |
| `dashboard/entry.js L167` | t | lot.lot_code+' · ON HOLD — cannot ship | lot.lot_code+' · RETENIDO — no se puede enviar |
| `dashboard/entry.js L180` | t | ON HOLD, cannot ship: lot '+list+'. (name) must release it before it can ship.'+whys(false) | RETENIDO, no se puede enviar: lote '+list+'. (name) debe liberarlo antes de enviarlo.'+whys(true) |
| `dashboard/entry.js L181` | t | Available lots could not be loaded. | No se pudieron cargar los lotes disponibles. |
| `dashboard/entry.js L190` | problem | Type the lb shipped from each chosen lot'+(Number.isFinite(total)&&total&gt;0?' (total '+ui.formatNumber(total)+' lb)':'')+', or switch back to Suggested FIFO. | Escribe las lb enviadas de cada lote elegido'+(Number.isFinite(total)&&total&gt;0?' (total '+ui.formatNumber(total)+' lb)':'')+', o vuelve a FIFO sugerido. |
| `dashboard/entry.js L192` | problem | Enter positive lb for each shipped lot. | Escribe lb positivas para cada lote enviado. |
| `dashboard/entry.js L193` | problem | Choose each shipped lot once. | Elige cada lote enviado una sola vez. |
| `dashboard/entry.js L195` | problem | The shipped lot quantities must add up to the lb being shipped: lots add up to '+ui.formatNumber(sum)+' lb, shipping '+(Number.isFinite(total)?ui.formatNumber(total):'—')+' lb. | Las cantidades de los lotes deben sumar las lb del envío: los lotes suman '+ui.formatNumber(sum)+' lb, se envían '+(Number.isFinite(total)?ui.formatNumber(total):'—')+' lb. |
| `dashboard/entry.js L237` | t | Photo was not attached. Try again. | La foto no se adjuntó. Intenta de nuevo. |
| `dashboard/entry.js L255` | problem | Enter the supplier lot, or select No supplier lot number found. | Escribe el lote del proveedor o selecciona No se encontró número de lote del proveedor. |
| `dashboard/entry.js L260` | problem | Choose a reason for every substitution. | Elige un motivo para cada sustitución. |
| `dashboard/entry.js L261` | problem | Enter lb per case to use the selected batch. | Escribe lb por cajón para usar el lote seleccionado. |
| `dashboard/entry.js L261` | problem | Enter the baking date on the cases, choose the batch, or tap Use suggested FIFO. | Escribe la fecha de horneado de los cajones, elige el lote o toca Usar FIFO sugerido. |
| `dashboard/entry.js L261` | problem | Still looking for that baking date. Wait a moment and try again, or clear the date. | Todavía se busca esa fecha de horneado. Espera un momento e intenta otra vez, o borra la fecha. |
| `dashboard/entry.js L261` | problem | Type pounds for every listed lot, or leave them all blank so FL splits the total. | Escribe las libras de cada lote listado, o déjalas todas en blanco para que FL reparta el total. |
| `dashboard/entry.js L262` | problem | Attach the photo OR choose No signed copy, not both. | Adjunta la foto O elige Sin copia firmada, no ambos. |
| `dashboard/entry.js L262` | problem | Type what happened (at least 5 characters), or attach the signed paper photo. | Escribe qué pasó (al menos 5 caracteres) o adjunta la foto del papel firmado. |
| `dashboard/exceptions-guide.js L140` | LARGE_CORRECTION | A correction over 500 lb was entered without a photo before the rule changed. It waits for the owner and stock has not changed yet. New corrections are no longer held. | Se registró una corrección de más de 500 lb sin foto antes de que cambiara la regla. Espera al dueño y el inventario aún no cambia. Las correcciones nuevas ya no se retienen. |
| `dashboard/exceptions-guide.js L141` | KOSHER_ATTESTATION | An extra-kosher entry waits for the owner\'s approval. Stock has not changed yet. | Una entrada extra-kosher espera la aprobación del dueño. El inventario aún no cambia. |
| `dashboard/exceptions-guide.js L142` | LATE_ENTRY | This entry was recorded well after it happened. The owner reviews it. | Esta entrada se registró mucho después de que pasó. El dueño la revisa. |
| `dashboard/exceptions-guide.js L143` | BOL_PHOTO_MISSING | A shipment has no photo of its signed BOL yet. | Un envío aún no tiene foto de su BOL firmado. |
| `dashboard/exceptions-guide.js L144` | RECEIVE_PHOTO_MISSING | A delivery was saved without its BOL photo (or, with no paperwork, a photo of the pallet or label). Attach the photo to close it. (name), (name) or (name) may waive it instead, with a typed reason. | Una entrega se guardó sin su foto del BOL (o, sin papeles, una foto de la tarima o la etiqueta). Adjunta la foto para cerrarlo. (name), (name) o (name) pueden dispensarlo, escribiendo el motivo. |
| `dashboard/exceptions-guide.js L145` | SHIPMENT_PROOF_MISSING | A shipment has no proof photo yet. | Un envío aún no tiene foto de prueba. |
| `dashboard/exceptions-guide.js L147` | KOSHER_OVERRIDE | A batch was made or packed with a kosher override (oats or pack source). It counted in stock; the owner reviews the typed reason. | Una tanda se produjo o empacó con una excepción kosher (avena o tanda de origen). Ya cuenta en inventario; el dueño revisa el motivo escrito. |
| `dashboard/exceptions-guide.js L148` | KOSHER_OATS_HOLD | A Sunshine or Setton batch was made with oats that are not Yoshon. It was saved and counts in stock, but it is on hold and cannot ship until the owner releases it. | Una tanda Sunshine o Setton se hizo con avena que no es Yoshon. Se guardó y cuenta en inventario, pero está retenida y no se puede enviar hasta que el dueño la libere. |
| `dashboard/exceptions-guide.js L149` | LOT_REHOLD | The owner put a released batch back on hold, with a note. The batch and every lot made or packed from it cannot ship until the owner releases it again. What already shipped is listed for follow-up with the customer. | El dueño volvió a retener una tanda que se había liberado, con una nota. La tanda y todos los lotes hechos o empacados con ella no se pueden enviar hasta que el dueño la libere otra vez. Lo ya enviado aparece en la lista para hablar con el cliente. |
| `dashboard/exceptions-guide.js L150` | WRONG_LOT_HOLD | A wrong-lot correction says this batch used, or may have used, oats that are not marked Yoshon (or came from a lot on hold). The batch and everything packed from it cannot ship until the owner releases it. CERTAIN means the batch and the oats are known. ONLY POSSIBLE means something is not known, so every batch it could be is held; release the ones that are fine. Voiding the correction does not release it. | Una corrección de lote dice que esta tanda usó, o pudo usar, avena que no está marcada Yoshon (o vino de un lote retenido). La tanda y todo lo empacado con ella no se pueden enviar hasta que el dueño la libere. SEGURO significa que se saben la tanda y la avena. SOLO POSIBLE significa que falta saber algo, así que se retienen todas las tandas que podrían ser; libera las que estén bien. Anular la corrección no la libera. |
| `dashboard/exceptions-guide.js L151` | ASSISTANT_OFFLINE | The Assistant was offline. The owner reviews what happened meanwhile. | El Asistente estuvo sin conexión. El dueño revisa lo que pasó mientras tanto. |
| `dashboard/exceptions-guide.js L152` | WRONG_LOT_REVIEW | A wrong-lot correction was recorded and counts in stock, but something about it needs a look. Find out what is missing, then close it with a note. If the other lot is not known, it stays here until the correction is voided and entered again with both lots. A correction never releases a hold. | Una corrección de lote equivocado se registró y cuenta en inventario, pero algo necesita revisión. Averigua lo que falta y ciérrala con una nota. Si no se sabe cuál es el otro lote, queda aquí hasta anular la corrección y registrarla otra vez con los dos lotes. Una corrección nunca libera una retención. |
| `dashboard/exceptions-guide.js L153` | NO_SIGNED_COPY | An order was marked Shipped with no signed paper. Read what happened, follow up, then add the photo of the signed paper, or close it with a reason and a note. | Un pedido se marcó Enviado sin papel firmado. Lee qué pasó, haz seguimiento y luego agrega la foto del papel firmado, o ciérralo con un motivo y una nota. |
| `dashboard/exceptions.js L87` | t | Who is pressing this button? (required) | ¿Quién presiona este botón? (obligatorio) |
| `dashboard/exceptions.js L90` | t | Assistants: always choose the second option, never the first. Press only if (name) gave a go-ahead in chat for this specific batch or hold. Paste his exact words. | Asistentes: elijan siempre la segunda opción, nunca la primera. Presionen solo si (name) dio su autorización en el chat para esta tanda o retención específica. Peguen sus palabras exactas. |
| `dashboard/exceptions.js L91` | t | (name)'s exact go-ahead words (required) | Palabras exactas de la autorización de (name) (obligatorio) |
| `dashboard/exceptions.js L94` | problem | Choose who is pressing this button. | Elige quién presiona este botón. |
| `dashboard/exceptions.js L108` | t | Why does it go back on hold? (required) | ¿Por qué vuelve a quedar retenida? (obligatorio) |
| `dashboard/exceptions.js L114` | notice | Type why the batch goes back on hold (at least 5 characters). | Escribe por qué la tanda vuelve a quedar retenida (al menos 5 caracteres). |
| `dashboard/exceptions.js L136` | t | Why may all of these ship? (required) | ¿Por qué se puede enviar todo esto? (obligatorio) |
| `dashboard/exceptions.js L140` | notice | Type why these batches may ship (at least 5 characters). | Escribe por qué se pueden enviar estas tandas (al menos 5 caracteres). |
| `dashboard/exceptions.js L168` | t | You cannot resolve this one. The owner decides it. | No puedes resolver esta. La decide el propietario. |
| `dashboard/exceptions.js L181` | t | Why is there no signed copy? (required) | ¿Por qué no hay copia firmada? (obligatorio) |
| `dashboard/exceptions.js L194` | problem | Type why this batch may ship (at least 5 characters). | Escribe por qué se puede enviar esta tanda (al menos 5 caracteres). |
| `dashboard/fetch-timeout.js L21` | Error | The server did not respond within ' + Math.round(ms / 1000) + ' seconds. | EN |
| `dashboard/fl-assistant.js L177` | t | NOT recorded — no receipt confirmed. | NO registrado — no se confirmó un recibo. |
| `dashboard/fl-assistant.js L197` | t | Please add the missing details: | Agrega los datos que faltan: |
| `dashboard/fl-assistant.js L249` | t | Connection timed out. Please try again. | La conexión tardó demasiado. Inténtalo de nuevo. |
| `dashboard/fl-assistant.js L251` | t | Connection failed. Please try again. | La conexión falló. Inténtalo de nuevo. |
| `dashboard/fl-assistant.js L262` | notice | Your session ended. Sign in again; your saved drafts remain bound to you. | Tu sesión terminó. Inicia sesión otra vez; tus borradores siguen a tu nombre. |
| `dashboard/fl-assistant.js L372` | t | The packing slip link has expired. Open the order on the dashboard and press Packing slip. | El enlace de la hoja de empaque venció. Abre el pedido en el dashboard y pulsa Packing slip. |
| `dashboard/fl-assistant.js L399` | t | &#96;&#36;{shortage.product_name} · &#36;{shortage.lot_code}: short &#36;{display.formatQuantity(shortage.short_lb)} lb. The floor must resolve this shortage.&#96; | &#96;&#36;{shortage.product_name} · &#36;{shortage.lot_code}: faltan &#36;{display.formatQuantity(shortage.short_lb)} lb. El piso debe resolver este faltante.&#96; |
| `dashboard/fl-assistant.js L429` | t | NOT recorded. FL is holding this correction for the owner to review. | NO registrado. FL retiene esta corrección para que el dueño la revise. |
| `dashboard/fl-assistant.js L458` | t | CANNOT RECORD | NO SE PUEDE REGISTRAR |
| `dashboard/fl-assistant.js L458` | t | This entry was refused | Esta entrada fue rechazada |
| `dashboard/fl-assistant.js L466` | t | DRAFT · NOT RECORDED | BORRADOR · NO REGISTRADO |
| `dashboard/fl-assistant.js L603` | t | Cancelled · NOT recorded | Cancelado · NO registrado |
| `dashboard/fl-assistant.js L635` | t | Replaced by the corrected draft below · NOT recorded | Reemplazado por el borrador corregido abajo · NO registrado |
| `dashboard/fl-assistant.js L636` | t | Previous draft cancelled after your correction · NOT recorded | Borrador anterior cancelado después de tu corrección · NO registrado |
| `dashboard/fl-assistant.js L719` | t | CANNOT RECORD | NO SE PUEDE REGISTRAR |
| `dashboard/fl-assistant.js L719` | t | This request was refused | Esta solicitud fue rechazada |
| `dashboard/fl-assistant.js L721` | t | Update the message with the requested details. FL has not recorded this request. | Completa el mensaje con los datos solicitados. FL no ha registrado esta solicitud. |
| `dashboard/fl-assistant.js L767` | t | FL could not load the next page of today’s entries. Please try again. | FL no pudo cargar la siguiente página de las entradas de hoy. Inténtalo de nuevo. |
| `dashboard/fl-assistant.js L780` | t | Today’s entries could not load within 15 seconds. Please try again. | Las entradas de hoy no se cargaron en 15 segundos. Inténtalo de nuevo. |
| `dashboard/fl-assistant.js L782` | t | Try again | Intentar de nuevo |
| `dashboard/fl-assistant.js L828` | t | Cancelled · NOT recorded | Cancelado · NO registrado |
| `dashboard/fl-assistant.js L894` | notice | Sign out failed. Try again before handing over this device. | No se cerró la sesión. Intenta otra vez antes de entregar este dispositivo. |
| `dashboard/fl-assistant.js L933` | t | Recording is not available on this device | El registro no está disponible en este dispositivo |
| `dashboard/fl-assistant.js L942` | t | FL Assistant is not available right now | FL Assistant no está disponible ahora |
| `dashboard/fl-assistant.js L943` | notice | Factory Ledger settings could not be loaded. Refresh the page. Nothing was recorded. | No se pudo cargar la configuración de Factory Ledger. Actualiza la página. No se registró nada. |
| `dashboard/fl-assistant.js L979` | notice | pending.state === 'choose' ? t('First choose what the photo shows.', 'Primero elige qué muestra la foto.') : t('Wait until the photo says Attached ✓.', 'Espera hasta que la foto diga Adjunta ✓.') | EN |
| `dashboard/fl-assistant.js L1109` | notice | Dictation failed. Please try again or type your message. | Falló el dictado. Inténtalo de nuevo o escribe tu mensaje. |
| `dashboard/fl-assistant.js L1113` | notice | Microphone unavailable. Type your message instead. | Micrófono no disponible. Escribe tu mensaje. |
| `dashboard/key-session.js L24` | Error | FL did not confirm a session. | EN |
| `dashboard/key-session.js L70` | Error | Key sessions are unavailable. | EN |
| `dashboard/key-session.js L75` | Error | Sign-in changed. Please try again. | EN |
| `dashboard/key-session.js L79` | Error | This phone is not set up for a PIN. | EN |
| `dashboard/key-session.js L84` | Error | Sign-in changed. Please try again. | EN |
| `dashboard/key-session.js L89` | Error | This phone is not set up for a PIN. | EN |
| `dashboard/key-session.js L93` | Error | Sign-in changed. Please try again. | EN |
| `dashboard/key-session.js L98` | Error | Sign in with your personal key first. | EN |
| `dashboard/key-session.js L106` | Error | Sign in with your PIN on this phone first. | EN |
| `dashboard/key-session.js L132` | Error | Sign in with your personal key before saving. | EN |
| `dashboard/key-session.js L244` | Error | Factory Ledger settings could not be loaded. Refresh the page. Nothing was recorded. | EN |
| `dashboard/key-session.js L265` | Error | Sign-in is still loading. Please try again. | EN |
| `dashboard/key-session.js L269` | Error | Entry was not saved. Sign in to continue. | EN |
| `dashboard/ledger-ticket.js L37` | status | NOT RECORDED — the check did not finish: '+ui.errorText(error.result\|\|{detail:{message:error.message}},'en')+' Your lots and pounds are kept; try again. | NO REGISTRADO — la verificación no terminó: '+ui.errorText(error.result\|\|{detail:{message:error.message}},'es')+' Tus lotes y libras se conservan; intenta de nuevo. |
| `dashboard/ledger-ticket.js L38` | status | NOT RECORDED — FL could not prepare the draft: '+(error.transport?error.message:ui.errorText(error.result\|\|{detail:{message:error.message}},'en'))+' Your entries are kept. | NO REGISTRADO — FL no pudo preparar el borrador: '+(error.transport?error.message:ui.errorText(error.result\|\|{detail:{message:error.message}},'es'))+' Tus datos se conservan. |
| `dashboard/ledger-ticket.js L58` | t | Why is this override needed? (required — (name) is emailed) | ¿Por qué se necesita esta excepción? (obligatorio — se avisa a (name) por correo) |
| `dashboard/ledger-ticket.js L77` | status | NOT RECORDED YET — this is a draft. Inventory changes only when you tap Record. | AÚN NO REGISTRADO — esto es un borrador. El inventario cambia solo cuando tocas Registrar. |
| `dashboard/ledger-ticket.js L150` | t | Photo was not attached. Try again. | La foto no se adjuntó. Intenta de nuevo. |
| `dashboard/ledger-ticket.js L157` | status | Recording… do not close this page. | Registrando… no cierres esta página. |
| `dashboard/ledger-ticket.js L162` | notice | NOT recorded — '+ui.errorText(result,'en') | NO registrado — '+ui.errorText(result,'es') |
| `dashboard/ledger-ticket.js L162` | status | NOT RECORDED — '+ui.errorText(result,'en') | NO REGISTRADO — '+ui.errorText(result,'es') |
| `dashboard/ledger-ticket.js L163` | status | RECORDED ✓ '+result.receipt_number+' — ON HOLD: it cannot ship until (name) releases it. | REGISTRADO ✓ '+result.receipt_number+' — RETENIDO: no se puede enviar hasta que (name) lo libere. |
| `dashboard/ledger-ticket.js L168` | status | NOT CONFIRMED — FL did not answer, so this Make may or may not be recorded. Tap Record again: FL will not record the same Make twice. | SIN CONFIRMAR — FL no respondió; esta producción puede o no estar registrada. Toca Registrar otra vez: FL no registrará la misma producción dos veces. |
| `dashboard/ledger-ticket.js L170` | status | NOT RECORDED — '+ui.errorText(error.result,'en')+' Your lots and pounds are kept.'+(stale?' Tap "Check again" for a fresh draft.':'') | NO REGISTRADO — '+ui.errorText(error.result,'es')+' Tus lotes y libras se conservan.'+(stale?' Toca "Verificar otra vez" para un borrador nuevo.':'') |
| `dashboard/ledger-ui.js L67` | BOL_PHOTO_MISSING | BOL photo missing | Falta foto BOL |
| `dashboard/ledger-ui.js L67` | KOSHER_OATS_HOLD | On hold: wrong oats | Retenido: avena equivocada |
| `dashboard/ledger-ui.js L67` | LARGE_CORRECTION | Large correction — owner review | Corrección grande — revisión del dueño |
| `dashboard/ledger-ui.js L67` | NO_SIGNED_COPY | Shipped with no signed copy | Enviado sin copia firmada |
| `dashboard/ledger-ui.js L67` | RECEIVE_PHOTO_MISSING | Delivery photo missing | Falta la foto de la entrega |
| `dashboard/ledger-ui.js L67` | SHIPMENT_PROOF_MISSING | Shipment photo missing | Falta foto del envío |
| `dashboard/ledger-ui.js L67` | WRONG_LOT_HOLD | On hold: wrong-lot correction | Retenido: corrección de lote |
| `dashboard/ledger-ui.js L67` | WRONG_LOT_REVIEW | Wrong-lot correction to review | Corrección de lote por revisar |
| `dashboard/ledger-ui.js L207` | problem | Use the chosen name. | Usa el nombre elegido. |
| `dashboard/ledger-ui.js L231` | problem | Sign in before recording. | Inicia sesión antes de registrar. |
| `dashboard/lot-history.js L10` | Error | Choose a product from the inventory list. | EN |
| `dashboard/make-formula.js L18` | t | supplier lot not recorded | lote de proveedor no registrado |
| `dashboard/make-formula.js L36` | t | Rolled oats can replace missing oat bran pound for pound; the swapped pounds count toward the oat bran recipe. | La avena en hojuelas puede reemplazar el salvado de avena que falta libra por libra; esas libras cuentan para la receta del salvado. |
| `dashboard/make-formula.js L50` | t | Note (required for Other) | Nota (obligatoria para Otro) |
| `dashboard/make-formula.js L63` | t | Pounds cannot be negative — fix the amount below. Nothing is recorded until it is fixed. | Las libras no pueden ser negativas — corrige la cantidad abajo. No se registra nada hasta corregirla. |
| `dashboard/make-formula.js L107` | t | +lb.value+'" lb is not allowed: pounds cannot be negative. Enter 0 or more for this lot. | +lb.value+'" lb no es válido: las libras no pueden ser negativas. Escribe 0 o más para este lote. |
| `dashboard/make-formula.js L111` | t | Lot confirmed — pounds "'+lb.value+'" must be fixed | Lote confirmado — corrige las libras "'+lb.value+ |
| `dashboard/make-formula.js L143` | t | Pounds cannot be negative ('+ing.product_name+'). Fix the amount; nothing was changed. | Las libras no pueden ser negativas ('+ing.product_name+'). Corrige la cantidad; no se cambió nada. |
| `dashboard/notices.js L32` | notice | Could not load your notices: '+(error.message\|\|error) | No se pudieron cargar tus avisos: '+(error.message\|\|error) |
| `dashboard/notices.js L37` | notice | Could not mark it read: '+(error.message\|\|error) | No se pudo marcar como leído: '+(error.message\|\|error) |
| `dashboard/notices.js L39` | notice | Could not mark them read: '+(error.message\|\|error) | No se pudieron marcar como leídos: '+(error.message\|\|error) |
| `dashboard/person-select.js L12` | PERSON_REQUIRED | Choose your name before recording. | Elige tu nombre antes de registrar. |
| `dashboard/person-select.js L13` | PERSON_CHANGED | The operator changed while this entry was being prepared. Open the entry again. | Cambió el operador mientras se preparaba esta entrada. Abre la entrada otra vez. |
| `dashboard/person-select.js L14` | UNAVAILABLE | The page could not load. Refresh the page. | No se pudo cargar la página. Actualiza la página. |
| `dashboard/pin.js L24` | notice | Use exactly 4 digits. | Usa exactamente 4 dígitos. |
| `dashboard/pin.js L36` | t | PIN sign-in is not switched on yet. Use your personal key. | El inicio con PIN aún no está activo. Usa tu clave personal. |
| `dashboard/pin.js L49` | problem | The two PINs do not match. | Los dos PIN no coinciden. |
| `dashboard/pin.js L68` | problem | The two new PINs do not match. | Los dos PIN nuevos no coinciden. |
| `dashboard/pin.js L94` | problem | The two PINs do not match. | Los dos PIN no coinciden. |
| `dashboard/pin.js L95` | problem | Enter your personal key once more. | Escribe tu clave personal otra vez. |
| `dashboard/purchase-requests.js L46` | notice | Choose the item first. | Primero elige el artículo. |
| `dashboard/purchase-requests.js L47` | notice | How much must be more than 0, or leave it empty. | La cantidad debe ser mayor que 0, o déjala vacía. |
| `dashboard/purchase-requests.js L81` | notice | Choose the order first. | Primero elige el pedido. |
| `dashboard/purchase-requests.js L85` | notice | Type the reason (at least 5 characters). | Escribe el motivo (al menos 5 caracteres). |
| `dashboard/ready-check.js L25` | t | Answered Shipped on '+day(o.said_shipped_on)+'. The shipment is not in FL yet. Record it:  | Se respondió Enviado el '+day(o.said_shipped_on)+'. El envío aún no está en FL. Regístralo:  |
| `dashboard/receipt.js L6` | t | NOT recorded —  | NO registrado —  |
| `dashboard/receipt.js L23` | t | ON HOLD now — '+name+'lot '+h.lot_code+' cannot ship until (name) releases it. Held since '+ui.plantTime(h.held_at,'en')+'.'+(h.reason_code==='OWNER_REHOLD'?' Put back on hold by (name): '+(h.hold_note\|\|'—'):h.why?' '+h.why:'') | RETENIDO ahora — '+name+'lote '+h.lot_code+' no se puede enviar hasta que (name) lo libere. Retenido desde '+ui.plantTime(h.held_at,'es')+'.'+(h.reason_code==='OWNER_REHOLD'?' (name) la volvió a retener: '+(h.hold_note\|\|'—'):h.why_es?' '+h.why_es:'') |
| `dashboard/receipt.js L24` | t | This lot is still ON HOLD under another hold and cannot ship. | Este lote sigue RETENIDO por otra retención y no se puede enviar. |
| `dashboard/receipt.js L49` | t | Void reason: data-entry error. This removes entry # | Motivo: error de captura. Esto anula la entrada # |
| `dashboard/receipt.js L86` | Error | Could not load the next page. Try again. | No se pudo cargar la siguiente página. Inténtalo de nuevo. |
| `dashboard/receipt.js L93` | t | ON HOLD — lot '+codes+' cannot ship until (name) releases it. | RETENIDO — el lote '+codes+' no se puede enviar hasta que (name) lo libere. |
| `dashboard/receipt.js L94` | t | Try again | Intentar de nuevo |
| `dashboard/receipt.js L99` | notice | Enter a Receipt # above. | Ingresa un número de recibo arriba. |
| `dashboard/receive-extras.js L60` | t | Could not load the expected deliveries. | No se pudieron cargar las entregas esperadas. |
| `dashboard/receive-extras.js L72` | t | Could not search. Check the connection and try again. | No se pudo buscar. Revisa la conexión y vuelve a intentar. |
| `dashboard/receive-matching.js L33` | t | A photo of the BOL is required on every delivery. | Se requiere una foto del BOL en cada entrega. |
| `dashboard/receive-matching.js L39` | t | The photo will not upload: save without it (a "photo missing" item opens for you, due 23:59 today; (name) is told) | La foto no sube: guardar sin ella (se abre un pendiente de "falta foto" para ti, para las 23:59 de hoy; se avisa a (name)) |
| `dashboard/receive-matching.js L50` | t | Could not load the open orders. You can still type the PO number. | No se pudieron cargar los pedidos abiertos. Aún puedes escribir el número de PO. |
| `dashboard/runs.js L16` | PAN_YIELD_REQUIRED | This recipe has no pan yield. Choose pounds to plan this run. | EN |
| `dashboard/runs.js L17` | CASE_WEIGHT_REQUIRED | This product has no case weight. Choose pounds to plan this run. | EN |
| `dashboard/runs.js L18` | PRODUCT_NOT_SCHEDULABLE | This product cannot be scheduled. Choose an active product allowed for this run type. | EN |
| `dashboard/runs.js L19` | PRODUCT_NOT_FOUND | This product is no longer available. Search for another product. | EN |
| `dashboard/runs.js L20` | PRODUCTION_LINE_NOT_FOUND | That production line was not found. Check the line number or leave it blank. | EN |
| `dashboard/runs.js L21` | INVALID_QUANTITY | Enter a positive quantity; pans must be whole numbers. | EN |
| `dashboard/runs.js L22` | INVALID_DATE | Choose a valid planned date. | EN |
| `dashboard/runs.js L22` | INVALID_UNIT | Choose a unit allowed for this run type. | EN |
| `dashboard/runs.js L23` | INVALID_STATUS | Choose a valid run status. | EN |
| `dashboard/runs.js L23` | INVALID_STATUS_TRANSITION | Only planned and in-progress runs can be edited here. | EN |
| `dashboard/runs.js L24` | RUN_NOT_FOUND | This run could not be found. Close this panel and reload the week. | EN |
| `dashboard/runs.js L25` | RUN_NOT_EDITABLE | This run has already ended. Close this panel and reload the week. | EN |
| `dashboard/runs.js L26` | RUN_NOT_ACTIVE | This run has already ended. Close this panel and reload the week. | EN |
| `dashboard/runs.js L28` | ORDER_NOT_OPEN | This order is no longer open. Remove its coverage and reload the available lines. | EN |
| `dashboard/runs.js L30` | LINE_NOT_FOUND | This order line could not be found. Remove its coverage and reload the available lines. | EN |
| `dashboard/runs.js L32` | SERVICE_LINE_NOT_COVERABLE | Service items cannot be covered by production. | EN |
| `dashboard/runs.js L33` | COVERAGE_EXCEEDS_REMAINING | Coverage is greater than this line still needs. Reduce its covered pounds. | EN |
| `dashboard/runs.js L34` | DUPLICATE_LINE | Each order line can appear only once. | EN |
| `dashboard/runs.js L40` | Error | errors[detail.error_code] \|\| (response.status===401\|\|response.status===403?'Access is unavailable. Contact the dashboard administrator.':'Could not reach the ledger. Please try again.') | EN |
| `dashboard/runs.js L42` | Error | Could not reach the ledger. Please try again. | EN |
| `dashboard/shell.js L65` | Error | Search unavailable | EN |
| `dashboard/shift-summary.js L217` | t | Recording is not available: settings could not be loaded. Refresh the page. | El registro no está disponible: no se pudo cargar la configuración. Actualiza la página. |
| `dashboard/shift-summary.js L244` | t | This page points at a different Factory Ledger address, so your name cannot be used here. Nothing was sent. | Esta página apunta a otra dirección de Factory Ledger; tu nombre no se puede usar aquí. No se envió nada. |
| `dashboard/shift-summary.js L345` | notice | The summary changed since it was shown — review it and confirm again. | El resumen cambió desde que se mostró — revísalo y confirma otra vez. |
| `dashboard/shift-summary.js L353` | t | What is missing? (required) | ¿Qué falta? (obligatorio) |
| `dashboard/shift-summary.js L374` | notice | Sign out failed. Try again before handing over this device. | No se pudo cerrar la sesión. Inténtalo otra vez antes de entregar este dispositivo. |
| `dashboard/shift-summary.js L420` | notice | Enter your key or choose read-only. | Escribe tu clave o elige solo lectura. |
| `dashboard/shift-summary.js L437` | notice | The day or the person changed — open the notes again. | Cambió el día o la persona — abre las notas otra vez. |
| `dashboard/shift-summary.js L439` | notice | Say what is missing so the owner can act on it. | Indica qué falta para que el dueño pueda actuar. |
| `dashboard/shift-summary.js L453` | notice | Factory Ledger settings could not be loaded. Refresh the page. Nothing was recorded. | No se pudo cargar la configuración de Factory Ledger. Actualiza la página. No se registró nada. |
| `dashboard/staff-access.js L32` | t | Deactivated: cannot sign in with a key or a PIN. | Desactivado: no puede iniciar sesión con clave ni PIN. |
| `dashboard/staff-access.js L60` | t | &#96;Reactivate &#36;{person.name}? Their personal key works again; phones must be set up again.&#96; | &#96;¿Reactivar a &#36;{person.name}? Su clave personal vuelve a funcionar; los teléfonos se configuran de nuevo.&#96; |
| `dashboard/staff-access.js L74` | t | The list of people is not set up correctly, so nobody can record by name yet. | La lista de personas no está bien configurada; nadie puede registrar por nombre todavía. |
| `dashboard/staff-access.js L75` | t | not available | no disponible |
| `dashboard/staff-access.js L107` | t | PIN sign-in is not switched on. | El inicio con PIN no está activo. |
| `dashboard/unmatched-deliveries.js L31` | notice | Choose the order first. | Primero elige el pedido. |
| `dashboard/unmatched-deliveries.js L42` | notice | Type why the link was wrong (at least 5 characters). | Escribe por qué el vínculo estaba mal (al menos 5 caracteres). |
| `dashboard/wrong-lot.js L16` | t | I do not know the other lot. Save it, and it goes on the review list. | No sé cuál es el otro lote. Guárdalo, y pasa a la lista de revisión. |
| `dashboard/wrong-lot.js L37` | t | The list could not be loaded. You can still save with Not sure. | No se pudo cargar la lista. Aún puedes guardar con No estoy seguro. |
| `dashboard/wrong-lot.js L46` | t | Lot '+code+' was recorded by mistake and gets '+lb+' back. FL takes the same '+lb+' from the lot that was really used, in this same entry. Do not enter the second side again. | El lote '+code+' se registró por error y recupera '+lb+'. FL toma las mismas '+lb+' del lote que se usó realmente, en esta misma entrada. No registres el segundo lado otra vez. |
| `dashboard/wrong-lot.js L48` | t | Lot '+code+' loses '+lb+'. FL gives the same '+lb+' back to the lot recorded by mistake, in this same entry. Do not enter the second side again. | El lote '+code+' pierde '+lb+'. FL devuelve las mismas '+lb+' al lote registrado por error, en esta misma entrada. No registres el segundo lado otra vez. |
| `dashboard/wrong-lot.js L53` | problem | Choose the other lot, or tick "I do not know the other lot". | Elige el otro lote, o marca "No sé cuál es el otro lote". |
| `dashboard/wrong-lot.js L54` | problem | The other lot must be a different lot. | El otro lote debe ser un lote diferente. |
| `dashboard/wrong-lot.js L70` | t | Total stock does not change. The second side must not be entered again. | El inventario total no cambia. El segundo lado no se debe registrar otra vez. |
| `dashboard/wrong-lot.js L71` | t | Both sides are recorded. Do not enter the second side again. | Los dos lados están registrados. No registres el segundo lado otra vez. |
| `dashboard/wrong-lot.js L72` | t | The other lot is not known. Only lot '+(info.recorded_lot_code\|\|info.used_lot_code)+' changes. | No se sabe cuál es el otro lote. Solo cambia el lote '+(info.recorded_lot_code\|\|info.used_lot_code)+'. |
| `device_pins.py L86` | PIN_FORMAT | Use exactly 4 digits. | Usa exactamente 4 dígitos. |
| `device_pins.py L165` | PIN_RATE_LIMITED | Too many sign-in attempts from unrecognised phones. Try again later. | Demasiados intentos desde teléfonos no reconocidos. Intenta más tarde. |
| `device_pins.py L168` | DEVICE_NOT_RECOGNIZED | This phone is not set up for a PIN. Sign in with your personal key. | Este teléfono no tiene PIN. Inicia sesión con tu clave personal. |
| `device_pins.py L176` | PIN_BLOCKED | Too many wrong PINs. Ask the owner to reset your PIN. | Demasiados PIN incorrectos. Pide al dueño que restablezca tu PIN. |
| `device_pins.py L180` | PIN_LOCKED | Too many wrong PINs on this phone. Try again in {(wait + 59) // 60} minutes. | Demasiados PIN incorrectos en este teléfono. Intenta en {(wait + 59) // 60} minutos. |
| `device_pins.py L184` | PIN_RESET_REQUIRED | 'Your PIN was reset. Open My PIN to choose a new one.' if reset_open else 'Your PIN reset has expired. Ask the owner to reset it again, or sign in with your personal key.' | 'Tu PIN fue restablecido. Abre Mi PIN para elegir uno nuevo.' if reset_open else 'El restablecimiento venció. Pide al dueño que lo haga otra vez, o usa tu clave personal.' |
| `device_pins.py L201` | PIN_BLOCKED | Too many wrong PINs. Ask the owner to reset your PIN. | Demasiados PIN incorrectos. Pide al dueño que restablezca tu PIN. |
| `device_pins.py L204` | PIN_LOCKED | Too many wrong PINs on this phone. Try again in {LOCK_MINUTES} minutes. | Demasiados PIN incorrectos en este teléfono. Intenta en {LOCK_MINUTES} minutos. |
| `device_pins.py L231` | 404 | Not found | EN |
| `device_pins.py L237` | SESSION_REQUIRED | Sign in first. | Inicia sesión primero. |
| `device_pins.py L242` | OWNER_REQUIRED | Only the owner can manage staff phones. | Solo el dueño puede administrar los teléfonos del personal. |
| `device_pins.py L250` | PERSONAL_KEY_REQUIRED | Set up a phone after signing in with your personal key. | Configura un teléfono después de iniciar sesión con tu clave personal. |
| `device_pins.py L257` | LABEL_REQUIRED | Name this phone. | Ponle nombre a este teléfono. |
| `device_pins.py L265` | SESSION_RATE_LIMITED | Too many sign-in attempts. Try again later. | Demasiados intentos. Intenta más tarde. |
| `device_pins.py L273` | ACTOR_KEY_INVALID | Enter your own personal key to set up this phone. | Escribe tu propia clave personal para configurar este teléfono. |
| `device_pins.py L290` | DEVICE_LIMIT | {person['name']} already has {MAX_DEVICES} phones set up. Ask the owner to remove one. | {person['name']} ya tiene {MAX_DEVICES} teléfonos. Pide al dueño que quite uno. |
| `device_pins.py L329` | PIN_RESET_NOT_OPEN | This phone has no open PIN reset. Ask the owner. | Este teléfono no tiene un restablecimiento abierto. Pide al dueño. |
| `device_pins.py L351` | DEVICE_SESSION_REQUIRED | Sign in with your PIN on this phone to change it. | Inicia sesión con tu PIN en este teléfono para cambiarlo. |
| `device_pins.py L400` | OWNER_PROTECTED | Owner accounts are not changed here. | Las cuentas de dueño no se cambian aquí. |
| `device_pins.py L434` | NOT_YOURSELF | You cannot change your own access here. | No puedes cambiar tu propio acceso aquí. |
| `device_pins.py L441` | OWNER_PROTECTED | Owner accounts are not changed here. | Las cuentas de dueño no se cambian aquí. |
| `exceptions_enforcement.py L267` | SALES_ORDER_REQUIRED | {reason['label_en']} needs the sales order it shipped on. | {reason['label_es']} necesita el pedido de venta con el que se envió. |
| `exceptions_enforcement.py L274` | SALES_ORDER_NOT_FOUND | No sales order has this id; pick the order it shipped on. | Ningún pedido de venta tiene ese id; elige el pedido con el que se envió. |
| `exceptions_enforcement.py L278` | SALES_ORDER_CANCELLED | {order['order_number']} is cancelled; pick the order it shipped on. | {order['order_number']} está cancelado; elige el pedido con el que se envió. |
| `exceptions_enforcement.py L302` | REASON_WORDS_REQUIRED | Say why the amount is off, in your own words (a few words at least). | Di por qué la cantidad no cuadra, con tus propias palabras (al menos unas palabras). |
| `exceptions_enforcement.py L339` | REASON_CODE_REQUIRED | Removing stock needs a reason that says where it went. | Para quitar inventario elige un motivo que diga a dónde se fue. |
| `exceptions_enforcement.py L347` | REASON_CODE_INVALID | This reason belongs to a counted amount. Use Count. | Este motivo es de una cantidad contada. Usa Contar. |
| `exceptions_enforcement.py L352` | USE_RECEIVE | This is a delivery; record it on Receive. | Esto es una entrega; regístrala en Recibir. |
| `exceptions_enforcement.py L366` | REASON_CODE_INVALID | {label} is not a correction reason for {source}; use one of the fixed list. | {label} no es un motivo de corrección para {source}; use uno de la lista fija. |
| `exceptions_enforcement.py L371` | REASON_CODE_INVALID | Choose where this stock came from. Unknown stock goes through Found as a new lot. | Elige de dónde vino el inventario. El inventario desconocido entra por Encontrado como lote nuevo. |
| `exceptions_enforcement.py L374` | REASON_CODE_INVALID | {row['label_en']} cannot explain a removal. Choose where the stock went, or Wrong lot used / Data-entry error. | {row['label_es']} no explica una salida. Elige a dónde se fue el inventario, o Lote equivocado / Error de captura. |
| `exceptions_enforcement.py L384` | NOTE_REQUIRED | {row['label_en']} needs a note saying what happened. | {row['label_es']} necesita una nota que explique qué pasó. |
| `exceptions_enforcement.py L389` | REASON_SIGN_MISMATCH | {row['label_en']} only adds stock; this correction removes {abs(float(delta_lb))}. | {row['label_es']} solo agrega inventario. |
| `exceptions_enforcement.py L392` | REASON_SIGN_MISMATCH | {row['label_en']} only removes stock; this correction adds {float(delta_lb)}. | {row['label_es']} solo quita inventario. |
| `exceptions_enforcement.py L403` | SALES_ORDER_NOT_APPLICABLE | {row['label_en']} does not take a sales order; name one only for stock that shipped. | {row['label_es']} no lleva pedido de venta; indícalo solo si el inventario se envió. |
| `exceptions_enforcement.py L557` | SHORTAGE_SET_CHANGED | Shortage #{exception_id} is no longer open; prepare again. | EN |
| `exceptions_enforcement.py L589` | SHORTAGE_OPEN_RESOLVE_INSTEAD | Shortage #{row['id']} is open on this stock; resolve it (count, missing movement or void) instead of adding inventory. | El faltante #{row['id']} está abierto; resuélvalo en vez de agregar inventario. |
| `exceptions_enforcement.py L644` | LOT_NOT_FOUND | {source['name']} lot {entry.get('lot_code')} is missing; resolve an existing lot. | EN |
| `exceptions_enforcement.py L760` | PHOTO_REQUIRED | Corrections over {int(LARGE_CORRECTION_LB)} lb need a photo. Nothing was posted; the entry is held for the owner to approve, or commit again with attachment_ref. | Las correcciones de más de {int(LARGE_CORRECTION_LB)} lb necesitan foto. No se registró nada; queda en espera de la aprobación del dueño, o vuelva a confirmar con attachment_ref. |
| `exceptions_enforcement.py L1016` | PHOTO_REQUIRED | The counted correction is {abs(delta)} lb, over {int(LARGE_CORRECTION_LB)} lb: attach a photo (attachment_ref). | La corrección contada es de {abs(delta)} lb, más de {int(LARGE_CORRECTION_LB)} lb: adjunte foto. |
| `exceptions_enforcement.py L1078` | RECEIPT_NOT_MATCHING | f"Receipt {body.receipt_number} does not explain shortage #{row['id']}: " + '; '.join(problems) + '.' | El recibo {body.receipt_number} no explica el faltante #{row['id']}. |
| `exceptions_enforcement.py L1106` | POSTING_STILL_EFFECTIVE | The short posting (transaction {row['transaction_id']}) is {status or 'unknown'}, not voided; void it first. | El registro con faltante no está anulado; anúlelo primero. |
| `exceptions_enforcement.py L1115` | UNVERIFIED_NOTE_ONLY | Resolving without a count takes only a note. To record a count use 'counted'; to link a receipt use 'missing_movement'. | Resolver sin conteo solo lleva una nota. Para un conteo use 'contado'; para vincular un recibo use 'movimiento faltante'. |
| `exceptions_enforcement.py L1133` | UNVERIFIED_CLOSE_UNAVAILABLE | Resolving without a count is not switched on yet (migration 092); nothing was recorded. Tell the office. | Resolver sin conteo aún no está activado (migración 092); no se registró nada. Avisa a la oficina. |
| `exceptions_enforcement.py L1144` | LOT_NOT_IDENTIFIED | 'Identify the lot first (supplier lot); it is still ' + (status or 'unknown') + '.' | Identifique el lote primero. |
| `exceptions_enforcement.py L1303` | WAIVE_REASON_REQUIRED | Type why the photo is being waived (at least {WAIVER_REASON_MIN} characters). Nothing was changed. | EN |
| `exceptions_enforcement.py L1314` | REASON_NOT_USED | A set reason is only used to close "No signed copy" without a photo. | EN |
| `exceptions_enforcement.py L1317` | NO_SIGNED_COPY_REASON_REQUIRED | Choose why there is no signed copy, or attach the photo of the signed paper. Nothing was changed. | Elige por qué no hay copia firmada, o adjunta la foto del papel firmado. No se cambió nada. |
| `exceptions_enforcement.py L1322` | NO_SIGNED_COPY_NOTE_REQUIRED | Type what you found out (at least {NO_SIGNED_COPY_NOTE_MIN} characters). Nothing was changed. | Escribe lo que averiguaste (al menos {NO_SIGNED_COPY_NOTE_MIN} caracteres). No se cambió nada. |
| `exceptions_enforcement.py L1342` | NAMED_PERSON_REQUIRED | A missing photo is waived by a named person ((name), (name) or (name)), not a shared key. | EN |
| `exceptions_enforcement.py L1362` | RESOLUTION_KIND_INVALID | {row['kind']} resolves as one of {', '.join(choices)}. | EN |
| `exceptions_enforcement.py L1382` | WRONG_LOT_NEEDS_BOTH_LOTS | This stays on the list until it is fixed: total stock is still wrong. Void the correction and enter it again with both lots. | Esto queda en la lista hasta que se corrija: el inventario total sigue mal. Anula la corrección y regístrala otra vez con los dos lotes. |
| `exceptions_enforcement.py L1399` | PHOTO_REQUIRED | Upload and attach the photo of the signed paper. | Sube y adjunta la foto del papel firmado. |
| `exceptions_enforcement.py L1404` | ATTACHMENT_KIND_INVALID | Attach a photo of the signed BOL, pickup receipt or packing slip. | Adjunta una foto del BOL, recibo de recogida o nota de empaque firmados. |
| `exceptions_enforcement.py L1408` | PHOTO_REQUIRED | Upload and attach the BOL photo. | EN |
| `exceptions_enforcement.py L1423` | RELEASE_NOTE_REQUIRED | Type why this batch may ship (at least 5 characters). | EN |
| `exceptions_enforcement.py L1515` | APPROVAL_NOT_APPLICABLE | {head['kind']} is resolved, not approved. | EN |
| `exceptions_enforcement.py L1538` | TICKET_STALE | The preparer can no longer post this; the hold stays open. | EN |
| `exceptions_enforcement.py L1639` | RELEASE_NOTE_REQUIRED | Type why these batches may ship (at least 5 characters). | Escribe por qué se pueden enviar estas tandas (al menos 5 caracteres). |
| `exceptions_enforcement.py L1658` | EXCEPTION_CLOSED | Exception #{exception_id} is already {row['status']} ({row['resolution_kind']}). | EN |
| `exceptions_enforcement.py L1676` | TICKET_EXPIRED | The seven-day kosher hold expired; reject it and prepare again. | EN |
| `exceptions_enforcement.py L1710` | dynamic | Exception #{exception_id} is already {row['status']} ({row['resolution_kind']}). | EN |
| `expected_receipt_tickets.py L71` | SUPPLIER_NOT_FOUND | Resolve an existing supplier. | EN |
| `expected_receipt_tickets.py L73` | SUPPLIER_INACTIVE | Resolve an active supplier. | EN |
| `expected_receipt_tickets.py L91` | EXPECTED_RECEIPT_NOT_FOUND | Expected receipt not found. | EN |
| `expected_receipt_tickets.py L93` | EXPECTED_RECEIPT_NOT_OPEN | Only open expected receipts can be edited or cancelled. | EN |
| `expected_receipt_tickets.py L152` | DUPLICATE_REFERENCE | This supplier already has expected receipts with this reference. Confirm to create anyway. | Este proveedor ya tiene entregas esperadas con esta referencia. Confirme para crear de todos modos. |
| `fl_assistant.py L190` | assistant_service.CODE | assistant_service.MESSAGE | assistant_service.MESSAGE_ES |
| `fl_assistant.py L307` | ATTACHMENT_KIND_UNSUPPORTED | 'This photo is not attached to an entry. Remove it or change its type before preparing the draft. ' + help_en | 'Esta foto no está adjunta a una entrada. Quítala o cambia su tipo antes de preparar el borrador. ' + help_es |
| `fl_assistant.py L319` | CORRECTION_PHOTO_AMBIGUOUS | Select one correction photo | Selecciona una foto de corrección. |
| `fl_assistant.py L335` | ATTACHMENT_REUPLOAD_REQUIRED | Upload this photo again | Vuelve a subir esta foto. |
| `fl_assistant.py L336` | ATTACHMENT_REUPLOAD_REQUIRED | This older photo cannot be attached to a new receipt. Upload it again before recording | Esta foto anterior no se puede adjuntar a un recibo nuevo. Vuelve a subirla antes de registrar. |
| `fl_assistant.py L383` | PERSONAL_IDENTITY_REQUIRED | Sign in with your personal key | Usa tu clave personal. |
| `fl_assistant.py L409` | 404 | Not found | EN |
| `fl_assistant.py L443` | FL_RESPONSE_INVALID | FL returned no usable order detail | Detalle de pedido no disponible. |
| `fl_assistant.py L735` | MODEL_EVIDENCE_FORBIDDEN | Confirmation must come from the page | Confirma en la página. |
| `fl_assistant.py L813` | ATTACHMENT_LIMIT | Use at most 5 attachments | Use como máximo 5 adjuntos. |
| `fl_assistant.py L956` | FL_RESPONSE_INVALID | Factory Ledger is temporarily unavailable — try again in a minute. | EN |
| `fl_assistant.py L1058` | SKU_CONFIRMATION_UNAVAILABLE | Use the current FL draft | Usa el borrador actual de FL. |
| `fl_assistant.py L1062` | status | catalog.safe_result(result) | EN |
| `fl_assistant.py L1072` | NEW_LOT_UNAVAILABLE | This draft cannot be changed any more. Use the newest draft. | Este borrador ya no se puede cambiar. Usa el borrador más reciente. |
| `fl_assistant.py L1102` | status | catalog.safe_result(result) | EN |
| `fl_assistant.py L1126` | CHAT_BUSY | Chat changed; reload | El chat cambió; recarga. |
| `fl_assistant.py L1142` | TURN_CHANGED | Retry the original message | Reintenta el mensaje original. |
| `fl_assistant.py L1149` | CHAT_BUSY | Wait for the current message | Espera el mensaje actual. |
| `fl_assistant.py L1280` | CHOICE_EXPIRED | Choose from the current choices | Usa las opciones actuales. |
| `fl_assistant.py L1296` | CHOICE_INVALID | Choose a displayed option | Elige una opción mostrada. |
| `fl_assistant.py L1344` | TEXT_REQUIRED | Enter a message | Escribe un mensaje. |
| `fl_assistant.py L1411` | TOOL_ARGUMENTS_INVALID | Arguments must be a JSON object. | EN |
| `fl_assistant.py L1480` | CHAT_BUSY | Chat changed; reload | El chat cambió; recarga. |
| `fl_assistant.py L1492` | DRAFT_CANCELLED | Draft cancelled. NOT recorded | Borrador cancelado. NO registrado. |
| `fl_assistant.py L1542` | status if status &gt;= 400 else 502 | jsonable_encoder(replies.decorate({'kind': 'not_recorded', 'result': catalog.safe_result(result)}, row['card'].get('language', 'en'))) | EN |
| `fl_assistant.py L1555` | RECORD_OUTCOME_PENDING | Record was attempted. Retry the same ticket to verify the receipt | Reintenta Registrar para verificar el recibo. |
| `fl_assistant.py L1570` | PHOTO_INVALID | Use a JPEG, PNG or WebP photo up to 5 MB | Foto de hasta 5 MB. |
| `fl_assistant.py L1618` | TRANSCRIPT_INVALID | Transcript unavailable; type instead | Escribe el mensaje. |
| `formula_entry.py L50` | LOT_SELECTION_MAKE_SCREEN_ONLY | Choosing a lot from the list is only for the Make screen; type or scan the code. | Elegir el lote de la lista es solo para la pantalla Producir; escribe o escanea el código. |
| `formula_entry.py L53` | ACTOR_REQUIRED | Sign in as yourself to choose lots: FL records who chose each lot. | Inicia sesión con tu propia cuenta para elegir lotes: FL registra quién eligió cada lote. |
| `formula_entry.py L58` | LOT_SELECTION_UNAVAILABLE | Lot selection is not switched on yet (migration 090); nothing was recorded. Tell the office. | La selección de lotes aún no está activada (migración 090); no se registró nada. Avisa a la oficina. |
| `formula_entry.py L99` | MAKE_REASON_REQUIRED | Choose a reason for {name}. | Elige un motivo para {name}. |
| `formula_entry.py L154` | UNUSED_INGREDIENT_LINE | An ingredient line is not part of this batch; prepare again. | Una línea de ingrediente no es parte de este lote; prepara de nuevo. |
| `formula_entry.py L181` | INVALID_INGREDIENT_LINE | Remove the swap instead of using 0 lb of {name}. | Quita la sustitución en vez de usar 0 lb de {name}. |
| `formula_entry.py L207` | first['code'] | first['message'] | first['message_es'] |
| `formula_entry.py L402` | OUTPUT_WARNING_CODE | Weighed output {weighed} lb is {pct}% from the standard {standard} lb for these pans. Check the scale reading before recording; the owner will see this. | El peso de salida {weighed} lb está {pct}% de las {standard} lb estándar para estas bandejas. Revisa la báscula antes de registrar; el dueño lo verá. |
| `formula_entry.py L458` | WARNING_CODE | 'More than 10% off the recipe — the owner will see this on the weekly review: ' + '; '.join((describe(r, 'en') for r in off)) + '.' | 'Más de 10% diferente de la receta — el dueño lo verá en la revisión semanal: ' + '; '.join((describe(r, 'es') for r in off)) + '.' |
| `formula_entry.py L465` | CHANGED_CODE | 'Not used or swapped — the owner will see this on the weekly review: ' + '; '.join((describe(r, 'en') for r in changed)) + '.' | 'No usado o sustituido — el dueño lo verá en la revisión semanal: ' + '; '.join((describe(r, 'es') for r in changed)) + '.' |
| `formula_entry.py L503` | OLDER_LOT_CODE | {name} lot {code} is older and still shows {lb} lb on the books, less than this batch needs, so FL suggested lot {used}. If lot {code} is on the shelf, use it first: add it here and lower lot {used} by the same pounds. If it is empty, it needs a count correction. | {name} lote {code} es más antiguo y aún muestra {lb} lb en el sistema, menos de lo que necesita esta tanda, así que FL sugirió el lote {used}. Si el lote {code} está en el estante, úsalo primero: agrégalo aquí y baja el lote {used} por las mismas libras. Si está vacío, necesita una corrección por conteo. |
| `key_sessions.py L56` | 404 | Not found | EN |
| `key_sessions.py L64` | SESSION_EXPIRED | Sign in again with your personal key. | EN |
| `key_sessions.py L160` | SESSION_RATE_LIMITED | Too many sign-in attempts. Try again later. | EN |
| `key_sessions.py L174` | ACTOR_KEY_INVALID | Use your active personal actor key. | EN |
| `key_sessions.py L193` | SESSION_REQUIRED | Use a session to sign out. | EN |
| `kosher_oats.py L139` | KOSHER_OVERRIDE_NAMED_PERSON_REQUIRED | A kosher override must be entered by a named person, not a shared key. Nothing was recorded. | Una excepción kosher la debe registrar una persona con nombre, no una clave compartida. No se registró nada. |
| `kosher_oats.py L228` | NONE_IN_STOCK | {_label(batch)} must use Yoshon {name}, and none is in stock. Nothing was recorded. Receive Yoshon {name} first, or use Override with a reason. | {_label(batch)} debe usar {name} Yoshon y no hay en inventario. No se registró nada. Primero recibe {name} Yoshon, o usa Excepción con un motivo. |
| `kosher_oats.py L305` | rules[0] | {en} Nothing was recorded. Choose an allowed lot, or use Override with a reason. | {es} No se registró nada. Elige un lote permitido, o usa Excepción con un motivo. |
| `kosher_oats.py L420` | RECEIVE_OATS_KIND_NOT_APPLICABLE | {product['name']} has no Regular/Yoshon choice; leave it out. Nothing was recorded. | {product['name']} no tiene la opción Regular/Yoshon; déjala vacía. No se registró nada. |
| `kosher_oats.py L425` | KIND_REQUIRED | Choose Regular or Yoshon for this {product['name']} delivery (check the BOL: Semican 10KGFLOA50 "Kosher" is Yoshon, 10GFLOA50 is Regular). Nothing was recorded. If no Regular or Yoshon buttons show, reload this page and enter the delivery again. | Elige Regular o Yoshon para esta entrega de {product['name']} (revisa el BOL: Semican 10KGFLOA50 "Kosher" es Yoshon, 10GFLOA50 es Regular). No se registró nada. Si no ves los botones Regular o Yoshon, recarga esta página y vuelve a ingresar la entrega. |
| `kosher_oats.py L443` | FOUND_OATS_REGULAR | Found {product['name']} is recorded as Regular. Only (name) can change a lot to Yoshon, with the owner upgrade. | {product['name']} encontrada se registra como Regular. Solo (name) puede cambiar un lote a Yoshon, con la aprobación del dueño. |
| `kosher_oats.py L457` | LOT_KOSHER_TIER_MISMATCH | {product['name']} lot {lot['lot_code']} is {lot_is}; this delivery is {delivery_is}. Use a new lot code. Nothing was recorded. | El lote {lot['lot_code']} de {product['name']} es {lot_is}; esta entrega es {delivery_is}. Usa un código de lote nuevo. No se registró nada. |
| `kosher_oats.py L471` | KOSHER_UPGRADE_UNAVAILABLE | Kosher lot upgrades are not switched on yet. Nothing changed. | La aprobación kosher de lotes todavía no está activada. No se cambió nada. |
| `kosher_oats.py L479` | LOT_NOT_FOUND | Lot not found. Nothing changed. | Lote no encontrado. No se cambió nada. |
| `kosher_oats.py L482` | KOSHER_UPGRADE_NOT_ALLOWED | {label} is not a kosher-controlled ingredient; only those lots can be upgraded. Nothing changed. | {label} no es un ingrediente con control kosher; solo esos lotes se pueden aprobar. No se cambió nada. |
| `kosher_oats.py L485` | LOT_MERGED | {label} was merged. Nothing changed. | {label} fue fusionado. No se cambió nada. |
| `kosher_oats.py L487` | KOSHER_ALREADY_EXTRA | {label} is already Yoshon. Nothing changed. | {label} ya es Yoshon. No se cambió nada. |
| `kosher_tiers.py L138` | KOSHER_ATTESTATION_REQUIRED | Use a ticket; (name) must approve this extra-kosher entry from his own signed-in device. | EN |
| `kosher_tiers.py L147` | '[identifier]' if batch else 'KOSHER_ATTESTATION_REQUIRED' | 'Extra-kosher batches are made, never received.' if batch else 'Extra-kosher stock must come from tier-safe packing or an owner-approved found ticket.' | EN |
| `kosher_tiers.py L153` | KOSHER_ATTESTATION_REQUIRED | Use a ticket for extra-kosher stock; approval must be recorded under the signed-in owner. | EN |
| `kosher_tiers.py L158` | KOSHER_BATCH_PACK_REFUSED | Extra-kosher batches must be made with their own owner approval; packing cannot create a batch. | EN |
| `kosher_tiers.py L164` | LOT_KOSHER_TIER_MISMATCH | This output lot has a different immutable kosher tier; use a new lot. | EN |
| `kosher_tiers.py L173` | KOSHER_SOURCE_REQUIRED | EXTRA-KOSHER finished goods require extra-kosher source lots. | EN |
| `kosher_tiers.py L184` | KOSHER_SOURCE_REQUIRED | Resolve an extra-kosher source lot. | EN |
| `kosher_tiers.py L193` | KOSHER_SOURCE_REQUIRED | Make an extra-kosher batch before packing this product. | EN |
| `kosher_tiers.py L218` | KOSHER_ATTESTATION_REQUIRED | A named actor must prepare the extra-kosher entry for (name) to approve. | EN |
| `lot_confirmation.py L40` | LOT_CONFIRMATION_MISMATCH | Type the last four characters for {label}. | Escriba los últimos cuatro caracteres del lote {lot['lot_code']} de {lot['product_name']}. |
| `lot_confirmation.py L49` | AMBIGUOUS_SUFFIX | The suffix matches multiple active lots of {lot['product_name']}; type the full code or scan. | Esos cuatro caracteres coinciden con varios lotes de {lot['product_name']}. Escriba el código completo de la etiqueta o escanéelo. |
| `lot_confirmation.py L58` | LOT_CONFIRMATION_MISMATCH | The lot you tapped is no longer {label}; choose it again from the list. | El lote que tocaste ya no es {lot['lot_code']} de {lot['product_name']}; elígelo de nuevo en la lista. |
| `lot_confirmation.py L91` | PHYSICAL_LOT_KOSHER_REVIEW_REQUIRED | This physical lot needs review before it can be used for this product. | Este lote físico necesita revisión antes de usarse para este producto. |
| `lot_confirmation.py L106` | LOT_NOT_CONFIRMED | Confirm {lot['product_name']} lot {lot['lot_code']}: type last four characters, full code, or record a pallet move. | EN |
| `lot_confirmation.py L110` | LOT_NOT_CONFIRMED | blockers[0]['message'] | EN |
| `lot_confirmation.py L215` | LOT_IDENTITY_CHANGED | The lot changed; record its current label in a fresh move draft. | EN |
| `lot_confirmation.py L264` | INVALID_SUBSTITUTION | Substitute each included formula ingredient once with a different product. | EN |
| `lot_confirmation.py L266` | INVALID_SUBSTITUTION | Use the substitution lot instead of also overriding the original ingredient. | EN |
| `lot_confirmation.py L273` | INVALID_SUBSTITUTION | Select the same lot for repeated uses of a substitute ingredient. | EN |
| `lot_confirmation.py L370` | SUPPLIER_LOT_REQUIRED | Enter the supplier lot code from the label, or select "No supplier lot number found" if there is none. | Ingresa el lote del proveedor que aparece en la etiqueta, o selecciona "No se encontró número de lote del proveedor" si no hay ninguno. |
| `lot_confirmation.py L387` | LOT_IDENTITY_REQUIRES_CORRECTION | Identify this lot through a supplier-lot correction with a reason, not another receipt. | EN |
| `lot_confirmation.py L390` | LOT_IDENTITY_MISMATCH | An unidentified delivery needs its own lot; this lot is already identified. | EN |
| `lot_confirmation.py L394` | LOT_IDENTITY_MISMATCH | This delivery has a different supplier lot code; use a new lot. | EN |
| `lot_holds.py L272` | LOT_ON_HOLD | {names} is on hold ({en}). It cannot ship until (name) releases it. Nothing was recorded. Choose another lot. | {names} está retenido ({es}). No se puede enviar hasta que (name) lo libere. No se registró nada. Elige otro lote. |
| `lot_holds.py L291` | CARRY_WARNING_CODE | Batch lot {codes} is ON HOLD ({en}). The packed lot will be put ON HOLD too and cannot ship until (name) releases it. | El lote de producción {codes} está RETENIDO ({es}). El lote empacado también quedará RETENIDO y no se puede enviar hasta que (name) lo libere. |
| `lot_holds.py L305` | WARNING_CODE | Wrong oats: {en} The batch will be saved and put ON HOLD. (name) is emailed at once. It cannot ship until (name) releases it. | Avena equivocada: {es} La tanda se guarda y queda RETENIDA. Se avisa a (name) por correo de inmediato. No se puede enviar hasta que (name) la libere. |
| `lot_holds.py L463` | REHOLD_NEWER_ITEM | This batch was put back on hold again later. Use that newer item. | Esta tanda se volvió a retener después. Usa ese elemento más reciente. |
| `lot_holds.py L520` | REHOLD_NOTE_REQUIRED | Type why the batch goes back on hold (at least 5 characters). | Escribe por qué la tanda vuelve a quedar retenida (al menos 5 caracteres). |
| `lot_holds.py L523` | NAMED_PERSON_REQUIRED | A batch is put back on hold by a named person, not a shared key. | Una tanda la vuelve a retener una persona con nombre, no una clave compartida. |
| `main.py L232` | VALIDATION_ERROR | msgs or 'Validation error' | EN |
| `main.py L236` | HTTP_{status_code} | payload['error'] | EN |
| `main.py L237` | HTTP_{status_code} | Request failed | EN |
| `main.py L315` | READONLY_TRANSACTION | Database is temporarily read-only (likely Supabase failover). Retry the same request in a few seconds. | EN |
| `main.py L329` | DATABASE_BUSY | The server is busy. Retry in a few seconds. | EN |
| `main.py L365` | INVALID_SESSION_REQUEST | Supply a personal actor key. | EN |
| `main.py L369` | INVALID_PIN_REQUEST | Check the PIN and try again. | Revisa el PIN e intenta otra vez. |
| `main.py L375` | 422 | _json_finite(jsonable_encoder(exc.errors())) | EN |
| `main.py L585` | ORDER_NOT_FOUND | Order #{order_id} not found | EN |
| `main.py L1101` | INVALID_LOT_ALLOCATIONS | Select each lot once; lot quantities must add up to the shipment quantity. | EN |
| `main.py L1110` | INSUFFICIENT_STOCK | The selected lot does not have enough available stock for this order. | EN |
| `main.py L1917` | 400 | Insufficient balance on lot {lot_code}: available {balance} lb, requested {requested_lb} lb | EN |
| `main.py L2733` | DATABASE_TEMPORARILY_UNAVAILABLE | The database connection was interrupted. Please retry this lookup. | Se interrumpió la conexión. Vuelva a intentar esta consulta. |
| `main.py L3579` | 401 | API key required | EN |
| `main.py L3586` | SHARED_KEY_READ_ONLY | Choose your name or use your named key to record. Nothing was recorded. | Elige tu nombre o usa tu clave personal para registrar. No se registró nada. |
| `main.py L3596` | PERSON_REQUIRED | Recording needs an approved browser and your name. Nothing was recorded. | Para registrar se necesita un navegador aprobado y tu nombre. No se registró nada. |
| `main.py L3600` | DASHBOARD_KEY_READ_ONLY | This shared view is read-only. Sign in to record. Nothing was recorded. | Esta vista compartida es de solo lectura. Inicia sesión para registrar. No se registró nada. |
| `main.py L3604` | 403 | API key not authorized for this endpoint | EN |
| `main.py L3609` | 403 | API key not authorized for this endpoint | EN |
| `main.py L3633` | 403 | API key not authorized for this endpoint | EN |
| `main.py L3634` | invalid_status | Invalid API key | EN |
| `main.py L3649` | 403 | This action is available under (name). | EN |
| `main.py L3654` | PERSON_REQUIRED | Choose your name before recording. Nothing was recorded. | Elige tu nombre antes de registrar. No se registró nada. |
| `main.py L3658` | 403 | API key not authorized for this endpoint | EN |
| `main.py L3662` | 403 | API key not authorized for this endpoint | EN |
| `main.py L3701` | 403 | API key not authorized for this endpoint | EN |
| `main.py L3746` | 503 | Dashboard key unavailable | EN |
| `main.py L3794` | ORDER_NOT_FOUND | Order '{order_id}' not found | EN |
| `main.py L3959` | 400 | English version required. Provide '{field_name}' along with '{field_name}_es'. | EN |
| `main.py L4528` | PRODUCT_NOT_FOUND | Product not found: '{product_name}' | EN |
| `main.py L4551` | PRODUCT_AMBIGUOUS | Multiple products match '{product_name}'. | EN |
| `main.py L4570` | PRODUCT_UNCERTAIN | No confident match for '{product_name}'. | EN |
| `main.py L4580` | PRODUCT_NOT_FOUND | Product not found: '{product_name}' | EN |
| `main.py L4596` | PRODUCT_NOT_FOUND | Product not found: '{product_name}' | EN |
| `main.py L4617` | PRODUCT_AMBIGUOUS | Multiple products match '{product_name}'. | EN |
| `main.py L4635` | PRODUCT_UNCERTAIN | No confident match for '{product_name}'. | EN |
| `main.py L4645` | PRODUCT_NOT_FOUND | Product not found: '{product_name}' | EN |
| `main.py L4665` | PRODUCT_NOT_FOUND | Product not found: '{product_name}' | EN |
| `main.py L4885` | CUSTOMER_AMBIGUOUS | Multiple customers match '{customer_name}'. Please use the exact canonical name. | EN |
| `main.py L4914` | CUSTOMER_AMBIGUOUS | No exact match for '{customer_name}', but similar customers exist. Did you mean one of these? | EN |
| `main.py L4933` | CUSTOMER_NOT_FOUND | Customer not found: '{customer_name}' | EN |
| `main.py L5171` | 404 | Product not found | EN |
| `main.py L5347` | 404 | No product matching '{item_name}' | EN |
| `main.py L5353` | 404 | No product matching '{item_name}' | EN |
| `main.py L5355` | 300 | multiple_matches | EN |
| `main.py L5462` | 404 | No lots found with supplier lot code '{supplier_lot_code}' | EN |
| `main.py L5500` | 404 | Lot '{lot_code}' not found | EN |
| `main.py L5502` | 409 | Lot code '{lot_code}' matches multiple products | EN |
| `main.py L5548` | 404 | Lot not found | EN |
| `main.py L5605` | 404 | Lot '{lot_code}' not found | EN |
| `main.py L5607` | 409 | Lot code '{lot_code}' matches multiple products. Provide product_id to disambiguate. | EN |
| `main.py L5668` | 400 | new_lot_code must not be empty | EN |
| `main.py L5681` | 404 | Lot id {lot_id} not found | EN |
| `main.py L5698` | 409 | Lot code '{new_code}' already exists for product {product_id} (lot id {conflict['id']}) | EN |
| `main.py L5928` | 409 | Lot code '{lot_code}' normalizes to the same code as an existing lot of this product (concurrent entry). Retry with the existing lot's exact code, or a genuinely different code. | EN |
| `main.py L5943` | LOT_SUPPLIER_MISMATCH | This lot belongs to a different supplier; receive into a new lot. | EN |
| `main.py L6266` | SUPPLIER_REQUIRED | Enter the supplier name. | Ingresa el nombre del proveedor. |
| `main.py L6421` | code | msg + ' Pick one of the candidates or create the supplier explicitly (POST /suppliers).' | EN |
| `main.py L6632` | SUPPLIER_NAME_REQUIRED | name is required | EN |
| `main.py L6636` | SUPPLIER_EXISTS | Supplier already exists as '{existing['name']}' (id {existing['id']}). | EN |
| `main.py L6746` | INVALID_STATUS | status must be open, closed, cancelled or all | EN |
| `main.py L6818` | NO_FIELDS | No fields to update | EN |
| `main.py L6825` | EXPECTED_RECEIPT_NOT_FOUND | Expected receipt {expected_receipt_id} not found | EN |
| `main.py L6827` | EXPECTED_RECEIPT_NOT_OPEN | Expected receipt {expected_receipt_id} is {er['status']}; only open records can be edited or closed/cancelled. | EN |
| `main.py L6839` | INVALID_QUANTITY | expected_qty must be &gt; 0 (lb) | EN |
| `main.py L6904` | STORAGE_NOT_CONFIGURED | SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY are not configured | EN |
| `main.py L6921` | STORAGE_BUCKET_FAILED | Could not create bucket '{PURCHASE_DOC_BUCKET}': {resp.status_code} {resp.text[:200]} | EN |
| `main.py L6951` | STORAGE_UPLOAD_FAILED | Storage upload failed: {resp.status_code} {resp.text[:200]} | EN |
| `main.py L6965` | STORAGE_DOWNLOAD_FAILED | Storage download failed: {resp.status_code} {resp.text[:200]} | EN |
| `main.py L6980` | STORAGE_SIGN_FAILED | Signed URL failed: {resp.status_code} {resp.text[:200]} | EN |
| `main.py L7597` | RATE_LIMITED | Rate limit for {bucket} is {limit} per hour per API key — try again in ~{retry_after} s | EN |
| `main.py L7670` | DOCUMENT_ALREADY_APPROVED | Purchase document {document_id} was approved while extraction ran; its status is unchanged. | EN |
| `main.py L7692` | EXTRACTION_FAILED | Extraction failed: {exc}. The file is stored — retry via POST /purchase-documents/{document_id}/extract. | EN |
| `main.py L7800` | SHA_MISMATCH | Purchase document {existing['id']} does not match the uploaded file's sha256 | EN |
| `main.py L7900` | UPLOAD_FAILED | Purchase document {document_id} has no stored file (its upload failed) — upload the document again | EN |
| `main.py L7947` | ALIAS_CONVERSION_MISMATCH | Line {idx}: save_alias would teach lb_per_unit={line.lb_per_unit}, but quantity × lb_per_unit does not equal expected_qty_lb. Fix the conversion, or send lb_per_unit=null to teach only the product mapping. | EN |
| `main.py L7985` | DUPLICATE_REFERENCE | Supplier '{supplier['name']}' already has expected receipt(s) with reference '{req.reference_number}'. Pass force=true to create anyway. | EN |
| `main.py L8073` | NO_LINES | At least one line is required | EN |
| `main.py L8077` | PO_REQUIRED | customer_po is required | EN |
| `main.py L8090` | INVALID_QUANTITY | Line {idx}: {field_name} must be a finite number {'&gt; 0' if minimum == 'positive' else '&gt;= 0'} | EN |
| `main.py L8097` | INVALID_QUANTITY | Line {idx}: quantity_lb is required | EN |
| `main.py L8106` | ALIAS_CONVERSION_MISMATCH | Line {idx}: save_alias would teach case_size_lb={line.case_size_lb}, but quantity × case_size_lb does not equal quantity_lb. Fix the conversion, or send case_size_lb=null to teach only the product mapping. | EN |
| `main.py L8115` | ALIAS_KEY_REQUIRED | Line {idx}: save_alias needs a customer_item_code or customer_description | EN |
| `main.py L8126` | DOCUMENT_NOT_FOUND | Purchase document {req.document_id} not found | EN |
| `main.py L8128` | DOCUMENT_KIND_MISMATCH | Purchase document {req.document_id} is a '{doc.get('document_kind') or 'purchase'}' document — this endpoint approves customer POs only | EN |
| `main.py L8134` | DOCUMENT_ALREADY_APPROVED | Purchase document {req.document_id} was already approved | EN |
| `main.py L8136` | DOCUMENT_NOT_EXTRACTED | Purchase document {req.document_id} has status '{doc['status']}' — approval requires a successful extraction | EN |
| `main.py L8145` | CUSTOMER_NOT_FOUND | Customer id {req.customer_id} not found | EN |
| `main.py L8147` | CUSTOMER_INACTIVE | Customer '{customer['name']}' is inactive. | EN |
| `main.py L8155` | DUPLICATE_PO | Customer '{customer['name']}' already has sales order(s) with PO '{customer_po}'. Pass force=true to create anyway. | EN |
| `main.py L8174` | PRODUCT_NOT_FOUND | Product id {line.product_id} not found | EN |
| `main.py L8324` | OPEN_SALES_ORDER_EXISTS | Standalone ship blocked: '{customer_name}' has {len(orders_list)} open sales order(s) ({order_nums}) with {total_remaining} lb remaining. Use the order ship endpoint instead, or set force_standalone=true to bypass. | EN |
| `main.py L8355` | 409 | oo_payload | EN |
| `main.py L8372` | 400 | No inventory available for {product['name']} | EN |
| `main.py L8389` | 400 | Lot '{req.lot_code}' has no available inventory | EN |
| `main.py L8396` | 400 | Insufficient total inventory for {product['name']}. Have {_fmt_quantity(plan['total_on_hand_lb'])} lb across {len(plan_lots)} lot(s), need {_fmt_quantity(req.quantity_lb)} lb | EN |
| `main.py L8542` | 404 | Order #{order_id} not found | EN |
| `main.py L8556` | 400 | Cannot ship order {order_row['order_number']} — status is 'new'. Confirm the order first. | EN |
| `main.py L8558` | 400 | Cannot ship {order_row['status']} order | EN |
| `main.py L8582` | 404 | Line #{rl.line_id} not found on order #{order_id} | EN |
| `main.py L8586` | LINE_CANCELLED | Line #{rl.line_id} ({r['name']}) is cancelled and cannot be shipped. | EN |
| `main.py L8592` | LINE_ALREADY_FULFILLED | Line #{rl.line_id} ({r['name']}) is already fully shipped. | EN |
| `main.py L8594` | QTY_EXCEEDS_REMAINING | Line #{rl.line_id} ({r['name']}): requested {_fmt_quantity(rl.quantity_lb)} lb but only {_fmt_quantity(remaining)} lb remaining. | EN |
| `main.py L8609` | ORDER_ALREADY_FULFILLED | Order {order_row['order_number']} has no remaining lines to ship. | EN |
| `main.py L8612` | PHYSICAL_LINES_PENDING | Ship the remaining physical product lines before completing service charges. | EN |
| `main.py L8835` | ZERO_SHIPMENT | No items could be shipped — all products have zero available stock | EN |
| `main.py L8886` | OPEN_SALES_ORDER_EXISTS | No inventory for {product['name']}, AND {cust_canonical} has open sales orders. Use the order ship endpoint to check fulfillment feasibility. | EN |
| `main.py L8893` | 400 | No inventory available for {product['name']} | EN |
| `main.py L8897` | 400 | Insufficient total inventory for {product['name']}. Have {_fmt_quantity(total_available)} lb across {len(lots)} lot(s), need {_fmt_quantity(req.quantity_lb)} lb | EN |
| `main.py L8908` | 404 | Lot '{req.lot_code}' not found or empty | EN |
| `main.py L8913` | 400 | Insufficient total inventory for {product['name']}. Have {_fmt_quantity(plan['total_on_hand_lb'])} lb across {len(plan_lots)} lot(s), need {_fmt_quantity(req.quantity_lb)} lb | EN |
| `main.py L9015` | INPUT_PLAN_CHANGED | The ingredient requirements changed; prepare again. | EN |
| `main.py L9038` | RECIPE_MISSING | No usable recipe on file for {product['name']}; nothing can be deducted. Ask the owner to restore the recipe. | EN |
| `main.py L9058` | INVALID_OUTPUT | {product['name']} has no pan weight on file, so a weighed output cannot be checked. | {product['name']} no tiene peso por bandeja registrado; no se puede revisar el peso de salida. |
| `main.py L9063` | WEIGHED_OUTPUT_IMPLAUSIBLE | Weighed output {_fmt_quantity(weighed)} lb is {abs(difference) * 100}% {'over' if difference &gt; 0 else 'under'} the expected {_fmt_quantity(standard_output)} lb for these pans. Check the scale reading and the number of pans. | El peso de salida {_fmt_quantity(weighed)} lb está {abs(difference) * 100}% {'por encima' if difference &gt; 0 else 'por debajo'} de las {_fmt_quantity(standard_output)} lb esperadas para estas bandejas. Revisa la báscula y el número de bandejas. |
| `main.py L9256` | 400 | SKU confirmation required. '{product['name']}' shares a batch formula with: {sibling_names}. Set confirmed_sku=true to confirm this is the correct output SKU. Never assume — ask the operator which SKU they are packing. | EN |
| `main.py L9272` | 400 | Make rejected: output quantity is 0 lb. Product '{product['name']}' has batch_size={batch_size}, batches={req.batches}. | EN |
| `main.py L9302` | KOSHER_NEW_BATCH_LOT_REQUIRED | Every extra-kosher batch requires a new lot. | EN |
| `main.py L9304` | LOT_CODE_TAKEN | {product['name']} lot {lot_code} is now in use; prepare again. | EN |
| `main.py L9452` | 400 | No inventory available for ingredient ID {ing_id} | EN |
| `main.py L9477` | 400 | Insufficient inventory for ingredient ID {ing_id}. Missing {remaining} lb | EN |
| `main.py L9617` | error | Lot '{alloc.lot_code}' not found or has no inventory for {source['name']} | EN |
| `main.py L9630` | 400 | Lot allocations sum to {_fmt_quantity(alloc_total)} lb but {_fmt_quantity(total_lb)} lb needed ({req.cases} cases x {_fmt_quantity(case_weight)} lb) | EN |
| `main.py L9703` | 400 | Case weight required for '{target['name']}'. Provide case_weight_lb parameter to override. | EN |
| `main.py L9725` | 400 | No batch inventory available for {source['name']} | EN |
| `main.py L9735` | 400 | Lot '{alloc.lot_code}' not found or empty for {source['name']} | EN |
| `main.py L9754` | 400 | Allocations sum to {_fmt_quantity(alloc_total)} lb, need {_fmt_quantity(total_lb)} lb ({req.cases} cases x {_fmt_quantity(case_weight)} lb) | EN |
| `main.py L9758` | 400 | Insufficient batch inventory. Have {_fmt_quantity(plan['total_on_hand_lb'])} lb, need {_fmt_quantity(total_lb)} lb | EN |
| `main.py L9793` | LOT_CODE_TAKEN | {target['name']} lot {output_lot_code} is now in use; prepare again. | EN |
| `main.py L9837` | 400 | Insufficient inventory for add-in ingredient(s): {short_msg} | EN |
| `main.py L9886` | 400 | Insufficient inventory for add-in ingredient {ing_name}: need {_fmt_quantity(needed)} lb, could only allocate {needed - remaining} lb | EN |
| `main.py L9958` | 404 | Lot '{req.lot_code}' not found for product '{product['name']}' | EN |
| `main.py L9977` | LOT_MERGED | Use the surviving lot. | Usa el lote sobreviviente. |
| `main.py L9994` | 403 | {'blocked': True, 'warning': warning, 'product_name': result['name'], 'label_type': result['label_type']} | EN |
| `main.py L10002` | REASON_CODE_INVALID | This reason belongs to a counted amount. Use Count. | Este motivo es de una cantidad contada. Usa Contar. |
| `main.py L10113` | 404 | Product ID {req.product_id} not found | EN |
| `main.py L10118` | KOSHER_ATTESTATION_REQUIRED | An owner must approve the extra-kosher found ticket before it posts. | EN |
| `main.py L10139` | LOT_CODE_TAKEN | {product['name']} lot {lot_code} is now in use; prepare again. | EN |
| `main.py L10150` | LOT_CODE_TAKEN | Use Found as a new lot, or Receive this delivery. | Usa Encontrado como lote nuevo, o Recibe esta entrega. |
| `main.py L10155` | KOSHER_NEW_BATCH_LOT_REQUIRED | Every extra-kosher found entry needs a new lot and its own attestation. | EN |
| `main.py L10253` | LEGACY_MAKE_UNVERIFIED_LOTS | Recorded through the old make route: FL chose the ingredient lots oldest-first and nobody confirmed them. Use the Make screen (Entry → Make) so each lot is chosen by the person who used it. | Registrado por la ruta antigua: FL eligió los lotes de ingredientes del más antiguo y nadie los confirmó. Usa la pantalla Producir (Entrada → Producir) para que cada lote lo elija quien lo usó. |
| `main.py L10279` | LEGACY_MAKE_DISABLED | This make route no longer records production. Use the Make screen (Entry → Make), which checks each ingredient lot. Nothing was recorded. | Esta ruta ya no registra producción. Usa la pantalla Producir (Entrada → Producir), que verifica cada lote. No se registró nada. |
| `main.py L10463` | 404 | Product/lot combination not found for '{req.product_name}' / '{req.lot_code}' | EN |
| `main.py L10466` | 403 | {'blocked': True, 'warning': warning, 'product_name': result['name'], 'label_type': result['label_type']} | EN |
| `main.py L10564` | 422 | A non-empty correction reason is required | EN |
| `main.py L10569` | 404 | Transaction #{transaction_id} not found | EN |
| `main.py L10581` | 400 | Transaction #{transaction_id} is already voided | EN |
| `main.py L10586` | 400 | Transaction #{transaction_id} is not voided | EN |
| `main.py L10613` | 422 | Immutable or unsupported correction fields: {', '.join(forbidden)} | EN |
| `main.py L10618` | 422 | replacement_values must include at least one field | EN |
| `main.py L10733` | 422 | Unsupported line correction fields: {sorted(forbidden)} | EN |
| `main.py L10736` | 404 | Transaction line #{line_id} not found | EN |
| `main.py L10855` | 404 | Product not found | EN |
| `main.py L10871` | 404 | Lot not found | EN |
| `main.py L10873` | 409 | ambiguous_lot_code | EN |
| `main.py L11115` | 404 | Lot '{lot_code}' not found | EN |
| `main.py L11117` | 409 | Lot code '{lot_code}' matches multiple products | EN |
| `main.py L11398` | 404 | Lot '{lot_code}' not found | EN |
| `main.py L11400` | 409 | Lot code '{lot_code}' matches multiple products | EN |
| `main.py L11585` | 404 | No internal lots found for supplier lot code '{supplier_lot_code}' | EN |
| `main.py L11753` | 409 | A certification already exists for {req.business_date}; use the correction endpoint | EN |
| `main.py L11775` | 422 | A non-empty correction reason is required | EN |
| `main.py L11784` | 404 | Certification not found | EN |
| `main.py L11787` | 409 | Only the current certification can be corrected | EN |
| `main.py L11826` | 404 | No certification for {business_date} | EN |
| `main.py L11849` | 409 | Business day {target_date} has not been certified | EN |
| `main.py L13018` | 409 | One of the aliases is already in use by another customer | EN |
| `main.py L13059` | DUPLICATE_CUSTOMER_PO | Customer already has an order with PO '{customer_po}'. Confirm the duplicate and set allow_duplicate_po=true to save anyway. | EN |
| `main.py L13078` | EXTERNAL_ORDER_REFERENCE_CONFLICT | An order already has this external_order_reference and different request details. Use the original request to retry or choose a new reference. | EN |
| `main.py L13116` | CASE_WEIGHT_REQUIRED | case_weight_lb is required for '{product_name}'; no default case weight is set. | EN |
| `main.py L13121` | 422 | quantity_lb does not match quantity × case weight | EN |
| `main.py L13126` | 422 | quantity_lb does not match quantity in lb | EN |
| `main.py L13129` | 422 | Physical products require lb, cases, bags, or boxes; each is for service products | EN |
| `main.py L13132` | 422 | Order line quantity must be greater than zero | EN |
| `main.py L13138` | 422 | unit_price must be non-negative with at most four decimal places | EN |
| `main.py L13142` | WHOLE_CASE_QUANTITY_REQUIRED | '{product_name}' is priced per case on this line. Specify whole cases (multiples of {weight} lb). | EN |
| `main.py L13150` | 422 | amount must equal the priced quantity × unit_price, rounded to cents | EN |
| `main.py L13199` | CASE_WEIGHT_REQUIRED | case_weight_lb is required for '{prod_name}' when ordering in {used_unit}. No default case weight is set for this product. | EN |
| `main.py L13327` | 404 | Customer ID not found | EN |
| `main.py L13357` | 422 | At least one order line is required | EN |
| `main.py L13365` | 404 | Product ID not found | EN |
| `main.py L13794` | INVALID_ORDER_EXPORT_CASE_SIZE | Cannot export orders matrix: missing or invalid case size | EN |
| `main.py L14936` | INVALID_STATE_FILTER | state must be one of: open, closed, cancelled | EN |
| `main.py L15136` | 404 | Sales order not found | EN |
| `main.py L15141` | 400 | Ready to ship can only be set on open sales orders | EN |
| `main.py L15195` | 400 | Invalid status filter '{status}'. Must be one of: {list(OPEN_STATUSES)} | EN |
| `main.py L16040` | ORDER_NOT_FOUND | Order #{order_id} not found | EN |
| `main.py L16625` | 400 | Invalid status. Must be one of: {all_statuses} | EN |
| `main.py L16629` | 400 | '{status}' status is set automatically when an order is shipped. Use the ship endpoint instead. | EN |
| `main.py L17439` | 404 | Order #{order_id} not found | EN |
| `main.py L17446` | 400 | Cannot ship order {order_row['order_number']} — status is 'new'. Confirm the order first. | EN |
| `main.py L17448` | 400 | Cannot ship {order_row['status']} order | EN |
| `main.py L17694` | 404 | Order #{order_id} not found | EN |
| `main.py L18330` | 400 | month must be YYYY-MM format | EN |
| `main.py L18551` | 500 | Dashboard config not found | EN |
| `main.py L18711` | 500 | Dashboard config not found | EN |
| `main.py L18824` | 500 | Dashboard config not found | EN |
| `main.py L19107` | 422 | date_mode must be 'event' or 'entered' | EN |
| `notes_api.py L161` | 400 | No fields to update | EN |
| `notes_api.py L184` | 404 | Note not found | EN |
| `notes_api.py L203` | 404 | Note not found | EN |
| `notes_api.py L220` | 404 | Note not found | EN |
| `oat_bran_substitution.py L85` | INPUT_PLAN_CHANGED | The oat bran recipe changed; prepare again. | EN |
| `owner_press.py L46` | PRESS_CHOICE_NOT_USED | This decision does not take "who is pressing". Nothing was recorded. | Esta decisión no lleva "quién presiona". No se registró nada. |
| `owner_press.py L65` | PRESS_CHOICE_UNAVAILABLE | Recording who pressed the button is not switched on yet (migration 113). Nothing was recorded. | Registrar quién presionó el botón aún no está activado (migración 113). No se registró nada. |
| `owner_press.py L70` | PRESS_CHOICE_REQUIRED | Choose who is pressing this button: (name) himself, or an assistant on his instruction. Nothing was recorded. | Elige quién presiona este botón: (name) mismo, o un asistente por su instrucción. No se registró nada. |
| `owner_press.py L75` | PRESS_CHOICE_MISMATCH | This came through an assistant, so it cannot be recorded as (name) pressing it himself. Nothing was recorded. | Esto llegó por un asistente, así que no se puede registrar como presionado por (name). No se registró nada. |
| `owner_press.py L79` | GO_AHEAD_WORDS_NOT_USED | (name)'s go-ahead words belong only with the assistant choice. Nothing was recorded. | Las palabras de autorización de (name) van solo con la opción del asistente. No se registró nada. |
| `owner_press.py L84` | GO_AHEAD_WORDS_REQUIRED | An assistant must paste (name)'s exact go-ahead words for this batch or hold. Nothing was recorded. | Un asistente debe pegar las palabras exactas con que (name) autorizó esta tanda o retención. No se registró nada. |
| `pack_lot_list.py L159` | PACK_LOTS_AMBIGUOUS | List the source lots OR type pounds for each lot, not both. Nothing was recorded. | Lista los lotes de origen O escribe las libras de cada lote, no ambos. No se registró nada. |
| `pack_lot_list.py L166` | PACK_TOTAL_TOO_SMALL | {total} lb is too little to split over {len(ids)} lots (each listed lot needs at least 0.01 lb). List fewer lots, or type the pounds for each lot. Nothing was recorded. | {total} lb es muy poco para repartir entre {len(ids)} lotes (cada lote listado necesita al menos 0.01 lb). Lista menos lotes, o escribe las libras de cada lote. No se registró nada. |
| `permissions.py L226` | PERSON_NOT_ALLOWED | {who} cannot {en}. (name) or (name) can. Nothing was recorded. | {who} no puede {es}. (name) o (name) pueden hacerlo. No se registró nada. |
| `permissions.py L262` | PERSON_NOT_ALLOWED | {who} cannot {en}. (name) or (name) can. Nothing was recorded. | {who} no puede {es}. (name) o (name) pueden hacerlo. No se registró nada. |
| `permissions.py L265` | PERSON_NOT_ALLOWED | {who} can view orders but not change them. (name), (name) or (name) can {en}. | {who} puede ver los pedidos pero no cambiarlos. (name), (name) o (name) pueden {es}. |
| `permissions.py L272` | OWNER_PROOF_REQUIRED | Choosing a name does not prove who you are. The owner must sign in with his own key or PIN to {en}. | Elegir un nombre no prueba quién eres. El dueño debe iniciar sesión con su propia clave o PIN para {es}. |
| `permissions.py L276` | ROLE_NOT_ALLOWED | {who} ({_ROLE_NAMES.get(role, 'unknown role')}) is not allowed to {en}. | {who} no tiene permiso para {es}. |
| `permissions.py L450` | BACKFILL_OWNER_ONLY | {who} cannot record an entry {info['days_late']} days after it happened; entries older than 14 days are owner-only. | {who} no puede registrar una entrada {info['days_late']} días después; las entradas de más de 14 días son solo del dueño. |
| `permissions.py L469` | LATE_ENTRY | This will be recorded as a late entry ({days} days) for the owner to acknowledge. | Se registrará como entrada tardía ({days} días) para que el dueño la revise. |
| `person_notices.py L493` | ACTOR_REQUIRED | Choose your name to see your notices. | Elige tu nombre para ver tus avisos. |
| `person_notices.py L572` | OWNER_REQUIRED | Only (name) sends test notices. | Solo (name) envía avisos de prueba. |
| `person_notices.py L584` | NOTICE_NOT_RECORDED | No test notice could be recorded for {req.person}. | No se pudo registrar el aviso de prueba para {req.person}. |
| `product_archive.py L59` | OWNER_REQUIRED | Only (name) can archive or restore items. Nothing changed. | Solo (name) puede archivar o restaurar artículos. No se cambió nada. |
| `product_archive.py L71` | PRODUCT_NOT_FOUND | Product id(s) not found: {missing}. Nothing changed. | No se encontraron los productos: {missing}. No se cambió nada. |
| `product_archive.py L105` | USED_BY_ACTIVE_RECIPE | {first['product_name']} is used by active recipe {', '.join(first['recipes'])}. Archive the recipe first. Nothing changed. | {first['product_name']} se usa en la receta activa {', '.join(first['recipes'])}. Archiva primero la receta. No se cambió nada. |
| `product_archive.py L140` | ARCHIVE_UNAVAILABLE | Archiving is not switched on yet. Nothing changed. | Archivar todavía no está activado. No se cambió nada. |
| `product_archive.py L151` | ARCHIVE_UNAVAILABLE | Archiving is not switched on yet. Nothing changed. | Archivar todavía no está activado. No se cambió nada. |
| `purchase_requests.py L87` | PURCHASE_REQUESTS_ARTURO_LUZ_MICHAEL_ONLY | Only (name), (name) and (name) see purchase requests. | Solo (name), (name) y (name) ven las solicitudes de compra. |
| `purchase_requests.py L280` | ARTURO_ENTERS_PURCHASE_REQUESTS | (name) enters purchase requests. Tell him what is running short. | (name) registra las solicitudes de compra. Avísale qué se está acabando. |
| `purchase_requests.py L291` | REQUEST_KEY_REUSED | That form was already used for another item. Reload the page. | Ese formulario ya se usó para otro artículo. Recarga la página. |
| `purchase_requests.py L297` | PURCHASE_ITEM_NOT_FOUND | Choose an active ingredient, packaging or supply item from the list. | Elige de la lista un ingrediente, empaque o suministro activo. |
| `purchase_requests.py L303` | PURCHASE_REQUEST_EXISTS | This item already has an open request or an order on the way. Look at it first; you can still add yours. Nothing was saved. | Este artículo ya tiene una solicitud abierta o un pedido en camino. Míralo primero; aún puedes agregar la tuya. No se guardó nada. |
| `purchase_requests.py L336` | PURCHASE_REQUEST_FINISHED | This request is already {item['status']}. | 'Esta solicitud ya está ' + ('cerrada.' if item['status'] == 'closed' else 'cancelada.') |
| `purchase_requests.py L343` | LUZ_OR_MICHAEL_ONLY | Only (name) or (name) link a request to an order. | Solo (name) o (name) vinculan una solicitud a un pedido. |
| `purchase_requests.py L350` | ORDER_CANCELLED | That order was cancelled or does not exist. | Ese pedido se canceló o no existe. |
| `purchase_requests.py L361` | LUZ_OR_MICHAEL_ONLY | Only (name) or (name) undo a link. | Solo (name) o (name) deshacen un vínculo. |
| `purchase_requests.py L364` | UNLINK_REASON_REQUIRED | Type why the link was wrong (at least 5 characters). | Escribe por qué el vínculo estaba mal (al menos 5 caracteres). |
| `purchase_requests.py L371` | PURCHASE_REQUEST_FINISHED | This request is already cancelled. | Esta solicitud ya está cancelada. |
| `purchase_requests.py L387` | CANCEL_REASON_REQUIRED | Type why the request is cancelled (at least 5 characters). | Escribe por qué se cancela la solicitud (al menos 5 caracteres). |
| `purchase_requests.py L395` | CANCEL_NOT_ALLOWED | (name) or (name) cancel a request; (name) cancels his own only while it is not ordered. | (name) o (name) cancelan una solicitud; (name) cancela la suya solo mientras no esté pedida. |
| `purchase_requests.py L462` | ACTOR_REQUIRED | Choose your name first. | Primero elige tu nombre. |
| `ready_check.py L57` | READY_CHECK_ARTURO_MICHAEL_ONLY | Only (name) or (name) check the Ready orders. | Solo (name) o (name) revisan los pedidos listos. |
| `ready_check.py L131` | REQUEST_ID_USED | This answer was already sent for something else. Refresh the page. | Esta respuesta ya se envió para otra cosa. Actualiza la página. |
| `ready_check.py L136` | ORDER_NOT_READY | This order is not waiting as Ready any more. Refresh the list. Nothing was recorded. | Este pedido ya no está en espera como Listo. Actualiza la lista. No se registró nada. |
| `ready_check.py L144` | REQUEST_ID_USED | This answer was already sent for something else. Refresh the page. | Esta respuesta ya se envió para otra cosa. Actualiza la página. |
| `receive_matching.py L98` | RECEIVE_MATCHING_UNAVAILABLE | PO number matching and "No paperwork came" are not switched on yet. Nothing was recorded. | La búsqueda por número de PO y "No llegaron papeles" aún no están activadas. No se registró nada. |
| `receive_matching.py L105` | ORDER_OATS_MARK_UNAVAILABLE | Marking an order Regular or Yoshon is not switched on yet. | Marcar un pedido como Regular o Yoshon aún no está activado. |
| `receive_matching.py L112` | NO_PAPERWORK_NOTE_REQUIRED | "No paperwork came": type what happened (at least {MIN_NOTE} characters). Nothing was recorded. | "No llegaron papeles": escribe qué pasó (al menos {MIN_NOTE} caracteres). No se registró nada. |
| `receive_matching.py L151` | ORDER_CHOICE_AMBIGUOUS | Pick an order OR "None of these", not both. Nothing was recorded. | Elige un pedido O "Ninguno de estos", no ambos. No se registró nada. |
| `receive_matching.py L157` | ORDER_NOT_OPEN_FOR_SUPPLIER | That order is not an open order of this supplier. Pick another or "None of these". Nothing was recorded. | Ese pedido no es un pedido abierto de este proveedor. Elige otro o "Ninguno de estos". No se registró nada. |
| `receive_matching.py L161` | ORDER_PRODUCT_MISMATCH | That order is for another item. Pick the order line for this item, or "None of these". Nothing was recorded. | Ese pedido es de otro artículo. Elige la línea de este artículo, o "Ninguno de estos". No se registró nada. |
| `receive_matching.py L332` | PHOTO_REQUIRED | Upload and attach the photo of the BOL (or of the pallet or label). | Sube y adjunta la foto del BOL (o de la tarima o la etiqueta). |
| `receive_matching.py L383` | DELIVERY_ALREADY_LINKED | This delivery is already linked. Undo that link first. | Esta entrega ya está vinculada. Deshaz ese vínculo primero. |
| `receive_matching.py L390` | EXPECTED_RECEIPT_NOT_OPEN | Link only to an open or closed order, not a cancelled one. | Vincula solo a un pedido abierto o cerrado, no a uno cancelado. |
| `receive_matching.py L416` | UNDO_NOTE_REQUIRED | Type why the link was wrong (at least {MIN_NOTE} characters). | Escribe por qué el vínculo estaba mal (al menos {MIN_NOTE} caracteres). |
| `receive_matching.py L533` | PAPERWORK_NUMBER_TOO_SHORT | Type at least 3 letters or numbers. | Escribe al menos 3 letras o números. |
| `receive_matching.py L618` | ACTOR_REQUIRED | Choose your name first. | Primero elige tu nombre. |
| `receive_matching.py L661` | LUZ_OR_MICHAEL_ONLY | Only (name) or (name) link deliveries to orders. | Solo (name) o (name) vinculan entregas a pedidos. |
| `receive_new_lot.py L43` | 422 | detail('LOT_CODE_INVALID', f'FL cannot use the lot code {code}. {en}', f'FL no puede usar el código de lote {code}. {es}') | EN |
| `receive_new_lot.py L43` | LOT_CODE_INVALID | FL cannot use the lot code {code}. {en} | FL no puede usar el código de lote {code}. {es} |
| `receive_new_lot.py L80` | exc.status_code | detail(kind, en, es) | EN |
| `receive_new_lot.py L86` | LOT_CODE_ALMOST_THE_SAME | FL already has lot {twin['lot_code']} of {name}. The lot code {code} is almost the same, so FL cannot use it. | FL ya tiene el lote {twin['lot_code']} de {name}. El código de lote {code} es casi igual, así que FL no puede usarlo. |
| `receive_new_lot.py L101` | given | {en_lot} has {have_en}. This delivery has {new_en}. They do not match, so this delivery cannot go into that lot. | El {es_lot} {have_es}. Esta entrega {new_es}. No coinciden, así que esta entrega no puede entrar en ese lote. |
| `receive_new_lot.py L104` | given | {en_lot} is still waiting for its supplier lot number. This delivery has {new_en}, so it cannot go into that lot. | El {es_lot} todavía espera su número de lote del proveedor. Esta entrega {new_es}, así que no puede entrar en ese lote. |
| `receive_new_lot.py L110` | given | {en_lot} belongs to the supplier {lot['supplier_name']}. This delivery is from {supplier_name}, so it cannot go into that lot. | El {es_lot} es del proveedor {lot['supplier_name']}. Esta entrega es de {supplier_name}, así que no puede entrar en ese lote. |
| `receive_new_lot.py L116` | given | {en_lot} is {lot_is}. This delivery is {delivery_is}, so it cannot go into that lot. | El {es_lot} es {lot_is}. Esta entrega es {delivery_is}, así que no puede entrar en ese lote. |
| `receive_new_lot.py L120` | given | {en_lot} was merged into {'lot ' + into if into else 'another lot'} and is closed, so this delivery cannot go into it. | El {es_lot} se unió {'al lote ' + into if into else 'a otro lote'} y está cerrado, así que esta entrega no puede entrar en él. |
| `receive_new_lot.py L123` | given | Another entry made {en_lot} while this draft was open, so this delivery cannot use that lot code. | Otra entrada creó el {es_lot} mientras este borrador estaba abierto, así que esta entrega no puede usar ese código de lote. |
| `receive_new_lot.py L126` | given | {en_lot} already has stock, and every delivery gets its own lot. | El {es_lot} ya tiene inventario, y cada entrega tiene su propio lote. |
| `reconciliation.py L1730` | ROLE_NOT_ALLOWED | 'Only (name) can run the preview.' if owner_only else 'The reconciliation results are for the owner and the office.' | EN |
| `reconciliation.py L1737` | RECONCILIATION_UNAVAILABLE | The daily reconciliation is not switched on yet. | EN |
| `reconciliation.py L1763` | RUN_NOT_FOUND | No reconciliation run {run_id}. | EN |
| `resolution_receipts.py L205` | TICKET_STALE | The entry changed; prepare again before recording. | EN |
| `sales_document_tickets.py L38` | PO_REQUIRED | customer_po is required | EN |
| `shift_summary.py L1219` | ACTOR_REQUIRED | A shift is confirmed by a person; sign in with a personal key. | El turno lo confirma una persona; inicia sesión con tu clave personal. |
| `shift_summary.py L1225` | NOTES_REQUIRED | Say what is missing so the owner can act on it. | Indica qué falta para que el dueño pueda actuar. |
| `shift_summary.py L1234` | SHIFT_SUMMARY_STALE | The shift summary changed since it was shown; review the fresh one and confirm again. | El resumen del turno cambió desde que se mostró; revisa el nuevo y confirma otra vez. |
| `ship_proof.py L62` | NO_SIGNED_COPY_UNAVAILABLE | "No signed copy" is not switched on yet. Attach the photo later instead. | "Sin copia firmada" todavía no está activado. Adjunta la foto después. |
| `ship_proof.py L66` | PROOF_AMBIGUOUS | Attach the signed paper photo OR choose "No signed copy", not both. Nothing was recorded. | Adjunta la foto del papel firmado O elige "Sin copia firmada", no ambos. No se registró nada. |
| `ship_proof.py L69` | NO_SIGNED_COPY_NOTE_REQUIRED | Type what happened (at least {MIN_NOTE} characters). Nothing was recorded. | Escribe qué pasó (al menos {MIN_NOTE} caracteres). No se registró nada. |
| `ship_proof.py L126` | SHIP_PROOF_REQUIRED | Shipments are now recorded on the Ship form, with a photo of the signed BOL, pickup receipt or packing slip (or "No signed copy" and a note). Nothing was recorded here. | Los envíos ahora se registran en el formulario de Envío, con una foto del BOL, recibo de recogida o nota de empaque firmados (o "Sin copia firmada" y una nota). Aquí no se registró nada. |
| `ship_tickets.py L127` | INSUFFICIENT_STOCK | Only {available} {unit} of {product['name']} available; {subject} needs {needed}.{held_en} | Solo hay {available} {unit_es} de {product['name']}; {subject_es} necesita {needed}.{held_es} |
| `ship_tickets.py L141` | ORDER_NOT_SHIPPABLE | Confirm an open order before shipping. | EN |
| `ship_tickets.py L148` | LINE_CANCELLED | Cancelled lines cannot ship. | EN |
| `ship_tickets.py L168` | INVALID_LOT_ALLOCATIONS | Select each lot once; lot quantities must add up to the shipment quantity. | EN |
| `ship_tickets.py L210` | BOL_REQUIRED | BOL number is required before recording a shipment. | EN |
| `ship_tickets.py L211` | BOL_REQUIRED | Enter the BOL number before recording. | EN |
| `ship_tickets.py L226` | OPEN_SALES_ORDER_EXISTS | Customer has open orders; confirm this standalone shipment is intentional. | EN |
| `ship_tickets.py L342` | LOT_NOT_CONFIRMED | The shipping plan changed; confirm the actual lots. | EN |
| `ship_tickets.py L381` | exc.status_code | wt.json_value(api, {'detail': exc.detail}) | EN |
| `ship_tickets.py L383` | TICKET_STALE | Draft no longer valid; prepare again. | EN |
| `stock_by_hand.py L31` | BOL_REQUIRED | Enter the BOL or delivery reference. | Ingresa el BOL o la referencia de entrega. |
| `stock_by_hand.py L33` | INVALID_QUANTITY | Cases and pounds per case must be above zero. | Los cajones y las libras por cajón deben ser mayores que cero. |
| `stock_by_hand.py L39` | LOT_ALREADY_HAS_STOCK | Every delivery gets its own lot. Leave the FL lot code blank and FL makes a new one. | Cada entrega tiene su propio lote. Deja vacío el código de lote FL y FL crea uno nuevo. |
| `stock_by_hand.py L49` | PAIRED_MOVE_REQUIRED | Choose the lot that was really used on the Adjust screen. FL moves the pounds between the two lots. | Elige el lote que se usó realmente en Ajustar. FL mueve las libras entre los dos lotes. |
| `stock_by_hand.py L60` | NO_STOCK_BY_HAND | Purchased ingredients must be received, not made or packed. | Los ingredientes comprados se reciben; no se producen ni se empacan. |
| `stock_by_hand.py L103` | INVALID_PAIRED_MOVE | Choose two different lots, positive pounds and a note for a wrong-lot move. | Elige dos lotes distintos, libras positivas y una nota para mover entre lotes. |
| `stock_by_hand.py L108` | INVALID_PAIRED_MOVE | Both lots must exist and neither may be merged. | Ambos lotes deben existir y ninguno puede estar fusionado. |
| `stock_by_hand.py L110` | WRONG_LOT_SAME_PRODUCT | A wrong-lot move is only between two lots of the same product. | El movimiento es solo entre dos lotes del mismo producto. |
| `stock_by_hand.py L113` | INVALID_PAIRED_MOVE | Paired moves are for purchased ingredients. | Los movimientos pareados son para ingredientes comprados. |
| `stock_counts.py L64` | COUNT_STOCK_MOVED | Lot {lot['lot_code']} moved after that time, so FL cannot compare the count. Count it again now and leave the time blank. | El lote {lot['lot_code']} se movió después de esa hora, así que FL no puede comparar el conteo. Cuéntalo otra vez ahora y deja la hora en blanco. |
| `stock_counts.py L89` | COUNT_BOOK_CHANGED | Lot {lot_code} changed in FL after this draft. Nothing was recorded; count it again. | El lote {lot_code} cambió en FL después de este borrador. No se registró nada; cuéntalo otra vez. |
| `stock_counts.py L107` | COUNT_MATCHES | Lot {lot['lot_code']}: the count matches FL. No stock changes. | Lote {lot['lot_code']}: el conteo coincide con FL. El inventario no cambia. |
| `stock_counts.py L142` | COUNT_KEY_REUSED | This count was already sent for another lot. Reload the page. | Este conteo ya se envió para otro lote. Recarga la página. |
| `stock_counts.py L155` | COUNT_BOOK_CHANGED | Lot {lot['lot_code']} changed in FL. Nothing was recorded; enter the count again. | El lote {lot['lot_code']} cambió en FL. No se registró nada; registra el conteo otra vez. |
| `stock_counts.py L312` | COUNTS_ARTURO_MICHAEL_ONLY | Only (name) or (name) review count differences. | Solo (name) o (name) revisan las diferencias de conteo. |
| `supplier_lot_tickets.py L20` | SUPPLIER_LOT_CODE_INVALID | Enter the supplier lot code from the physical label. | EN |
| `supplier_lot_tickets.py L25` | SUPPLIER_LOT_CODE_INVALID | Enter a real supplier lot code (1–200 characters), not a placeholder. | EN |
| `supplier_lot_tickets.py L61` | POOLED_LOT_NOT_IDENTIFIABLE | This lot pools several supplier lots; one supplier code cannot identify it. Split it with Found and adjust corrections, each with its own supplier lot. | Este lote combina varios lotes de proveedor; un solo código no lo identifica. Divídalo con correcciones de Encontrado y Ajuste, cada una con su lote de proveedor. |
| `supplier_lot_tickets.py L70` | OPENING_LOT_CODE_NOT_DOCUMENTED | This opening-stock lot lists its possible supplier lots, and this code is not one of them. Record different evidence with a Found or adjust correction instead. | Este lote de inventario inicial enumera sus posibles lotes de proveedor y este código no está entre ellos. Registre otra evidencia con una corrección de Encontrado o Ajuste. |
| `supplier_lot_tickets.py L95` | LOT_IDENTITY_CHANGED | The lot changed; prepare a fresh correction. | EN |
| `supplier_lot_tickets.py L97` | LOT_MERGED | This lot was merged; correct the surviving lot. | EN |
| `supplier_lot_tickets.py L109` | LOT_IDENTITY_CHANGED | The lot identity changed after prepare; review a fresh correction. | EN |
| `supplies.py L92` | SUPPLY_REQUESTS_REPLACED | Supply requests are now Purchase requests: open Purchase requests in the menu. | Las solicitudes de suministros ahora son Solicitudes de compra: abre Solicitudes de compra en el menú. |
| `supplies.py L155` | INVALID_CATEGORY | category must be one of {', '.join(PRODUCT_CATEGORIES)} | EN |
| `supplies.py L200` | PRODUCT_NOT_FOUND | Product id {product_id} not found | EN |
| `supplies.py L245` | SUPPLY_REQUEST_TARGET_AMBIGUOUS | Send either product_id or item_text, not both | EN |
| `supplies.py L250` | SUPPLY_REQUEST_TARGET_REQUIRED | Either product_id (catalogued product) or item_text (free text) is required | EN |
| `supplies.py L256` | REQUESTED_BY_REQUIRED | requested_by is required | EN |
| `supplies.py L258` | INVALID_QUANTITY | qty must be &gt; 0 when provided | EN |
| `supplies.py L265` | PRODUCT_NOT_FOUND | Product id {req.product_id} not found | EN |
| `supplies.py L294` | INVALID_STATUS | status must be open, done or all | EN |
| `supplies.py L325` | SUPPLY_REQUEST_NOT_FOUND | Supply request {supply_request_id} not found | EN |
| `supplies.py L327` | SUPPLY_REQUEST_NOT_OPEN | Supply request {supply_request_id} is already {sr['status']}; only open requests can be marked done. | EN |
| `ticket_actions.py L51` | LOT_MERGED | {label} was merged; prepare again with the surviving lot. | EN |
| `ticket_actions.py L102` | LOT_MERGED | {label} was merged; prepare again with the surviving lot. | EN |
| `ticket_actions.py L309` | INPUT_PLAN_CHANGED | {source['name']} allocations do not add up to {api._fmt_quantity(draft['total_lb'])} lb; prepare again. | EN |
| `ticket_actions.py L335` | PAIRED_MOVE_UNAVAILABLE | Paired lot moves are not enabled. Nothing was recorded. | Los movimientos pareados no están habilitados. No se registró nada. |
| `ticket_actions.py L458` | INPUT_PLAN_CHANGED | The product or recipe changed the draft quantities; prepare again. | EN |
| `ticket_actions.py L484` | INPUT_PLAN_CHANGED | The reviewed oat bran is no longer available; prepare again to use extra oats. | EN |
| `ticket_actions.py L495` | LOT_IDENTITY_CHANGED | {output_product['name']} lot {output_code} no longer matches the prepared lot; prepare again. | EN |
| `ticket_actions.py L505` | LOT_CODE_TAKEN | Use Found as a new lot, or Receive this delivery. | Usa Encontrado como lote nuevo, o Recibe esta entrega. |
| `trusted_browsers.py L91` | PERSON_SELECT_UNAVAILABLE | Name selection is not available right now. Nothing was recorded. | La selección de nombre no está disponible ahora. No se registró nada. |
| `trusted_browsers.py L96` | PERSON_CHOICES_MISCONFIGURED | The list of people is not set up correctly. Ask the owner. Nothing was recorded. | La lista de personas no está bien configurada. Pregunta al dueño. No se registró nada. |
| `trusted_browsers.py L165` | BROWSER_NOT_APPROVED | This browser is not approved. Ask (name) to approve it. | Este navegador no está aprobado. Pide a (name) que lo apruebe. |
| `trusted_browsers.py L168` | BROWSER_REVOKED | This browser was removed by the owner. Ask (name) to approve it again. | El dueño quitó este navegador. Pide a (name) que lo apruebe otra vez. |
| `trusted_browsers.py L170` | BROWSER_NOT_APPROVED | This browser is waiting for approval. Nothing was recorded. | Este navegador espera aprobación. No se registró nada. |
| `trusted_browsers.py L183` | PERSON_NOT_SELECTABLE | Choose one of the four names. | Elige uno de los cuatro nombres. |
| `trusted_browsers.py L204` | 403 | Invalid API key | EN |
| `trusted_browsers.py L219` | PERSON_NOT_SELECTABLE | Choose your name again. | Elige tu nombre otra vez. |
| `trusted_browsers.py L223` | PERSON_NOT_AVAILABLE | {person['display_name']} cannot record right now (switched off by the owner). Nothing was recorded. | {person['display_name']} no puede registrar ahora (desactivado por el dueño). No se registró nada. |
| `trusted_browsers.py L228` | PERSON_NOT_SELECTABLE | That name is not on this list any more. Choose your name again. | Ese nombre ya no está en la lista. Elige tu nombre otra vez. |
| `trusted_browsers.py L270` | 404 | Not found | EN |
| `trusted_browsers.py L281` | OWNER_PROOF_REQUIRED | Only (name), signed in with his own key or PIN, can manage browsers. | Solo (name), con su propia clave o PIN, puede administrar navegadores. |
| `trusted_browsers.py L292` | BROWSER_REQUEST_RATE_LIMITED | Too many approval requests. Try again in a few minutes. | Demasiadas solicitudes. Intenta en unos minutos. |
| `trusted_browsers.py L355` | LABEL_REQUIRED | Name this browser (for example "Floor tablet"). | Ponle nombre a este navegador (por ejemplo "Tableta del piso"). |
| `trusted_browsers.py L360` | BROWSER_APPROVE_RATE_LIMITED | Too many wrong codes. Wait 10 minutes. | Demasiados códigos incorrectos. Espera 10 minutos. |
| `trusted_browsers.py L370` | PAIRING_CODE_INVALID | No browser is waiting with that code (it may have expired). Check the code on the browser. | Ningún navegador espera con ese código (puede haber vencido). Revisa el código en el navegador. |
| `trusted_browsers.py L393` | BROWSER_NOT_FOUND | That browser is not approved (or was already removed). | Ese navegador no está aprobado (o ya fue quitado). |
| `weekly_view.py L112` | OWNER_ONLY | Only (name) can open the weekly view. | Solo (name) puede abrir la vista semanal. |
| `weekly_view.py L743` | WEEK_IN_FUTURE | This week has not started yet. | Esta semana aún no empieza. |
| `weekly_view.py L745` | WEEK_TOO_EARLY | Factory Ledger has no entries that old. | Factory Ledger no tiene entradas tan antiguas. |
| `write_tickets.py L294` | AMBIGUOUS_COUNT | Send the counted amount alone; FL works out the change. | EN |
| `write_tickets.py L433` | LOT_MERGED | This lot was merged; prepare again with the surviving lot. | EN |
| `write_tickets.py L435` | LOT_SUPPLIER_MISMATCH | This lot belongs to a different supplier; receive into a new lot. | EN |
| `write_tickets.py L783` | HOLD_REVIEW_REQUIRED | This entry now needs a hold warning. Nothing was recorded; prepare again and review it. | Esta entrada ahora requiere una advertencia de retención. No se registró nada; prepara de nuevo y revísala. |
| `write_tickets.py L795` | LOT_CODE_TAKEN | {name} lot {code} is now in use; prepare again for a fresh draft. | EN |
| `write_tickets.py L825` | 422 | json_value(api, a3b.photo_required(draft)) | EN |
| `write_tickets.py L905` | errors[0]['code'] | errors[0]['message'] | EN |
| `write_tickets.py L912` | TICKET_STALE | Draft no longer valid; prepare again. | EN |
| `write_tickets.py L973` | ACTOR_REQUIRED | Sign in as a person to correct a supplier lot. | EN |
| `write_tickets.py L1200` | detail['code'] | {**detail, 'error_code': detail['code'], 'blockers': [detail]} | EN |
| `write_tickets.py L1205` | TICKET_EXPIRED | The seven-day kosher hold expired; the owner must reject it and prepare again. | EN |
| `write_tickets.py L1212` | TICKET_EXPIRED | Ticket expired; prepare again. | EN |
| `wrong_lot.py L167` | WRONG_LOT_OTHER_LOT | Choose a different lot of the same product, or leave it as not known. | Elige otro lote del mismo producto, o déjalo como desconocido. |
| `wrong_lot.py L170` | LOT_MERGED | Lot {other['lot_code']} was merged; choose the surviving lot. | El lote {other['lot_code']} fue fusionado; elige el lote que quedó. |
| `wrong_lot.py L179` | WRONG_LOT_ENTRY | That batch or shipment does not use the wrongly recorded lot any more. Choose it again, or choose Not sure. | Esa tanda o ese envío ya no usa el lote mal registrado. Elígelo otra vez, o elige No estoy seguro. |
| `wrong_lot.py L312` | WRONG_LOT_ALREADY_BOTH_SIDES | Check this entry: wrong-lot correction {number} had already recorded BOTH sides, {lb(row['quantity_lb'])} lb back to lot {row['recorded']} and taken from lot {row['used']}. This entry was recorded too. If it was the second side, void it. | Revisa esta entrada: la corrección de lote {number} ya había registrado LOS DOS lados, {lb(row['quantity_lb'])} lb de regreso al lote {row['recorded']} y tomadas del lote {row['used']}. Esta entrada también se registró. Si era el segundo lado, anúlala. |
| `wrong_lot.py L320` | WRONG_LOT_ALREADY_BOTH_SIDES | Stop and check: wrong-lot correction {number} already recorded BOTH sides: {lb(row['quantity_lb'])} lb back to lot {row['recorded']} and {lb(row['quantity_lb'])} lb taken from lot {row['used']}. If this is the second side, do not record it. If it is something else, you can record it. | Alto, revisa: la corrección de lote {number} ya registró LOS DOS lados: {lb(row['quantity_lb'])} lb de regreso al lote {row['recorded']} y {lb(row['quantity_lb'])} lb tomadas del lote {row['used']}. Si este es el segundo lado, no lo registres. Si es otra cosa, puedes registrarlo. |
| `wrong_lot_holds.py L439` | WRONG_LOT_HOLD | It is recorded, and this goes ON HOLD with everything packed from it: {names}. (name) is emailed at once and only he can release it. | Se registra, y esto queda RETENIDO con todo lo empacado con ello: {names_es}. Se avisa a (name) por correo de inmediato y solo él puede liberarlo. |
| `wrong_lot_holds.py L444` | WRONG_LOT_HOLD | It is recorded, and {len(held)} batch{'es go' if len(held) &gt; 1 else ' goes'} ON HOLD as only POSSIBLE, with everything packed from {'them' if len(held) &gt; 1 else 'it'}: {names}. (name) is emailed at once and releases the ones that are fine. Choosing the batch and the other lot, when they are known, holds less. | Se registra, y {len(held)} tanda{'s quedan RETENIDAS' if len(held) &gt; 1 else ' queda RETENIDA'} como solo POSIBLE, con todo lo empacado con {'ellas' if len(held) &gt; 1 else 'ella'}: {names_es}. Se avisa a (name) por correo de inmediato y él libera las que estén bien. Elegir la tanda y el otro lote, si se saben, retiene menos. |
| `wrong_lot_holds.py L646` | WRONG_LOT_HOLD_SAVED | The correction is recorded, but FL could not check or save the hold yet. FL tries again by itself. Do not ship Sunshine, Setton Farms or extra-kosher product from this lot until (name) says so. | La corrección está registrada, pero FL aún no pudo revisar o guardar la retención. FL lo intenta otra vez solo. No envíes producto Sunshine, Setton Farms o extra-kosher de este lote hasta que (name) lo diga. |
| `wrong_lot_holds.py L661` | WRONG_LOT_HOLD_SAVED | Put ON HOLD{' as only POSSIBLE' if possible else ''} when this was recorded, with everything packed from it: {names}. Only (name) can release a hold. Voiding this correction does not release it. | Quedó RETENIDO{' como solo POSIBLE' if possible else ''} al registrar esto, con todo lo empacado con ello: {names_es}. Solo (name) puede liberar una retención. Anular esta corrección no la libera. |
| `wrong_lot_holds.py L830` | 409 | One of these lots is being used right now. Nothing was changed; try again in a moment. | EN |
| `wrong_lot_holds.py L955` | RELEASE_LIST_CHANGED | The list of held batches changed after you opened it. Nothing was released. Open it again and look at the new list. | La lista de tandas retenidas cambió después de abrirla. No se liberó nada. Ábrela otra vez y revisa la lista nueva. |
| `yashan_season.py L142` | YASHAN_SEASONS_UNAVAILABLE | Yoshon season dates are not switched on yet. Nothing changed. | EN |
| `yashan_season.py L145` | OWNER_REQUIRED | Only (name), signed in on his own account, sets the Yoshon season dates. Nothing changed. | EN |
| `yashan_season.py L149` | SEASON_DATES_INVALID | The season starting {season.starts_on} must end after it starts. Nothing changed. | EN |
| `yashan_season.py L152` | SEASONS_OVERLAP | The season starting {season.starts_on} must end before the next one starts ({later.starts_on}). Only the last season may have no end. Nothing changed. | EN |

## API or admin (103)

| Source at base | Code or display path | English or source template | Spanish |
|---|---|---|---|
| `main.py L941` | STOCK_ALLOCATED | {action} would use {reserved_taken_lb} lb reserved for other sales orders. Allocation enforcement is on, so no stock was moved. | EN |
| `main.py L997` | ALLOCATION_NOT_ACTIVE | Allocation #{allocation_id} is no longer active | EN |
| `main.py L1376` | RESTORE_STOCK_MISSING | Cannot restore ship transaction #{transaction_id}: posted on-hand cannot cover the restored deduction | EN |
| `main.py L1532` | RESTORE_SPLIT_MISSING | Cannot restore ship transaction #{transaction_id}: its live allocation coverage is missing or too small | EN |
| `main.py L1712` | LINE_NOT_FOUND | Line #{line_id} was not found on order #{order_id} | EN |
| `main.py L1727` | SERVICE_LINE_NOT_ALLOCATABLE | Service line #{line_id} does not represent inventory | EN |
| `main.py L1735` | ORDER_NOT_ALLOCATABLE | Order {line['order_number']} / line #{line_id} is not open for allocation | EN |
| `main.py L1820` | INVALID_ALLOCATION_QUANTITY | quantity_lb must be greater than zero | EN |
| `main.py L1844` | LOT_NOT_FOUND | Lot #{lot_id} not found | EN |
| `main.py L1874` | OVER_ALLOCATION | {sku}: requested {quantity_lb} lb, coverable {coverable} lb | EN |
| `main.py L12299` | 409 | Product '{req.product_name}' already exists | EN |
| `main.py L12355` | 409 | Product '{req.product_name}' already exists | EN |
| `main.py L12415` | 404 | Lot ID {lot_id} not found | EN |
| `main.py L12425` | 400 | Lot is already assigned to {lot['product_name']} | EN |
| `main.py L12436` | 404 | Target product ID {req.to_product_id} not found | EN |
| `main.py L12439` | KOSHER_LOT_REASSIGN_REFUSED | Extra-kosher product and lot identities cannot be reassigned; use the approved count or ticket path. | EN |
| `main.py L12444` | 403 | {'blocked': True, 'warning': f"BLOCKED: Cannot merge lots from private-label SKU '{lot['product_name']}'. Private-label products are identity-protected and cannot be merged or consolidated. If this is a correction, use reason_code 'incorrect_receive' or 'data_entry_error' instead.", 'source_product': lot['product_name'], 'source_label_type': lot['label_type']} | EN |
| `main.py L12455` | 403 | {'blocked': True, 'warning': f"BLOCKED: Cannot merge lots into private-label SKU '{to_product['name']}'. Private-label products are identity-protected and cannot be merged or consolidated. If this is a correction, use reason_code 'incorrect_receive' or 'data_entry_error' instead.", 'target_product': to_product['name'], 'target_label_type': to_product['label_type']} | EN |
| `main.py L12571` | 409 | Product '{req.product_name}' already exists | EN |
| `main.py L12730` | 404 | Product ID {product_id} not found | EN |
| `main.py L12756` | 400 | Invalid action: {req.action} | EN |
| `main.py L12831` | 404 | Batch product ID {batch_id} not found | EN |
| `main.py L12952` | 409 | Customer '{req.name}' already exists | EN |
| `main.py L12967` | 400 | No fields to update | EN |
| `main.py L12979` | 404 | Customer not found | EN |
| `main.py L12984` | 404 | Customer not found | EN |
| `main.py L16281` | ORDER_NOT_FOUND | Order #{order_id} not found | EN |
| `main.py L16309` | ALLOCATION_QUANTITY_REQUIRED | quantity_lb is required for manual allocation | EN |
| `main.py L16315` | MANUAL_ALLOCATION_CANNOT_EXPIRE | expires_at is only valid for auto_fifo allocations | EN |
| `main.py L16348` | INVALID_AUTO_FIFO_REQUEST | auto_fifo chooses its own lots; omit lot_id and source | EN |
| `main.py L16355` | INVALID_ALLOCATION_EXPIRY | expires_at must include a timezone offset or Z | EN |
| `main.py L16361` | INVALID_ALLOCATION_EXPIRY | expires_at must be in the future | EN |
| `main.py L16394` | OVER_ALLOCATION | Only {quantity - to_allocate} of {quantity} lb could be allocated FIFO | EN |
| `main.py L16488` | ALLOCATION_NOT_FOUND | Allocation #{allocation_id} not found on order #{order_id} | EN |
| `main.py L16516` | ALLOCATION_NOT_ACTIVE | Allocation #{allocation_id} is not active | EN |
| `main.py L16552` | RECEIVED_AT_REQUIRED | received_at is required and cannot be null or empty | EN |
| `main.py L16560` | INVALID_RECEIVED_AT | received_at must be an ISO-8601 timestamp with a timezone offset or Z | EN |
| `main.py L16569` | INVALID_RECEIVED_AT | received_at must be an ISO-8601 timestamp with a timezone offset or Z | EN |
| `main.py L16576` | INVALID_RECEIVED_AT | received_at must include a timezone offset or Z | EN |
| `main.py L16583` | RECEIVED_AT_IN_FUTURE | received_at cannot be in the future | EN |
| `main.py L16601` | LOT_NOT_FOUND | Lot #{lot_id} not found | EN |
| `main.py L19335` | 404 | Product {product_id} not found | EN |
| `main.py L19484` | 404 | Product ID {product_id} not found | EN |
| `main.py L19582` | 404 | Product ID {product_id} not found | EN |
| `main.py L19613` | 404 | Product ID {product_id} not found | EN |
| `main.py L19618` | 404 | Ingredient product ID {req.ingredient_product_id} not found | EN |
| `main.py L19655` | 404 | BOM line ID {line_id} not found | EN |
| `main.py L19702` | 404 | BOM line ID {line_id} not found | EN |
| `main.py L19767` | 404 | Finished good ID {req.finished_product_id} not found | EN |
| `main.py L19772` | 404 | Component product ID {req.component_product_id} not found | EN |
| `main.py L19805` | 404 | Mapping ID {mapping_id} not found | EN |
| `main.py L19882` | 404 | Source lot ID {req.source_lot_id} not found | EN |
| `main.py L19888` | 404 | Target lot ID {req.target_lot_id} not found | EN |
| `main.py L19892` | 400 | Source lot {source['lot_code']} (id={req.source_lot_id}) is already merged. Cannot merge an already-merged lot. | EN |
| `main.py L19897` | 400 | Target lot {target['lot_code']} (id={req.target_lot_id}) is already merged. Cannot merge into an already-merged lot. | EN |
| `main.py L19904` | 400 | Cannot merge lots from different products. Source lot {source['lot_code']} is product_id={source['product_id']}, target lot {target['lot_code']} is product_id={target['product_id']}. | EN |
| `main.py L19911` | KOSHER_LOT_MERGE_REFUSED | Extra-kosher lots cannot be merged; each lot keeps its own tier and owner approval. | EN |
| `main.py L20060` | 400 | cases parameter required for finished goods | EN |
| `main.py L20072` | 404 | No batch product linked to '{pname}'. Add a product_bom mapping. | EN |
| `main.py L20081` | 400 | No case_size_lb set for '{pname}' | EN |
| `main.py L20088` | 400 | No default_batch_lb set for batch product '{batch_product_name}' | EN |
| `main.py L20098` | 400 | Product '{pname}' is type '{ptype}', expected 'finished' or 'batch' | EN |
| `main.py L20112` | 404 | No BOM found for batch product '{batch_product_name}' | EN |
| `main.py L20237` | 400 | date must be YYYY-MM-DD format | EN |
| `main.py L20361` | 400 | date must be YYYY-MM-DD format | EN |
| `main.py L20691` | INVALID_QUANTITY | planned_qty must be a positive number | EN |
| `main.py L20695` | INVALID_UNIT | {run_type} planned_unit must be one of {', '.join(PRODUCTION_RUN_RULES[run_type]['units'])} | EN |
| `main.py L20701` | INVALID_QUANTITY | Pans must be whole numbers | EN |
| `main.py L20704` | PAN_YIELD_REQUIRED | Recipe has no default_batch_lb; plan in lb | EN |
| `main.py L20713` | CASE_WEIGHT_REQUIRED | '{product.get('name')}' has no case_size_lb; plan this SKU in lb | EN |
| `main.py L20720` | INVALID_QUANTITY | planned_qty is below 0.0001 lb, the smallest quantity a run can store | EN |
| `main.py L20741` | PRODUCT_NOT_FOUND | Product id {product_id} not found | EN |
| `main.py L20755` | PRODUCT_NOT_SCHEDULABLE | '{product['name']}' {reason} for a {run_type} run | EN |
| `main.py L20768` | PRODUCTION_LINE_NOT_FOUND | Production line {line_id} not found | EN |
| `main.py L20802` | RUN_NOT_FOUND | Production run {run_id} not found | EN |
| `main.py L20809` | RUN_NOT_ACTIVE | Production run {run['id']} is '{run['status']}'; {action} requires a planned or in-progress run | EN |
| `main.py L20930` | RUN_NOT_FOUND | Production run {run_id} not found | EN |
| `main.py L20962` | INVALID_STATUS | status must be one of {', '.join(PRODUCTION_RUN_STATUSES)} | EN |
| `main.py L21012` | NO_FIELDS | No fields to update | EN |
| `main.py L21017` | RUN_NOT_EDITABLE | Production run {run_id} is '{run['status']}' and can no longer be edited | EN |
| `main.py L21024` | INVALID_STATUS_TRANSITION | PATCH may only set status to 'planned' or 'in_progress'. Use POST /production/runs/{run_id}/complete or POST /production/runs/{run_id}/cancel. | EN |
| `main.py L21042` | RUN_OVERCOVERED | Coverage on run {run_id} is {_fmt_number(covered)} lb; planned quantity cannot drop below it (requested {_fmt_number(planned_lb)} lb) | EN |
| `main.py L21053` | INVALID_DATE | planned_date cannot be null | EN |
| `main.py L21151` | RUN_NOT_FOUND | Production run {run_id} not found | EN |
| `main.py L21234` | INVALID_QUANTITY | qty_lb must be a positive number | EN |
| `main.py L21240` | INVALID_QUANTITY | qty_lb is below 0.0001 lb, the smallest quantity coverage can store | EN |
| `main.py L21244` | DUPLICATE_LINE | Line #{item.sales_order_line_id} appears more than once | EN |
| `main.py L21262` | LINE_NOT_FOUND | Sales order line(s) not found: {missing} | EN |
| `main.py L21278` | LINE_NOT_FOUND | Sales order line(s) not found on order #{order_id} | EN |
| `main.py L21293` | SERVICE_LINE_NOT_COVERABLE | Line #{lid} is a service line and does not represent inventory | EN |
| `main.py L21297` | LINE_NOT_OPEN | Line #{lid} on order {line['order_number']} is '{line['line_status']}' | EN |
| `main.py L21310` | LINE_PRODUCT_MISMATCH | "line's product is not packed from this batch" if run['run_type'] in ('bake', 'coconut') else f"Line #{lid} is for '{line['product_name']}', not the run's product" | EN |
| `main.py L21317` | COVERAGE_EXCEEDS_REMAINING | Line #{lid} has {_fmt_number(remaining)} lb remaining; cannot cover {_fmt_number(qty)} lb | EN |
| `main.py L21327` | RUN_OVERCOVERED | Coverage totals {_fmt_number(total)} lb but run {run_id} plans {_fmt_number(planned)} lb | EN |
| `main.py L21898` | 400 | Invalid start_date format: '{start_date_str}'. Use YYYY-MM-DD. | EN |
| `main.py L21910` | error | No working days in the specified horizon | EN |
| `main.py L22007` | 400 | confirm action requires a 'runs' array | EN |
| `main.py L22020` | 400 | Unknown line_code: '{line_code}' | EN |
| `main.py L22026` | 400 | Invalid date: '{run_date_str}' | EN |
| `main.py L22030` | 400 | Each run requires a 'product_id' | EN |
| `main.py L22081` | 400 | Invalid start_date: '{start_date_str}' | EN |
| `main.py L22150` | 400 | Missing required field: 'action'. Use 'suggest', 'confirm', or 'current'. | EN |
| `main.py L22162` | 400 | Unknown action: '{action}'. Use 'suggest', 'confirm', or 'current'. | EN |

## Runtime or fragment (399)

| Source at base | Code or display path | English or source template | Spanish |
|---|---|---|---|
| `assistant_replies.py L160` | REASON_WORDS_REQUIRED | Say in your own words why the amount is off. | Diga con sus propias palabras por qué la cantidad no cuadra. |
| `assistant_replies.py L162` | LOT_IDENTITY_CHANGED | This lot changed. Prepare a new draft using its current tag. | Este lote cambió. Prepare otro borrador con su etiqueta actual. |
| `assistant_replies.py L183` | LOT_MERGED | Este lote se unió a otro. Prepare el borrador con el lote que quedó activo. | EN |
| `assistant_replies.py L184` | LOT_SUPPLIER_MISMATCH | Este lote pertenece a otro proveedor. Reciba la entrega en un lote nuevo. | EN |
| `assistant_replies.py L185` | LOT_CODE_TAKEN | Ese código de lote ya está en uso. Prepare otro borrador con un código disponible. | EN |
| `assistant_replies.py L191` | INVALID_PACK | El producto a granel y el producto terminado deben ser diferentes. | EN |
| `assistant_replies.py L192` | INPUT_PLAN_CHANGED | Los ingredientes, lotes o cantidades cambiaron. Prepare otro borrador para revisar el plan actual. | EN |
| `assistant_replies.py L197` | DUPLICATE_LOT_CONFIRMATION | Hay más de una confirmación para el mismo lote. Confirme cada lote una sola vez. | EN |
| `assistant_replies.py L198` | UNUSED_LOT_CONFIRMATION | Solo debe confirmar los lotes que consume este borrador. | EN |
| `assistant_replies.py L199` | PALLET_MOVE_REQUIRED | Este lote necesita un movimiento confirmado a producción dentro de las últimas 24 horas. | EN |
| `assistant_replies.py L200` | DUPLICATE_EXCLUSION | El mismo ingrediente se excluyó más de una vez. Excluya cada ingrediente una sola vez. | EN |
| `assistant_replies.py L202` | SUBSTITUTION_REASON_REQUIRED | Escriba el motivo para sustituir o excluir un ingrediente. | EN |
| `assistant_replies.py L206` | ACTOR_REQUIRED | Inicie sesión con su usuario personal para registrar esta acción. | EN |
| `assistant_replies.py L207` | BACKFILL_OWNER_ONLY | Solo el dueño puede registrar una entrada de hace más de 14 días. | EN |
| `assistant_replies.py L208` | OCCURRED_AT_IN_FUTURE | La hora de la entrada está más de 5 minutos en el futuro. Corrija la fecha y la hora. | EN |
| `assistant_replies.py L209` | OCCURRED_AT_BACKFILL_REQUIRED | La entrada es de hace más de 14 días. El dueño debe registrarla como entrada histórica. | EN |
| `assistant_replies.py L210` | AMBIGUOUS_EVENT_TIME | Se indicaron dos fechas u horas para la misma entrada. Indique una sola. | EN |
| `assistant_replies.py L211` | WARNING_NOT_ACKNOWLEDGED | Confirme las advertencias que aparecen en el borrador antes de registrar. | EN |
| `assistant_replies.py L212` | OPEN_SALES_ORDER_EXISTS | Este cliente tiene pedidos abiertos. Confirme que este envío fuera de pedido es intencional. | EN |
| `assistant_replies.py L214` | CUSTOMER_NAME_REQUIRED | Escriba el nombre del cliente. | EN |
| `assistant_replies.py L215` | CUSTOMER_ALREADY_EXISTS | Ese cliente ya existe. Elija el cliente existente. | EN |
| `assistant_replies.py L218` | DUPLICATE_LINE | La misma línea del pedido aparece más de una vez. Incluya cada línea una sola vez. | EN |
| `assistant_replies.py L219` | SERVICE_STANDALONE_UNSUPPORTED | Los cargos de servicio deben enviarse contra un pedido. | EN |
| `assistant_replies.py L220` | SHIP_NOT_SAME_DAY | Este envío es de otro día de planta. Solo el dueño o el personal de piso pueden confirmarlo. | EN |
| `assistant_replies.py L221` | SHIPMENT_REQUIRED | Registre el envío antes de cerrar el pedido como enviado. | EN |
| `assistant_replies.py L222` | EXTERNAL_ORDER_REFERENCE_CONFLICT | La referencia externa ya corresponde a otro pedido con datos diferentes. Revísela en Oficina. | EN |
| `assistant_replies.py L223` | EXTERNAL_ORDER_REFERENCE_EXISTS | Ya existe un pedido con esa referencia externa. Abra el pedido existente. | EN |
| `assistant_replies.py L224` | QUANTITY_REQUIRED | Falta la cantidad y su unidad en una línea del pedido. | EN |
| `assistant_replies.py L226` | AMBIGUOUS_REASON | Se indicaron dos motivos para la corrección. Elija un solo motivo de la lista. | EN |
| `assistant_replies.py L227` | NOTE_REQUIRED | Este motivo necesita una nota que explique qué pasó. | EN |
| `assistant_replies.py L232` | SHORTAGE_SET_CHANGED | Los faltantes abiertos de este lote cambiaron. Prepare otro borrador. | EN |
| `assistant_replies.py L233` | SHORTAGE_OPEN_RESOLVE_INSTEAD | Este lote tiene un faltante abierto. Resuélvalo en Excepciones en vez de cubrirlo con otra entrada. | EN |
| `assistant_replies.py L234` | PHOTO_REQUIRED | Esta entrada necesita una foto de evidencia. Adjunte la foto correspondiente. | EN |
| `assistant_replies.py L235` | AMBIGUOUS_ATTACHMENT | Se indicaron dos referencias para la misma foto. Elija una sola foto. | EN |
| `assistant_replies.py L239` | ATTACHMENT_WRONG_USER | Esta foto pertenece a otro usuario. Adjunte una foto desde su propia sesión. | EN |
| `assistant_replies.py L240` | ATTACHMENT_WRONG_ACTOR | Esta foto pertenece a otro usuario. Adjunte una foto desde su propia sesión. | EN |
| `assistant_replies.py L241` | ATTACHMENT_WRONG_CONTEXT | Esta foto ya pertenece a otra entrada o excepción. Adjunte la foto correspondiente a esta entrada. | EN |
| `assistant_replies.py L243` | ATTACHMENT_SIZE_LIMIT | El archivo está vacío o supera el tamaño permitido. Adjunte un archivo más pequeño. | EN |
| `assistant_replies.py L244` | ATTACHMENT_ALREADY_LINKED | Esta foto ya está vinculada a otra entrada. Adjunte una foto para esta entrada. | EN |
| `assistant_replies.py L245` | TICKET_EXPIRED | Este borrador venció. Prepare otro borrador con los datos actuales. | EN |
| `assistant_replies.py L247` | TICKET_WRONG_USER | Solo la persona que preparó este borrador puede registrarlo. | EN |
| `assistant_replies.py L251` | PRODUCT_AMBIGUOUS | Hay varios productos con ese nombre. Elija el producto exacto. | EN |
| `assistant_replies.py L253` | IDS_REQUIRED | Primero elija el producto, proveedor o cliente de las opciones de Factory Ledger. | EN |
| `assistant_replies.py L310` | DRAFT_BLOCKED | Faltan datos o confirmaciones en el borrador | EN |
| `assistant_replies.py L383` | (result.get('error_detail') or {}).get('code') | str(detail) | EN |
| `assistant_service.py L28` | CODE | MESSAGE_ES if es else MESSAGE | MESSAGE_ES |
| `batch_yield.py L162` | DIFFERENCE | {lot['product_name']} lot {lot['lot_code']}: this pack uses more than one batch, so the newest batch ({lot['lot_code']}) stays open; the older ones are finished. | {lot['product_name']} lote {lot['lot_code']}: este empaque usa más de un lote, así que el más nuevo ({lot['lot_code']}) queda abierto; los anteriores se terminan. |
| `batch_yield.py L210` | DIFFERENCE | {entry['product_name']} lot {entry['lot_code']}: booked {_fmt(entry['booked_lb'])} lb; {'this finishes the batch' if entry['kind'] == 'finished' else 'packed more than the batch has'} with {words} (batch total {entry['difference_pct']}%). The batch ends at zero.{tail} | {entry['product_name']} lote {entry['lot_code']}: registrado {_fmt(entry['booked_lb'])} lb; {'esto termina el lote' if entry['kind'] == 'finished' else 'se empacó más de lo que tiene el lote'} con {words_es} (total {entry['difference_pct']}%). El lote queda en cero.{tail_es} |
| `dashboard/assistant-display.js L11` | screen | Missing receipt | EN |
| `dashboard/assistant-display.js L13` | screen | Missing production | EN |
| `dashboard/assistant-display.js L16` | screen | Shipped but not recorded | EN |
| `dashboard/assistant-display.js L17` | screen | Used in production but not recorded | EN |
| `dashboard/assistant-display.js L30` | screen | This action is not allowed for your role | EN |
| `dashboard/assistant-display.js L31` | screen | Not enough stock | EN |
| `dashboard/assistant-display.js L32` | screen | Extra-kosher receiving is not allowed | EN |
| `dashboard/dashboard-runtime.js L18` | screen | Access unavailable — refresh the page or contact the administrator | EN |
| `dashboard/dashboard-runtime.js L91` | screen | Name selection did not load. Refresh the page. Nothing was recorded. | EN |
| `dashboard/dashboard.js L262` | warn | Production calendar product categorized as OTHER: | EN |
| `dashboard/dashboard.js L348` | screen | Plant date unavailable | EN |
| `dashboard/dashboard.js L402` | screen | Plant date unavailable | EN |
| `dashboard/dashboard.js L423` | warn | Production calendar made row omitted from classified counts: | EN |
| `dashboard/dashboard.js L446` | warn | Production calendar packed row omitted from classified case counts: | EN |
| `dashboard/dashboard.js L575` | screen | Failed to load data. | EN |
| `dashboard/dashboard.js L644` | screen | Failed to load data. | EN |
| `dashboard/dashboard.js L683` | Error | &#96;HTTP &#36;{res.status}: &#36;{body}&#96; | EN |
| `dashboard/dashboard.js L842` | screen | Recent entries could not be loaded. | EN |
| `dashboard/dashboard.js L926` | screen | Failed to load production calendar | EN |
| `dashboard/dashboard.js L1250` | screen | Could not load consumed lots. Try again. | EN |
| `dashboard/dashboard.js L1361` | screen | Failed to load finished goods | EN |
| `dashboard/dashboard.js L1448` | screen | Failed to load batch inventory | EN |
| `dashboard/dashboard.js L1567` | screen | Failed to load ingredients | EN |
| `dashboard/dashboard.js L1665` | screen | Failed to load shipments | EN |
| `dashboard/dashboard.js L1723` | screen | Failed to load receipts | EN |
| `dashboard/dashboard.js L1788` | screen | Failed to load daily entries | EN |
| `dashboard/dashboard.js L1855` | Error | &#96;HTTP &#36;{res.status}: &#36;{text}&#96; | EN |
| `dashboard/dashboard.js L2078` | screen | Failed to load notes | EN |
| `dashboard/dashboard.js L2259` | screen | Search unavailable. Edit the search to retry; no reference selected. | EN |
| `dashboard/dashboard.js L2530` | screen | Couldn’t export sales orders. Please try again. | EN |
| `dashboard/dashboard.js L2552` | Error | &#96;HTTP &#36;{response.status}: &#36;{body}&#96; | EN |
| `dashboard/dashboard.js L2569` | screen | Couldn’t export the orders matrix. Please try again. | EN |
| `dashboard/dashboard.js L2761` | screen | Couldn’t open the customer PO. Please try again. | EN |
| `dashboard/dashboard.js L3506` | screen |  The page could not refresh; reload it to see the saved order. | EN |
| `dashboard/dashboard.js L3516` | screen | Factory Ledger did not answer, so the last change may or may not be saved.  | EN |
| `dashboard/dashboard.js L3519` | screen | Factory Ledger did not answer, so the last change may or may not be saved. Reload the page and check the order before saving again. | EN |
| `dashboard/dashboard.js L3613` | screen | Search failed:  | EN |
| `dashboard/dashboard.js L3695` | screen | Expiry unavailable | EN |
| `dashboard/dashboard.js L3746` | screen | Product not recorded | EN |
| `dashboard/dashboard.js L3786` | screen | Auto FIFO chooses its own lots. Clear the manual lot selection and try again. | EN |
| `dashboard/dashboard.js L4042` | screen | Couldn’t open the packing slip. Please try again. | EN |
| `dashboard/dashboard.js L4054` | Error | blocked | EN |
| `dashboard/dashboard.js L4056` | Error | nothing to pick | EN |
| `dashboard/dashboard.js L4061` | screen | Couldn’t open the pick sheet. Please try again. | EN |
| `dashboard/dashboard.js L4106` | screen | Ready to ship could not be confirmed. Refresh the order before trying again. | EN |
| `dashboard/dashboard.js L4106` | screen | The ready-to-ship note could not be loaded. Refresh the order before changing this mark. | EN |
| `dashboard/dashboard.js L4125` | screen | State unavailable | EN |
| `dashboard/dashboard.js L4126` | screen | Fulfillment unavailable | EN |
| `dashboard/dashboard.js L4128` | screen | The recorded mark details could not be loaded. Changing the mark will try to load them again. | EN |
| `dashboard/dashboard.js L4158` | screen | Header editing is unavailable after pounds have shipped. | EN |
| `dashboard/dashboard.js L4172` | screen | Product not recorded | EN |
| `dashboard/dashboard.js L4179` | screen | A remaining quantity is not recorded for this line. | EN |
| `dashboard/dashboard.js L4181` | screen | Pallet estimate unavailable. | EN |
| `dashboard/dashboard.js L4300` | screen | Failed to load expected receipts | EN |
| `dashboard/dashboard.js L4564` | screen | Expected qty must be a number \u2014  | EN |
| `dashboard/dashboard.js L4694` | screen | Extraction failed. | EN |
| `dashboard/dashboard.js L5297` | screen | Extraction failed. | EN |
| `dashboard/dashboard.js L6007` | screen | Request failed. | EN |
| `dashboard/dashboard.js L6253` | screen | Review the lot timeline for missing receipts or excess consumption. | EN |
| `dashboard/dashboard.js L6254` | screen | Production missing ingredient usage | EN |
| `dashboard/dashboard.js L6255` | screen | Shipments missing line details | EN |
| `dashboard/dashboard.js L6256` | screen | Lots missing received dates | EN |
| `dashboard/dashboard.js L6257` | screen | Lots missing supplier lot codes | EN |
| `dashboard/dashboard.js L6258` | screen | Packed products missing case weight | EN |
| `dashboard/dashboard.js L6271` | Error | Failed | EN |
| `dashboard/dashboard.js L6273` | Error | Incomplete health check | EN |
| `dashboard/dashboard.js L6302` | screen | Health check unavailable. Open details to retry. | EN |
| `dashboard/dashboard.js L6303` | screen | Health checks could not be loaded. Retry to check the ledger; no score is available. | EN |
| `dashboard/dashboard.js L6407` | screen | failed background refresh | EN |
| `dashboard/entry.js L50` | screen | Could not reach FL. Check the connection, then tap Try again. | EN |
| `dashboard/entry.js L50` | screen | FL had a problem answering. Tap Try again; if it keeps failing, tell the office. | EN |
| `dashboard/entry.js L50` | screen | No se pudo conectar con FL. Revisa la conexión y toca Intentar de nuevo. | EN |
| `dashboard/entry.js L82` | screen | missing_production | EN |
| `dashboard/entry.js L82` | screen | missing_receipt | EN |
| `dashboard/entry.js L104` | screen | missing_receipt | EN |
| `dashboard/entry.js L143` | choose | Source batch or bulk item | Lote de producción o producto a granel de origen |
| `dashboard/entry.js L186` | problem | Load the available lots before choosing shipped lots. | Carga los lotes disponibles antes de elegir los lotes enviados. |
| `dashboard/entry.js L200` | choose | Sales order | Pedido de venta |
| `dashboard/entry.js L260` | problem | Write a note for a substitution with reason Other. | Escribe una nota para una sustitución con motivo Otro. |
| `dashboard/exceptions-guide.js L14` | screen | A received ingredient lot is short by less than one bag: count it at zero, within its cumulative allowance (less than one receipt pack and at most 100 lb). A larger shortage needs a paired wrong-lot move from the lot really used; Receive it first if needed, then close as missing_movement with the move receipt. Or void and re-enter the wrong entry (voided), or close unverified with a note, keeping its book balance. | EN |
| `dashboard/exceptions-guide.js L14` | screen | Un ingrediente recibido tiene faltante menor de una bolsa: cuéntalo en cero dentro de su límite acumulado (menos de un envase recibido y máximo 100 lb). Un faltante mayor necesita un movimiento pareado desde el lote que se usó; Recíbelo primero si hace falta, luego cierra como missing_movement con su recibo. O anula y vuelve a registrar la entrada equivocada (voided), o cierra unverified con nota, conservando su saldo. | EN |
| `dashboard/exceptions-guide.js L25` | screen | You cannot count it now and no other fix fits, but you know what happened. | EN |
| `dashboard/exceptions-guide.js L103` | screen | Something in the records does not add up, or is missing. | EN |
| `dashboard/exceptions-guide.js L146` | PRE_MAKE_ADJUST | Stock was added to a lot shortly before a make used it. The owner checks it was real. | Se agregó inventario a un lote poco antes de que una producción lo usara. El dueño revisa que fuera real. |
| `dashboard/exceptions.js L5` | screen | Link missing movement receipt | EN |
| `dashboard/exceptions.js L61` | screen | Already shipped. Nothing was changed and no customer was contacted: | EN |
| `dashboard/exceptions.js L95` | problem | Paste (name)'s exact go-ahead words. | Pega las palabras exactas de la autorización de (name). |
| `dashboard/exceptions.js L105` | screen | Already shipped: not changed. Follow up with the customer. | EN |
| `dashboard/exceptions.js L155` | notice | First 1,000 items shown. | Se muestran los primeros 1.000 elementos. |
| `dashboard/exceptions.js L185` | screen | missing_movement | EN |
| `dashboard/exceptions.js L214` | notice | Recorded decision — receipt  | Decisión registrada — recibo  |
| `dashboard/fl-assistant.js L13` | screen | Factory Ledger is temporarily unavailable — try again in a minute. | EN |
| `dashboard/fl-assistant.js L14` | screen | Couldn’t complete that request. Please try again. | EN |
| `dashboard/fl-assistant.js L22` | screen | FL could not complete this request. Please check the details. | EN |
| `dashboard/fl-assistant.js L23` | screen | Request failed | Solicitud fallida |
| `dashboard/fl-assistant.js L79` | screen | Upload failed — tap to retry | EN |
| `dashboard/fl-assistant.js L239` | screen | Missing FL result | EN |
| `dashboard/fl-assistant.js L372` | screen | packing-slip-expired | EN |
| `dashboard/fl-assistant.js L386` | screen | FL returned no receipt number. | EN |
| `dashboard/fl-assistant.js L389` | screen | Same entry, same receipt. Your retry did not create another entry. | EN |
| `dashboard/fl-assistant.js L581` | screen | request_failed | EN |
| `dashboard/fl-assistant.js L604` | screen | request_failed | EN |
| `dashboard/fl-assistant.js L944` | screen | No se pudo cargar la configuración de Factory Ledger. Actualiza la página. No se registró nada. | EN |
| `dashboard/fl-assistant.js L980` | notice | Tell me what the photo is for, then press Send. | Dime para qué es la foto y después pulsa Enviar. |
| `dashboard/fl-assistant.js L1018` | notice | Send one correction photo with a message. Remove the first photo to replace it. | Envía una foto de corrección por mensaje. Quita la primera foto para reemplazarla. |
| `dashboard/fl-assistant.js L1068` | screen | FL did not confirm a private evidence attachment. | EN |
| `dashboard/fl-assistant.js L1085` | notice | Send at most five photos with a message. | Envía hasta cinco fotos con un mensaje. |
| `dashboard/history.js L13` | Error | HTTP '+response.status | EN |
| `dashboard/history.js L16` | screen | Status unavailable | EN |
| `dashboard/history.js L18` | text | li | (line.product_name\|\|'Unknown product')+' · '+Number(line.quantity_lb).toLocaleString('en-US')+(['ingredient','batch','finished'].includes(line.product_type)?' lb':' stock units (unit unavailable)')+(line.lot_code?' · Lot '+line.lot_code:'')+(line.on_hold?' · ON HOLD'+(line.hold_why?' ('+line.hold_why+' / '+line.hold_why_es+')':''):'') |
| `dashboard/history.js L21` | screen |  was not found in this date/type scope. Change the date or type to locate it. | EN |
| `dashboard/history.js L22` | screen | History unavailable. Select Load history to retry.  | EN |
| `dashboard/key-session.js L41` | Error | result.detail?.message \|\| 'Sign-in request failed. Please try again. | EN |
| `dashboard/key-session.js L227` | screen | Sign out failed. Try again before handing over this device. | EN |
| `dashboard/key-session.js L266` | Error | Complete the pending sign-in first. | EN |
| `dashboard/ledger-ticket.js L37` | errorText | error.result\|\|{detail:{message:error.message}} | en |
| `dashboard/ledger-ticket.js L38` | errorText | error.result\|\|{detail:{message:error.message}} | en |
| `dashboard/ledger-ticket.js L77` | screen | Already RECORDED as  | EN |
| `dashboard/ledger-ticket.js L128` | t | Record is off: '+bad+(bad===1?' amount is':' amounts are')+' negative. Fix '+(bad===1?'it':'them')+' first. | Registrar está apagado: '+bad+(bad===1?' cantidad es negativa':' cantidades son negativas')+'. Corrígelas primero. |
| `dashboard/ledger-ticket.js L169` | screen | Already RECORDED as  | EN |
| `dashboard/ledger-ui.js L62` | screen | No answer from FL within 20 seconds — this is NOT confirmed. Press Record again to check: it reuses the same ticket and cannot record twice. | EN |
| `dashboard/ledger-ui.js L63` | screen | Could not reach FL — this is NOT confirmed. Check the connection, then press Record again (same ticket). | EN |
| `dashboard/ledger-ui.js L63` | screen | No se pudo contactar a FL — esto NO está confirmado. Revisa la conexión y presiona Registrar otra vez (mismo ticket). | EN |
| `dashboard/ledger-ui.js L67` | ASSISTANT_OFFLINE | Assistant offline | Asistente sin conexión |
| `dashboard/ledger-ui.js L67` | KOSHER_ATTESTATION | Kosher approval | Aprobación kosher |
| `dashboard/ledger-ui.js L67` | KOSHER_OVERRIDE | Kosher override | Excepción kosher |
| `dashboard/ledger-ui.js L67` | LATE_ENTRY | Late entry | Registro tardío |
| `dashboard/ledger-ui.js L67` | LOT_REHOLD | Back on hold (owner) | Retenido de nuevo (dueño) |
| `dashboard/ledger-ui.js L67` | NEGATIVE_BALANCE | Negative stock balance | Saldo de inventario negativo |
| `dashboard/ledger-ui.js L67` | PRE_MAKE_ADJUST | Adjustment before a make | Ajuste antes de una producción |
| `dashboard/ledger-ui.js L67` | SHORTAGE | Stock shortage | Faltante de inventario |
| `dashboard/ledger-ui.js L67` | UNIDENTIFIED_LOT | Unidentified lot | Lote sin identificar |
| `dashboard/ledger-ui.js L99` | screen | Missing production | EN |
| `dashboard/ledger-ui.js L99` | screen | Missing receipt | EN |
| `dashboard/ledger-ui.js L99` | screen | missing_production | EN |
| `dashboard/ledger-ui.js L99` | screen | missing_receipt | EN |
| `dashboard/ledger-ui.js L101` | screen | Shipped but not recorded | EN |
| `dashboard/ledger-ui.js L101` | screen | Used in production but not recorded | EN |
| `dashboard/ledger-ui.js L108` | screen | missing_production | EN |
| `dashboard/ledger-ui.js L108` | screen | missing_receipt | EN |
| `dashboard/ledger-ui.js L111` | screen | Made or packed but not recorded | EN |
| `dashboard/ledger-ui.js L116` | screen | ON HOLD — cannot ship until (name) releases it | EN |
| `dashboard/ledger-ui.js L116` | screen | RETENIDO — no se puede enviar hasta que (name) lo libere | EN |
| `dashboard/ledger-ui.js L188` | screen | NOT recorded —  | EN |
| `dashboard/ledger-ui.js L205` | problem | Tap your name instead. | Toca tu nombre. |
| `dashboard/lot-history.js L12` | Error | &#96;Unable to load lot history (HTTP &#36;{response.status}).&#96; | EN |
| `dashboard/lot-history.js L23` | screen | Lot not recorded | EN |
| `dashboard/lot-history.js L23` | screen | Supplier not recorded | EN |
| `dashboard/pick-sheet.js L27` | screen | Customer not recorded | EN |
| `dashboard/pick-sheet.js L46` | screen | Product not recorded | EN |
| `dashboard/pick-sheet.js L99` | screen | Part of this order already shipped. This sheet shows only what is left. | Una parte ya se envió. Esta hoja muestra solo lo que falta. |
| `dashboard/pin.js L27` | notice | error.labels ? ui.t(...error.labels) : error.message | EN |
| `dashboard/purchase-requests.js L50` | notice | Saved. (name) and (name) were told. | Guardado. Se avisó a (name) y (name). |
| `dashboard/receipt.js L29` | screen | The batch will be saved and put ON HOLD. (name) is emailed at once. It cannot ship until (name) releases it. | EN |
| `dashboard/receipt.js L30` | screen | The packed lot will be put ON HOLD too and cannot ship until (name) releases it. | EN |
| `dashboard/receipt.js L31` | screen | La tanda se guarda y queda RETENIDA. Se avisa a (name) por correo de inmediato. No se puede enviar hasta que (name) la libere. | EN |
| `dashboard/receipt.js L32` | screen | El lote empacado también quedará RETENIDO y no se puede enviar hasta que (name) lo libere. | EN |
| `dashboard/runs.js L27` | RUN_OVERCOVERED | Coverage exceeds the planned pounds. Reduce coverage or increase the run quantity. | EN |
| `dashboard/runs.js L29` | LINE_NOT_OPEN | This line is cancelled or fully shipped. Remove its coverage and reload the available lines. | EN |
| `dashboard/runs.js L31` | LINE_PRODUCT_MISMATCH | This line is for another product. Remove it from this run. | EN |
| `dashboard/runs.js L34` | NO_FIELDS | Change a field before saving. | EN |
| `dashboard/runs.js L74` | screen | State unavailable | EN |
| `dashboard/runs.js L74` | screen | Status unavailable | EN |
| `dashboard/runs.js L138` | screen | Pans unavailable: no pan yield is recorded. Use pounds. | EN |
| `dashboard/runs.js L150` | screen | Cases unavailable: no case weight is recorded for this product. Use pounds. | EN |
| `dashboard/runs.js L220` | screen | Existing links outside these available lines are preserved; their remaining quantities are unavailable. Set their covered pounds to zero to remove them. | EN |
| `dashboard/shell.js L74` | screen | Search unavailable. Edit the query to retry. | EN |
| `dashboard/shift-summary.js L29` | screen | Request failed | EN |
| `dashboard/shift-summary.js L60` | screen |  · time not recorded | EN |
| `dashboard/shift-summary.js L109` | screen | Expired — awaiting owner rejection | EN |
| `dashboard/shift-summary.js L264` | screen | Connection failed or timed out. | EN |
| `dashboard/shift-summary.js L297` | screen | confirm-missing | EN |
| `dashboard/shift-summary.js L308` | screen | confirm-missing | EN |
| `dashboard/shift-summary.js L431` | screen | confirm-missing | EN |
| `dashboard/shift-summary.js L454` | screen | No se pudo cargar la configuración de Factory Ledger. Actualiza la página. No se registró nada. | EN |
| `dashboard/staff-access.js L85` | notice | Browser approved. It now shows the names. | Navegador aprobado. Ya muestra los nombres. |
| `dashboard/to-make.js L21` | screen | Factory Ledger has no complete recipe for this, so it cannot check every ingredient. | EN |
| `dashboard/to-make.js L25` | screen | Not enough to pack it: | EN |
| `dashboard/trace-report.js L104` | screen | Recorded use is the whole make/pack amount. Estimated share assumes proportional mixing across all recorded production and receipts into each lot; it is not physically verified. Multiple makes, later receipts, losses and missing records can prevent exact attribution. Every possible supplier origin remains in the trace. | EN |
| `dashboard/trace-report.js L116` | screen | A lot on hold cannot ship until the owner releases it. Released holds stay listed with who released them, when, and the note typed at release. | EN |
| `dashboard/update-notice.js L17` | screen | The browser did not open a new tab. Open this address in a new tab yourself: | EN |
| `dashboard/weekly.js L11` | screen | Shift: something is missing | EN |
| `dashboard/weekly.js L66` | screen | Could not load the week:  | EN |
| `dashboard/weekly.js L66` | screen | No se pudo cargar la semana:  | EN |
| `dashboard/wrong-lot.js L47` | t | Lot '+code+' was really used. Which lot was recorded by mistake? | El lote '+code+' se usó realmente. ¿Qué lote se registró por error? |
| `dashboard/wrong-lot.js L65` | t | Recorded by mistake: lot '+move.restored_lot_code | Registrado por error: lote '+move.restored_lot_code |
| `exceptions_enforcement.py L170` | ValueError | entered_at must have a timezone | EN |
| `exceptions_enforcement.py L697` | WILL_CREATE_SHORTAGE | {en} Book balance after: {after} lb. A shortage flag opens for the floor to resolve within {days} business days. | {es} Saldo en el sistema después: {after} lb. Se abre un aviso de faltante que el piso debe resolver en {days} días hábiles. |
| `exceptions_enforcement.py L897` | ValueError | must not be blank | EN |
| `exceptions_enforcement.py L1719` | DECLINED_BY_OWNER | note | EN |
| `expected_receipt_tickets.py L164` | POSSIBLE_DUPLICATE | An identical expected delivery was recorded as {row['receipt_number']}. | Una entrega idéntica se registró como {row['receipt_number']}. |
| `extraction.py L52` | ValueError | date must be YYYY-MM-DD or null | EN |
| `extraction.py L56` | ValueError | date must be YYYY-MM-DD or null | EN |
| `extraction.py L71` | ValueError | quantity must be a finite number &gt; 0 | EN |
| `extraction.py L99` | ValueError | quantity must be a finite number &gt; 0 | EN |
| `extraction.py L110` | ValueError | unit_price must be a finite number &gt;= 0 or null | EN |
| `extraction.py L283` | ExtractionError | ANTHROPIC_API_KEY is not configured | EN |
| `extraction.py L294` | ExtractionError | Unknown document kind: {kind} | EN |
| `extraction.py L297` | ExtractionError | Unsupported mime type: {mime_type} | EN |
| `extraction.py L299` | ExtractionError | File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit | EN |
| `extraction.py L328` | ExtractionError | Vision API call failed: {exc} | EN |
| `extraction.py L334` | ExtractionError | Model returned no structured extraction | EN |
| `extraction.py L339` | ExtractionError | Extraction did not match schema: {exc} | EN |
| `extraction.py L342` | ExtractionError | No product lines found on the document | EN |
| `fl_assistant.py L808` | ORDER_REQUIRED | Resolve the order first. | EN |
| `fl_assistant.py L1023` | INVALID_RECEIPT | Supply an exact FL receipt number. | EN |
| `formula_entry.py L103` | MAKE_REASON_NOTE_REQUIRED | Write a note for {name}: the reason is Other. | Escribe una nota para {name}: el motivo es Otro. |
| `formula_entry.py L201` | NO_INGREDIENTS_USED | Record at least one ingredient used. | Registra al menos un ingrediente usado. |
| `kosher_oats.py L85` | ValueError | type the reason for the override (at least {MIN_REASON} characters) | EN |
| `kosher_oats.py L315` | violations | batch | EN |
| `kosher_oats.py L356` | violations | product | EN |
| `kosher_tiers.py L230` | KOSHER_ATTESTATION_REQUIRED | HELD — waiting for (name)'s kosher approval. Nothing was posted. | EN ESPERA — falta la aprobación kosher de (name). No se registró nada. |
| `main.py L218` | detail.get('error_code') or f'HTTP_{status_code}' | detail.get('message') or str(detail) | EN |
| `main.py L310` | error | str(exc) | EN |
| `main.py L344` | INTERNAL_SERVER_ERROR | str(exc) | EN |
| `main.py L395` | payload.get('error_code') or f'HTTP_{response.status_code}' | payload.get('message') or payload.get('error') or 'Request failed' | EN |
| `main.py L729` | ValueError | persist_expired requires the product write lock | EN |
| `main.py L1005` | ValueError | invalid allocation consume {take} from {available} | EN |
| `main.py L4376` | ValueError | case_weight_lb is required when unit is '{unit}' | EN |
| `main.py L4379` | ValueError | Unknown unit: {unit}. Use 'lb', 'cases', 'bags', or 'boxes' | EN |
| `main.py L4381` | ValueError | Either quantity_lb or (quantity + unit) must be provided | EN |
| `main.py L4402` | ValueError | product_id or product_name is required | EN |
| `main.py L4408` | ValueError | Must be a finite number | EN |
| `main.py L4417` | ValueError | Either quantity_lb or quantity must be provided | EN |
| `main.py L4468` | ValueError | customer_id or customer_name is required | EN |
| `main.py L4760` | ValueError | Product names must not contain NUL bytes | EN |
| `main.py L4762` | ValueError | Each product name must be at most 500 characters | EN |
| `main.py L4956` | 500 | str(e) | EN |
| `main.py L4966` | 500 | str(e) | EN |
| `main.py L4976` | 500 | str(e) | EN |
| `main.py L4986` | 500 | str(e) | EN |
| `main.py L4996` | 500 | str(e) | EN |
| `main.py L5022` | 500 | str(e) | EN |
| `main.py L5061` | 500 | str(e) | EN |
| `main.py L5082` | 500 | str(e) | EN |
| `main.py L5110` | 500 | str(e) | EN |
| `main.py L5135` | 500 | str(e) | EN |
| `main.py L5157` | 500 | str(e) | EN |
| `main.py L5177` | 500 | str(e) | EN |
| `main.py L5224` | 500 | str(e) | EN |
| `main.py L5322` | 500 | str(e) | EN |
| `main.py L5374` | 500 | str(e) | EN |
| `main.py L5473` | 500 | str(e) | EN |
| `main.py L5529` | 500 | str(e) | EN |
| `main.py L5568` | 500 | str(e) | EN |
| `main.py L5656` | 500 | str(e) | EN |
| `main.py L5748` | 500 | str(e) | EN |
| `main.py L6315` | 500 | str(e) | EN |
| `main.py L8971` | 500 | str(e) | EN |
| `main.py L8987` | 500 | str(e) | EN |
| `main.py L9698` | [pack_source_violation] | target | EN |
| `main.py L10275` | 500 | str(e) | EN |
| `main.py L10297` | 500 | str(e) | EN |
| `main.py L10420` | 500 | str(e) | EN |
| `main.py L10432` | 500 | str(e) | EN |
| `main.py L10489` | 500 | str(e) | EN |
| `main.py L10501` | 500 | str(e) | EN |
| `main.py L10815` | 500 | str(e) | EN |
| `main.py L10843` | 500 | str(e) | EN |
| `main.py L11255` | 500 | str(e) | EN |
| `main.py L11545` | 500 | str(e) | EN |
| `main.py L11699` | 500 | str(e) | EN |
| `main.py L11763` | 500 | str(e) | EN |
| `main.py L11818` | 500 | str(e) | EN |
| `main.py L12107` | 500 | str(e) | EN |
| `main.py L12283` | 500 | str(e) | EN |
| `main.py L12343` | 500 | str(e) | EN |
| `main.py L12388` | 500 | str(e) | EN |
| `main.py L12534` | 500 | str(e) | EN |
| `main.py L12556` | 500 | str(e) | EN |
| `main.py L12689` | 500 | str(e) | EN |
| `main.py L12713` | 500 | str(e) | EN |
| `main.py L12785` | 500 | str(e) | EN |
| `main.py L12820` | 500 | str(e) | EN |
| `main.py L12860` | 500 | str(e) | EN |
| `main.py L12909` | 500 | str(e) | EN |
| `main.py L12929` | 500 | str(e) | EN |
| `main.py L12954` | 500 | str(e) | EN |
| `main.py L13020` | 500 | str(e) | EN |
| `main.py L13424` | 500 | str(e) | EN |
| `main.py L15109` | 500 | str(e) | EN |
| `main.py L15181` | 500 | str(e) | EN |
| `main.py L15350` | 500 | str(e) | EN |
| `main.py L15430` | 500 | str(e) | EN |
| `main.py L16267` | 500 | str(e) | EN |
| `main.py L16425` | 500 | str(e) | EN |
| `main.py L16467` | 500 | str(e) | EN |
| `main.py L16541` | 500 | str(e) | EN |
| `main.py L16617` | 500 | str(e) | EN |
| `main.py L17518` | 500 | str(e) | EN |
| `main.py L17547` | 500 | str(e) | EN |
| `main.py L18153` | 500 | str(e) | EN |
| `main.py L18248` | 500 | str(e) | EN |
| `main.py L18398` | 500 | str(e) | EN |
| `main.py L18693` | 500 | str(e) | EN |
| `main.py L18810` | 500 | str(e) | EN |
| `main.py L18935` | 500 | str(e) | EN |
| `main.py L19014` | 500 | str(e) | EN |
| `main.py L19088` | 500 | str(e) | EN |
| `main.py L19191` | 500 | str(e) | EN |
| `main.py L19321` | 500 | str(e) | EN |
| `main.py L19377` | 500 | str(e) | EN |
| `main.py L19453` | 500 | str(e) | EN |
| `main.py L19531` | 500 | str(e) | EN |
| `main.py L19572` | 500 | str(e) | EN |
| `main.py L19604` | 500 | str(e) | EN |
| `main.py L19639` | 500 | str(e) | EN |
| `main.py L19685` | 500 | str(e) | EN |
| `main.py L19718` | 500 | str(e) | EN |
| `main.py L19756` | 500 | str(e) | EN |
| `main.py L19788` | 500 | str(e) | EN |
| `main.py L19815` | 500 | str(e) | EN |
| `main.py L19860` | 500 | str(e) | EN |
| `main.py L20028` | 500 | str(e) | EN |
| `main.py L20215` | 500 | str(e) | EN |
| `main.py L20342` | 500 | str(e) | EN |
| `main.py L20562` | 500 | str(e) | EN |
| `main.py L22169` | 500 | str(e) | EN |
| `main.py L22342` | 500 | str(e) | EN |
| `notes_api.py L35` | ValueError | category must be 'note', 'todo', or 'reminder' | EN |
| `notes_api.py L41` | ValueError | priority must be 'low', 'normal', or 'high' | EN |
| `notes_api.py L56` | ValueError | priority must be 'low', 'normal', or 'high' | EN |
| `notes_api.py L62` | ValueError | status must be 'open', 'done', or 'dismissed' | EN |
| `notes_api.py L122` | 500 | str(e) | EN |
| `notes_api.py L144` | 400 | str(e) | EN |
| `notes_api.py L148` | 500 | str(e) | EN |
| `notes_api.py L188` | 400 | str(e) | EN |
| `notes_api.py L192` | 500 | str(e) | EN |
| `notes_api.py L209` | 500 | str(e) | EN |
| `notes_api.py L232` | 500 | str(e) | EN |
| `pack_lot_list.py L76` | ValueError | total too small for the listed lots | EN |
| `pack_lot_list.py L134` | ValueError | total too small for the listed lots | EN |
| `receive_matching.py L194` | ORDER_OATS_DIFFERENT | The order says {_oats(marked)}; you chose {_oats(oats_kind)}. FL keeps your choice and tells (name) and (name). | El pedido dice {_oats(marked)}; elegiste {_oats(oats_kind)}. FL guarda tu elección y avisa a (name) y a (name). |
| `receive_new_lot.py L26` | code | en + WAY_EN | es + WAY_ES |
| `resolution.py L161` | ValueError | query must not contain NUL bytes | EN |
| `resolution.py L167` | ValueError | quantity must be a finite positive number | EN |
| `resolution.py L171` | ValueError | quantity must be a finite positive number | EN |
| `resolution.py L173` | ValueError | quantity must be a finite positive number | EN |
| `resolution.py L194` | ValueError | alias and expansion must not be blank | EN |
| `resolution.py L204` | ValueError | Expected version and aliases | EN |
| `resolution.py L206` | ValueError | Expected version 1 and an aliases array | EN |
| `resolution.py L214` | ValueError | Alias must have exactly the target required by its kind | EN |
| `resolution.py L218` | ValueError | Duplicate normalized alias target | EN |
| `ship_tickets.py L103` | SHIP_NOT_SAME_DAY | This shipment is outside the same plant day; acknowledge before recording. | Este envío es de otro día de planta; confirme antes de registrarlo. |
| `ship_tickets.py L259` | POSSIBLE_DUPLICATE | A matching shipment was recorded {minutes} minutes ago as {receipt} by {row['operator_id']}. | Un envío similar se registró hace {minutes} {'minuto' if minutes == 1 else 'minutos'} como {receipt} por {row['operator_id']}. |
| `ticket_actions.py L58` | response.status_code | body.get('error') or body.get('warning') or body | EN |
| `ticket_actions.py L719` | POSSIBLE_DUPLICATE | A matching {action} for {label} was posted {ago} minutes ago as {ref} by {row['operator_id']}. | Una operación similar para {label_es} se registró hace {ago} {'minuto' if ago == 1 else 'minutos'} como {ref} por {row['operator_id']}. |
| `write_tickets.py L378` | detail.get('error_code', 'VALIDATION_FAILED') | detail.get('message', str(detail)) | EN |
| `write_tickets.py L380` | VALIDATION_FAILED | str(detail) | EN |
| `write_tickets.py L529` | POSSIBLE_DUPLICATE | A matching receive was posted {minutes} minutes ago as {ref} by {row['operator_id']}. Earlier receipt: {side(previous_bol, previous_lots, 'en')}. This receipt: {side(new_bol, new_lots, 'en')}. {advice} | Una recepción similar se registró hace {minutes} {'minuto' if minutes == 1 else 'minutos'} como {ref} por {row['operator_id']}. Recepción anterior: {side(previous_bol, previous_lots, 'es')}. Esta recepción: {side(new_bol, new_lots, 'es')}. {advice_es} |
| `yashan_season.py L131` | ValueError | type why the dates change (at least {MIN_NOTE} characters) | EN |
