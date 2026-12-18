# D1. Arturo — Plant Manager daily guide

*Checked against the live system on December 15, 2026 (changelog rows up to 377).*

**Main tool: Factory Ledger on your phone**, the **Record entry** form or the **FL Assistant**. Both make the same records with your name on them.
**For looking things up: the dashboard.**

The old Floor GPT can still answer questions, but it **can no longer record anything**.

## Opening Factory Ledger

Save these on the phone's home screen:

1. **Dashboard:** `https://cns-factory-ledger.netlify.app/`
2. **Record entry:** `https://cns-factory-ledger.netlify.app/entry.html`
3. **FL Assistant:** `https://cns-factory-ledger.netlify.app/fl-assistant.html`
4. **Shift Summary:** `https://cns-factory-ledger.netlify.app/shift-summary.html`

Every link must start with exactly `cns-factory-ledger.netlify.app`. Any other address that ends in `netlify.app` is the test system.

- **Tap your name (Arturo).** There is no key or password to type. Always check that the name shown is yours before you record. On a shared device, change the name when another person takes over.
- **"Update available":** finish and save what you are doing, then press **Reload**. If you already typed or tapped something on that page, it does not reload, so nothing is lost; it offers to open the new version in a new tab. Use the new tab and close the old one.

## What you can and cannot do

| You can | You cannot (who can) |
|---|---|
| Receive, Make, Pack, Ship, Adjust, Found | Change the lines or the header of an order: you see orders, but Luz, Miriam or Michael change them |
| Enter a new order, mark an order ready, print its papers, ship it | Cancel, close or reopen a whole order. Luz, Miriam or Michael cancel or close it; only Michael reopens one. You do not see those buttons, and the Assistant tells you who can. When you ship the last of an order, FL completes it by itself, as always |
| See the whole order, with its lines and receipts | Correct an ordered quantity after shipping (Luz or Michael) |
| Void **your own** entry **on the same day** | Void another person's entry, or an older one (Michael) |
| Close shortages, and give the supplier code to an unidentified lot. Only you and Michael can | Release a batch that is ON HOLD (Michael) |
| Close a missing delivery photo with a typed reason | Enter something more than 14 days back (Michael) |

---

## Beginning of the day

| Check | Where |
|---|---|
| Today's plan | From Michael |
| Ingredients on hand | Dashboard → **Supplies**, or ask the Assistant: "¿Cuánta avena tenemos?" |
| Orders | Dashboard → **Sales Orders** → **Ready to ship** and **Overdue**. Every open order says **Enough stock** or **Short**, and how much |
| What to make | Menu → **To make / Por hacer**: per product, how much all open orders are short, the first date wanted, whether the ingredients are enough, and the next expected delivery of what is missing |
| Messages for you | **My notices / Mis avisos**. The number in the menu shows how many you have not read. Your notices are only there; you get no email. You get one when an order marked Ready is changed or cancelled: check the pallets before loading |

## During the day: record it when it happens

Choose the entry type → fill in the form → **Prepare draft** → read the draft → **Record**. With the Assistant, say what happened and check the same kind of draft.

You get a receipt number (RCV-…, MK-…, PK-…, SHP-…, ADJ-…, FND-…). **If there is no receipt number, it was not recorded.**

### Receive

1. Enter the product, the quantity, the supplier and the **supplier lot** from the label. If you looked and there is none, choose **No supplier lot number found**. That is enough: no task is opened.
   - Several supplier lots on one delivery: tap **Add another supplier lot** and type each number once. If the delivery goes on an FL lot that already has a list, FL adds the new numbers to that list.
   - The top of the screen lists the deliveries that are due. **Find a delivery by its paperwork number** finds a past one by its BOL, delivery or PO number.
2. **Which order is it?** Type the **PO number on the BOL**, or pick one of the supplier's open orders, or choose **None of these**. "None of these" still saves the delivery, and Luz is told so she can link it later.
3. **Photo of the BOL on every delivery.** If you cannot:
   - **No paperwork came:** type what happened and take a photo of the pallet or label;
   - **The photo will not upload:** the delivery is saved, and a "photo missing" item opens for you, due 11:59 that night.
4. **Oats: Regular or Yoshon?** Read the bill of lading. If it says **Kosher or Yoshon, choose Yoshon**. If it says neither, choose **Regular**.
5. **"Possible duplicate":** compare the BOL number and supplier lot of the earlier receipt shown next to yours. Two trucks with different BOLs are two deliveries.
6. Write the **FL lot code** from the receipt on the pallet tag.

### Make (granola and coconut)

1. Pick the product and the number of batches or pans.
2. FL suggests the ingredient lots: the oldest lot that covers the whole amount. **Tap each lot only after you look at its tag.** If you used another lot, change it.
3. If you enter it the next day, set **When it happened** to the baking day. The lot is named for that day, and FL tells you when a typed lot says another day.
4. Record. This is also how the ingredients leave the stock; you record nothing else for them.

**Oats**
- **Regular granola** may use any oats, Regular or Yoshon.
- **Sunshine and Setton batches** need Yoshon oats in season (since September 25, 2026).
- If a batch has the wrong oats, FL **saves it and puts it ON HOLD**. Record what really happened. The batch, and anything packed from it, cannot ship until Michael releases it.
- **Extra-kosher batches** wait for Michael's approval. He gets an email right away.

**Coconut in granola**
- The coconut card has two big buttons: **MACAROON** and **MEDIUM** (desiccated). Either one is fine in any granola.
- FL starts on the coconut from the last granola Make. If you opened the other one, tap it once, then tap the lot on the bag.
- If one batch used both, open "Change lot or pounds", tap "Add another lot" and enter the pounds of each.
- On the FL Assistant you cannot switch the coconut. Use the Make screen for that.

**Coconut batches** (sweetened and toasted): if you do not type a weighed amount, FL books the set yield per batch: **364.18 lb** for Sweetened Fancy, Flake and Medium, and **312 lb** for Toasted Flake, Medium and Macaroon. If you weighed the batch, type the weight.

### Pack

1. Enter the product and the cases.
2. **Which batches did you use?** For cases, enter the **baking date on the cases** and FL finds the batch. The cases keep that batch's lot. Cases with different dates: one pack for each date. For pouches, or if the date finds nothing, choose the batch. If you used more than one, press **Add a source lot (baking date or delivery)** for each one. **Leave the pounds blank** and FL divides the total for you, or type the pounds for every lot. Do not mix the two.
3. On the draft, confirm each batch tag, then Record.

**"This finishes the batch"** (coconut batches only) is already ticked. Leave it ticked when the batch is used up: FL writes the small leftover as a yield difference and the batch ends at zero. **Untick it only if you will pack more of that batch later.** If you list several batches, FL finishes the older ones and leaves the newest open. If the difference is more than 10% FL will not finish the batch: untick it, or count.

### Ship

1. Choose the sales order, quantities and lots. Choose **Bill of lading**, **Pickup receipt** or **Packing slip**. Type the number printed on the paper. If there is none, tick **No number on the paper**. Factory Ledger uses our order number or, without an order, our receipt number. Leave placeholders such as “N/A” out.
2. **A photo of the signed paper is required**: the signed bill of lading, pickup receipt or packing slip. A photo of the truck alone does not count.
3. No signed paper? Tick **No signed copy** and type what happened. It goes on Luz's list. Attach the photo **or** tick the box, never both.
4. A lot that is **ON HOLD** cannot ship. Ask Michael.

The packing slip is on the order page: button **Packing slip**.

**Pick sheet:** open the order → **Pick sheet** → **Print / Imprimir**. It shows the order's name, the products and the cases and pounds still to ship, never a price. Print one for each pallet, write **Pallet 1 of 3** and so on by hand, and tape it to the pallet.

**Desiccated coconut sold in the supplier's bags:** Ship the order line as usual and pick the lot from the list. The lot is the **ingredient lot**. No pack step, and never a "receive" for stock already in the building. **Medium, chips and macaroon** are by the pound (bag sizes vary): ship the pounds on the order and check the bags you load add up to it. If no lot shows, stop and tell Michael (SOP-12).

### End of the day: check the Ready orders

Open **Ready orders check**. For each order, tap **Still in the ready area** or **Shipped**. Your answer is kept with your name and the time. If you tap the wrong one, tap the other; the last one counts.

**Shipped** does not ship the order in FL. The order stays on the list, with a link to the Ship form, until the shipment is recorded.

### Found and Adjust: when the stock is wrong

| What happened | What to do |
|---|---|
| A delivery was never received | **Receive** it. Never add it to an old lot |
| You found product with no paperwork | **Found**, as a new lot, with a photo |
| There is less than FL says | **Adjust**, a negative change, and choose where it went: shipped but not recorded, sent to Sunshine as bulk, used but not recorded, damaged or thrown out, or count correction with cause unknown |
| The wrong lot was recorded on a Make, Pack or Ship | If you can, void the entry and enter it again with the right lot. Only when that is not possible: **Adjust**, *Wrong lot used*, and pick the other lot. FL records both lots in one entry, so never enter the second side |
| A typing mistake put stock on this lot | **Adjust**: *Data-entry error* |
| You counted a lot | **Count**: pick the lot and type the pounds you counted. FL works out the difference |

**Why void first?** After a void and a new entry, a recall search finds the batch or shipment under the right lot. An adjustment leaves the batch or shipment as it was recorded, and FL shows the other lot next to it. Pick the batch or shipment from the list if you know it. With *Not sure*, a recall has to include everything linked to either lot. If you do not know the other lot, save it anyway: it goes on the review list.

**Type the reason in your own words.** FL does not write it for you. An adjustment is recorded right away, whatever its size. Over 500 lb, Michael gets an email. Found stock of an extra-kosher product waits for Michael's approval.

### Count: type what you counted

1. **First record every Make, Pack, Receive and Ship that already happened.** Otherwise FL compares your count with the wrong amount.
2. Choose **Count**, pick the lot, type the pounds you counted. One lot at a time.
3. If it matches, tap **Record the count**. No stock changes.
4. If it does not match, write why in your own words. The draft shows what FL expected, what you counted and the difference. Record it: the stock is corrected at once.

Every difference waits on **Count differences** until you or Michael marks it as reviewed. **Show the batches** lists what used that item since the count before. An item that was off three counts in a row is marked. If a batch is entered after the count, count that item again.

### A mistake you made today

Open the receipt → **Prepare void** → Record. Then enter it again correctly. If it is from another day or another person, send Michael the receipt number.

## End of the day

1. **Today's entries:** compare with your BOLs and batch sheets. Record anything missing now. An entry more than 2 days late opens an item for Michael.
2. **Exceptions:** close what is yours.
   - **Shortage:** count the lot and choose **Counted**; or name the missing movement; or **Resolve without count** with a note, which changes no stock and is marked Unverified.
   - **Unidentified lot:** enter the supplier code.
   - **Photo missing:** add the photo, or type why there is none.
   - **How this works** and **Explain** on the page tell you more.
3. **Shift Summary → today** shows the day’s receipts. Review them and tell the owner about any missing entries. No sign-off is needed.

## If it does not work

1. The Assistant is down or does not understand you: use **Record entry**.
2. Factory Ledger is down: write it on paper with the time, and enter it the same day when it is back.
3. No answer after **Record**: open **Today's entries** before you try again.

---

## Resumen en español

- **Toca tu nombre** al abrir. No hay clave. Revisa que el nombre sea el tuyo antes de registrar.
- **El Floor GPT ya no registra nada.** Usa Registrar entrada o el Asistente FL.
- **Recibir:** foto del BOL siempre. Varios lotes del proveedor: **Agregar otro lote del proveedor**, cada número una vez. Número de PO del BOL, o elige el pedido, o "Ninguno". Avena: si el BOL dice Kosher o Yoshon, elige **Yoshon**; si no dice ninguno, **Regular**.
- **Producir:** mira la etiqueta y toca cada lote. Si la avena no es la correcta para Sunshine o Setton, la tanda se guarda **EN ESPERA** hasta que Michael la libere.
- **Coco en la granola:** FL empieza con el coco de la última producción. Si abriste el otro, toca **MACAROON** o **MEDIUM** y luego el lote.
- **Empacar:** agrega todos los lotes usados y deja las libras en blanco; FL las reparte. En coco, deja marcado "termina la tanda" si ya no queda nada.
- **Hoja de surtido:** en la página del pedido, botón **Pick sheet**. Imprime una por tarima, escribe "Tarima 1 de 3" y pégala.
- **Enviar:** Elige **Conocimiento de embarque (BOL)**, **Recibo de recogida** o **Lista de empaque**. Escribe el número impreso. Si no hay, marca **El documento no tiene número**. Factory Ledger usa nuestro número de pedido o, sin pedido, nuestro número de recibo. Adjunta una foto del papel firmado, o "Sin copia firmada" con lo que pasó.
- **Ajustar:** escribe la razón con tus palabras.
- **Al final del día:** revisa las entradas de hoy, tus excepciones y el resumen del turno. Avisa al dueño si falta algo. No necesitas confirmar el turno.
- **Por hacer:** en el menú, lo que falta por producto, la primera fecha y si alcanzan los ingredientes.
- **Sin número de recibo, no quedó registrado.**

---

## Every delivery gets its own Receive

Every delivery gets its own Receive before you use it. Never add a delivery to an old lot. If FL says a lot is short but you have product, ask: was this delivery ever received? If not, Receive it. If there is no paperwork, use Found as a new lot. Use Adjust only when you counted the same bags FL already has. If a lot is short by less than one bag, close it on Exceptions as Counted at zero. If it is short by a bag or more, another lot was used: tell FL which one.

If FL says a delivery does not match the FL lot you typed, tap **Receive as a new lot**. FL keeps everything you typed and the photo. Check the draft, then tap **Record**.

Cada entrega tiene su propio Recibir antes de usarla. Nunca agregues una entrega a un lote viejo. Si FL dice que falta inventario pero tienes producto, pregunta: ¿se recibió esta entrega? Si no, Recíbela. Sin documentos, usa Encontrado como lote nuevo. Usa Ajustar solo al contar las mismas bolsas que FL ya tiene. Si falta menos de una bolsa, cierra en Excepciones como Contado en cero. Si falta una bolsa o más, se usó otro lote: dile a FL cuál.

## Purchase orders / Pedidos de compra

Open **Purchase orders** for finished orders. Check each product separately. On Receive, use the PO number and the actual mark on the paperwork. Receiving Regular leaves Yoshon open and vice versa. A different mark saves without closing the other line and alerts the office.

Abre **Pedidos de compra** para ver compras terminadas. Revisa cada producto por separado. En Recibir, usa el número de pedido y la marca real del documento. Recibir avena Regular deja abierta la línea Yoshon y viceversa. Si la marca no coincide, se guarda la entrega sin cerrar la otra línea y se avisa a la oficina.

## Several products on one truck / Varios productos en un camión

On Receive, enter the first product and shared supplier, paper number, photo and PO. Choose **Add product to delivery** for each other item. Give each product its own cases, pounds per case and supplier lots. Choose the actual oats mark when asked. Review all cards, then **Record whole delivery** once. Fix a problem with Edit entry. Open the product link on the receipt before voiding only that item.

En Recibir, anota el primer producto y los datos comunes de proveedor, documento, foto y pedido. Usa **Agregar producto a la entrega** para cada artículo adicional. Escribe envases, libras por envase y lotes de proveedor por producto. Elige la marca real de avena. Revisa todas las tarjetas y pulsa **Registrar toda la entrega** una vez. Corrige con Editar entrada. Abre el enlace del producto en el recibo antes de anular solo ese artículo.

## Shipping short / Envío parcial

Enter only the pounds that leave. Check the list of products leaving and staying, then confirm before Record. The original order closes. The remaining products have their own open order. Check both order links before voiding. If someone changed or shipped the balance, stop and ask the owner to review both orders.

Escribe solo las libras que salen. Revisa lo que sale y lo que queda y confirma antes de Registrar. Se cierra el pedido original. Lo pendiente pasa a otro pedido abierto. Revisa ambos enlaces antes de anular. Si alguien cambió o envió el saldo, pide al dueño revisar ambos pedidos.
