# D2. Luz and Miriam — Office daily guide

*Checked against the live system on December 15, 2026 (changelog rows up to 377).*

**Main tool: the dashboard on a desktop.** For a quick order from a phone message you can also use the **FL Assistant**.

The old Office GPT can still answer questions, but it **can no longer record anything**.

## Opening Factory Ledger

- Dashboard: `https://cns-factory-ledger.netlify.app/`
- Office: `https://cns-factory-ledger.netlify.app/office.html`
- My notices: `https://cns-factory-ledger.netlify.app/notices.html`
- Unmatched deliveries: `https://cns-factory-ledger.netlify.app/unmatched-deliveries.html`

**Tap your own name.** There is no key or password to type. Luz taps Luz and Miriam taps Miriam: everything you save carries that name, and some buttons are for one of you only.

**"Update available":** finish and save what you are doing, then press **Reload**. If you already typed or tapped something on that page, it does not reload, so nothing is lost; it offers to open the new version in a new tab. Use the new tab and close the old one.

## What you can and cannot do

| | Luz | Miriam |
|---|---|---|
| Customers; new orders; change an order's lines and header; cancel or close an order (Arturo cannot, so he will ask you) | Yes | Yes |
| Expected deliveries: add, change, cancel | Yes | Yes |
| Correct an ordered quantity **after it shipped** | Yes | No (Luz or Michael) |
| Link an unmatched delivery to its order | Yes | No (Luz or Michael) |
| Close a "photo missing" item of a delivery with a typed reason | Yes | No (Michael, Luz or Arturo) |
| Close a "No signed copy" item | Yes, they are assigned to Luz | No |
| Correct a supplier code that is **already** on a lot | Yes | Yes |
| Void your own entry on the same day | Yes | Yes |
| **Reopen** an order | No (Michael) | No (Michael) |
| Counts, found stock, shortages, a lot with no supplier code | No (Arturo or Michael) | No (Arturo or Michael) |
| Release a batch that is ON HOLD | No (Michael) | No (Michael) |
| Enter something, or move a received date, more than 14 days back | No (Michael) | No (Michael) |

---

## Save an unfinished customer order / Guardar un pedido incompleto

In **Office → New order**, choose **Save as draft** even if you have only a few words. You can attach one PDF or photo and add a short source note such as “phone order”. These are private. A draft has no order number and holds no stock.

Open **Needs details** to see what is missing, who saved each draft and when. Choose **Open draft**. Select the customer and products from the lists, enter the quantities and units and fill in **Ship by** with the date wanted. Save again to stop here. To create the order, use **Prepare draft**, review the details and duplicate warnings and press **Record**. If the draft changed elsewhere, reopen the list and check for an existing order before trying again. To abandon it, choose **Discard draft**, type why and confirm.

The office lead gets a notice and email the weekday morning after one full working day. The owner also gets them after two. Saving again does not reset the clock.

En **Oficina → Pedido nuevo**, usa **Guardar como borrador** aunque falten datos. Puedes adjuntar un PDF o una foto y una nota breve de origen, por ejemplo “pedido por teléfono”. Son privados. Un borrador no tiene número de pedido ni reserva existencias.

En **Faltan datos**, revisa qué falta, quién guardó el borrador y cuándo. Pulsa **Abrir borrador**. Elige cliente y productos de las listas, escribe cantidades y unidades y pon la fecha deseada en **Enviar antes de**. Guarda otra vez para seguir después. Para crear el pedido, pulsa **Preparar borrador**, revisa los datos y los avisos de duplicados y pulsa **Registrar**. Si alguien lo cambió, vuelve a la lista y comprueba si ya existe el pedido. Para descartarlo, pulsa **Descartar borrador**, escribe el motivo y confirma.

La encargada de oficina recibe un aviso y un correo la mañana hábil siguiente a un día hábil completo. El dueño también los recibe después de dos días hábiles. Guardar otra vez no reinicia el plazo.

## Confirmation email / Correo de confirmación

Open the order and choose **Confirmation email**. Check the English message and address. If no address is saved, type one for this email only. Check **Original request** to see the private file and source note. Only the customer message goes out. Press **Send confirmation** once. Check the history before requesting another copy. If the result is uncertain, ask the owner to check delivery. Replies go to the office lead. Sending stays off until enabled by the owner.

Abre el pedido y pulsa **Correo de confirmación**. Revisa el mensaje en inglés y la dirección. Si no hay dirección guardada, escribe una solo para este correo. En **Solicitud original** puedes ver el archivo y la nota privados. Solo se envía el mensaje al cliente. Pulsa **Enviar confirmación** una vez. Revisa el historial antes de pedir otra copia. Si hay duda, pide al dueño que compruebe el envío. Las respuestas llegan a la encargada de oficina. El dueño debe activar el envío.

## Luz: what comes to you

You get a notice in **My notices**, and also by email from `notices@cnscoinc.com`, when (Miriam gets no notices):

| Notice | What to do |
|---|---|
| A shipment was recorded: what really went out, and what is left on the order | Make the invoice from it |
| An order was marked Ready to ship | Plan the pickup or the truck |
| **A delivery matched no order** | Open **Unmatched deliveries**, choose the order and press **Link to this order**. You can link to an order that is already closed; it stays closed. Wrong link: **Undo link** with a note |
| **No paperwork came** with a delivery | Ask the supplier for the bill of lading |
| **A delivery photo is missing** | Arturo adds it. If it will never come, close the item with a typed reason |
| **The oats do not match the order** (Regular or Yoshon) | Check with the supplier. The delivery keeps what Arturo chose. Michael is told too |

**A shipment with no signed copy** does not send a notice. It appears on the **Exceptions** page with Luz's name on it, so look there every day. To close it:
- add the photo of the signed paper when it comes, on the item or on the shipment; or
- choose one of the five reasons (the customer confirmed the delivery; the carrier or driver kept the paper; the paper was lost; nobody signed; other) and type a note.

The shipment stays marked "No signed copy" either way.

## Daily work

### New orders
1. Dashboard → **Sales Orders** → **New Sales Order** → upload the PO (PDF or photo) → check every line → approve. This opens a draft; press **Record**.
2. Phone or text order: **Office** → New order.
3. Watch for the **duplicate** warnings: the same customer PO, or the same products for the same customer within 3 days of the same date wanted. The warning names the other order. If yours is a different order, tick the box and record it.
4. Check the **Order total**: pounds at the price per pound, cases at the price per case.
5. In the list, every open order says **Enough stock** or **Short** and how much. Orders marked Ready count first: the cases on their pallet are not free stock for other orders. The rest is counted in order of the date wanted. Batches on hold do not count.

### Finding an order
Dashboard → **Sales Orders**. Each order shows its short number ("Order 412"), the customer, the customer's PO and the date wanted. **Late orders are red** and say how many days they are overdue.
- **Search all orders:** type any part of the customer, a product, the order number or the PO. It looks through every order, also shipped, closed and cancelled ones. Then choose a tab if you want only the open or only the closed ones.
- **Product**, **Wanted from** and **Wanted to** narrow the list. **Clear filters** shows everything again.

### Changing an order
Open the order → **Edit order**. In one place you can:
- **change** quantity, price, the ship-by date and the notes. Only what you change is saved;
- **Add product**;
- **Cancel line**: a reason is required. The line stays on the order, crossed out, with your name, the time and the reason.

For the **customer** or the **PO number**, or to **empty** the ship-by date, use **Office → Update order header**. There, a field you empty is saved empty.

**If part of a line already shipped**, you cannot cancel it, change its price, or go below what shipped. To drop the rest, lower the quantity to exactly what shipped. FL then asks **why**, and you cannot save without it, the same as cancelling a line. The order shows who dropped the rest, when and why. Any other change of quantity asks for no reason.

Arturo sees orders but cannot change them, and he cannot cancel, close or reopen one. He can still enter an order, mark it Ready and ship it, and shipping still completes an order by itself.

### Luz only: the ordered quantity was wrong and it already shipped
Open the order → correct the shipped line. You need a **photo of the paperwork** and a **reason**, and Michael gets an email. This changes the ordered quantity and the amount of that line. It does not change the shipment, the stock or the price.

### Expected deliveries
1. Add each PO you place with a supplier: **Office → Expected delivery**, or upload the supplier's confirmation.
2. **Write the PO number exactly as the supplier prints it.** Arturo's delivery is matched to your order by that number, for the same supplier and item.
3. **Oats:** mark the order **Regular** or **Yoshon**.

### Shipping
- Choose **Bill of lading**, **Pickup receipt** or **Packing slip**. Type the number printed on the paper. If there is none, tick **No number on the paper**. Factory Ledger uses our order number or, without an order, our receipt number. Leave placeholders such as “N/A” out. Attach the signed photo or select **No signed copy** and explain what happened.
- Elige **Conocimiento de embarque (BOL)**, **Recibo de recogida** o **Lista de empaque**. Escribe el número impreso. Si no hay, marca **El documento no tiene número**. Factory Ledger usa nuestro número de pedido o, sin pedido, nuestro número de recibo. Adjunta la foto firmada o elige **Sin copia firmada** y explica lo que pasó.
- **Ready to ship** and **Overdue** are in Sales Orders. **Preview** on an order shows whether the stock covers it.
- **Packing slip** is a button on the order.
- A lot that is **ON HOLD** does not ship until Michael releases it.

### Desiccated coconut sold in the supplier's bags
Use the ingredient item. **Coconut Flake** and **Coconut Fancy Desiccated**: quantity in **bags** (50 lb each). **Coconut Medium, Coconut Chips and Coconut Macaroon Desiccated**: quantity in **pounds** only, because the bags are not one size (for example three 25 lb bags = 75 lb); write the bag sizes in the line note. The old "Desiccated … LB" and "Coconut Chips 25 LB" items are archived. Ask Michael before a **macaroon** order (some stock is still on "Desiccated Macaroon Bakers 25 LB"), a flake order in bags that are not 50 lb, or any "CNS" desiccated item. Slips and exports show the ingredient name; QuickBooks keeps its own item (SOP-12).

### Supplier paperwork
Open the receipt (Dashboard → **Activity → Receipts**) and compare it with the paper: product, cases, pounds, supplier lot, BOL photo. If something is wrong, send the receipt number to Arturo the same day, or to Michael later.

### End of the day
- Every order that left today shows Shipped.
- Every new PO is entered.
- **Unmatched deliveries** is empty, or you know why not.
- **My notices** is read, and Luz's items on **Exceptions** are closed or waiting for a paper.

### Every week: QuickBooks
Sales Orders → **Shipped** → **Export CSV** or **Export Matrix**, compared with the QuickBooks invoices. The two systems are not connected. QuickBooks is right about prices and invoices; Factory Ledger is right about quantities and lots.

## If it does not work

- **No answer after saving:** reload the order and look before you save again.
- **"Another name was chosen":** choose your own name again and save what is left.
- **Factory Ledger is down:** write it on paper and enter it the same day.

## Purchase orders / Pedidos de compra

Open **Purchase orders → New purchase**. Save anything incomplete with **Save draft**. Reopen it in **Drafts to finish**. Select a supplier, enter who placed it and add each product with quantity and unit. Use separate lines for Regular and Yoshon oats. Finishing combines oats with the same mark, using pounds if the units differ. Add the PO number, channel, expected date and note when known. Review before pressing **Finish purchase**. Each line becomes its own expected delivery. Open the finished purchase to print without prices. Older expected deliveries still work.

En **Pedidos de compra → Nueva compra**, pulsa **Guardar borrador** aunque falten datos. Vuelve a **Borradores por terminar**. Elige proveedor, indica quién pidió y agrega cada producto con cantidad y unidad. Separa la avena Regular de la Yoshon. Al finalizar, se suma la avena de la misma marca en una línea, en libras si las unidades difieren. Añade número, medio, fecha prevista y nota si los sabes. Revisa antes de pulsar **Finalizar compra**. Cada línea crea una entrega prevista. Abre la compra terminada para imprimir sin precios. Las entregas anteriores siguen funcionando.

## Mixed deliveries / Entregas con varios productos

Open a receipt to see the whole delivery. Review unmatched items and link each to its own expected product. One paperwork photo covers all the lines. Check the product before correcting or voiding.

Abre un recibo para ver la entrega completa. Revisa los productos sin vincular y vincula cada uno con su propia entrega prevista. La misma foto cubre todas las líneas. Comprueba el producto antes de corregir o anular.

## Remaining orders / Pedidos del saldo

A short first shipment closes the original and creates an open order for the remaining goods. Open the notice to compare both. Use the new order for the next shipment or cancel it with a reason. No need to enter it again. Existing partial shipments continue as before. A void can cancel an untouched balance and put the remaining demand back on the original.

Un primer envío parcial cierra el pedido original y abre otro con los productos pendientes. Abre el aviso para comparar ambos. Usa el pedido nuevo para el próximo envío o cancélalo con motivo. No vuelvas a crearlo. Los pedidos ya enviados en parte siguen igual. Una anulación puede cancelar un saldo intacto y devolver lo pendiente al original.
