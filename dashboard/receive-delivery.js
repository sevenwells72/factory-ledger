/* Add optional lines to Receive. A card can contribute a reviewed ticket,
   never an individual post. Changing one field leaves the others intact. */
(() => {
  const ui = window.FLLedger;
  const t = (a,b)=>ui.t(a,b);
  function button(parent,text,click) {
    const b = ui.el('button',text,parent); b.type='button'; b.onclick=click; return b;
  }
  ui.deliveryLines = function({fields,picker,invalidate}) {
    let id;
    const lines = [], host = ui.el('div',undefined,fields);
    host.className='wide';
    function add() {
      if (!id) id = crypto.randomUUID();
      const box = ui.el('fieldset',undefined,host); box.className='fields';
      const choice = picker(box,'delivery_product','Another product','Otro producto','product',undefined,reset);
      function input(en,es,type='text') {
        const wrap=ui.el('label',t(en,es),box), input=ui.el('input',undefined,wrap);
        input.type=type;
        if(type==='number'){input.required=true;input.step='any';input.min='0';}
        if(type==='checkbox')wrap.className='check';
        return input;
      }
      const cases=input('Cases / containers','Cajones / envases','number');
      cases.step='1';
      const size=input('lb per container','lb por envase','number');
      const lot=input('Supplier lot','Lote del proveedor');
      const none=input('No supplier lot number found','No se encontró número de lote del proveedor','checkbox');
      const extra=ui.supplierLotRows({fields:box,first:lot,invalidate});
      const code=input('FL lot code (optional)','Código de lote FL (opcional)');
      function reset() {
        const ingredient=(choice.value?.type || 'ingredient')==='ingredient';
        if (!ingredient) none.checked=false;
        none.parentElement.hidden=!ingredient;
        lot.disabled=none.checked;
        extra.show(ingredient && !none.checked);
        invalidate();
      }
      none.onchange=reset;
      const line = {
        clearLot:()=>{code.value='';},
        read(first) {
          const body = {product_id:choice.id(), cases:Number(cases.value),case_size_lb:Number(size.value)};
          for(const key of ['supplier_id','bol_reference','po_number','no_order_match','no_paperwork_note','photo_wont_upload',
                             'occurred_at','backfill','client_source','note'])
            if(first[key]!==undefined)body[key]=first[key];
          // A purchase without a PO number can still have both marks of one oats product.
          if(first.order_id && !first.po_number && body.product_id===first.product_id)
            body.order_id=first.order_id;
          if(code.value.trim())body.lot_code=code.value;
          if(none.checked)body.no_supplier_lot=true;
          else { if (lot.value) body.supplier_lot_code=lot.value; extra.apply(body); }
          return body;
        }
      };
      lines.push(line);
      button(box,t('Remove this product','Quitar este producto'),()=>{
        lines.splice(lines.indexOf(line),1); box.remove(); invalidate();
      });
      invalidate();
    }
    const more=button(fields,t('Add product to delivery','Agregar producto a la entrega'),add);
    more.className='wide';more.hidden=true;
    return {
      available(on){more.hidden=on!==true;},
      get multiple(){return lines.length>0;},
      review({first,form,draft,photo,clearFirst,selector,again}) {
        const all = [first,...lines.map(line=>line.read(first))];
        const slots = [], retries=[], controls = ui.el('div',undefined,draft);
        let saving=false, ended=false, request;
        const edit=()=>{ if(!saving && !ended){invalidate();form.hidden=false;form.scrollIntoView({block:'start'});} };
        form.hidden=true;
        all.forEach((body,i)=>{
          ui.el('h2',t('Product ','Producto ')+(i+1)+' / '+all.length,controls);
          body.delivery_position=i; // Include zero so even the first preview waits for the shared match.
          // Let the server verify the same upload on every card, including refreshes.
          if(photo)body.attachment_ids=[photo.attachment_id];
          const card=ui.ticketCard(controls,'/receive/prepare',body,{
            onEdit:edit,onCancel:edit,onNewLot:i?lines[i-1].clearLot:clearFirst,
            allowPhoto:false, deliveryLine:get=>{slots[i]=get;}
          });
          const retry=button(controls,t('Refresh this product','Actualizar este producto'),()=>{
            if(saving||ended||request)return;
            slots[i]=null;retry.hidden=true;card.refresh();
          });
          retry.hidden=true;retries.push(retry);
        });
        const save=button(draft,t('Record whole delivery','Registrar toda la entrega'),async()=>{
          if(saving || ended)return;
          const items=all.map((_,i)=>slots[i]?.());
          const bad=items.findIndex(x=>!x);
          if (bad>=0 && !request) {
            ui.notice(t('Check product '+(bad+1)+' and its warnings first.',
              'Revisa primero el producto '+(bad+1)+' y sus avisos.'));return;
          }
          request ||= {id,items,attachment_ids:photo?[photo.attachment_id]:[]};
          saving=save.disabled=selector.disabled=true; controls.inert=true;
          try {
            const result=await ui.request('/receive/delivery',request);
            if(ended)return;
            ended=true; globalThis.FLLayout?.work?.saved(form); draft.replaceChildren();
            document.getElementById('notice').hidden=true;
            ui.el('h2',t('Delivery recorded','Entrega registrada')+' · '+result.receipt_number,draft);
            const link=ui.el('a',t('Open whole receipt','Abrir recibo completo'),draft);
            link.href=FLReceipts.link(result.receipt_number);
            if(result.items.some(item=>item.order_match?.matched===false))
              ui.el('p',t('Some or all items still need an order match. Luz can link them.',
                'Falta vincular uno o más artículos a un pedido. Luz puede hacerlo.'),draft);
            for(const item of result.items){
              const p=ui.el('p',t(item.receipt_text,item.receipt_text_es),draft);
              p.style.whiteSpace='pre-line';p.className='panel';
            }
            button(draft,t('Record another entry','Registrar otra entrada'),again);
            draft.scrollIntoView({block:'start'});
          } catch(e) {
            if(ended)return;
            ui.failure(e);
            if(!e.transport){
              request=null;controls.inert=false;
              const index=e.result?.detail?.line-1;
              const retry=retries[index];
              if(retry){
                slots[index]=null;retry.hidden=false;retry.focus();retry.scrollIntoView({block:'center'});
              }
            }
            else ui.setText(save,t('Check or retry this same delivery','Verificar o reintentar esta misma entrega'));
          } finally {saving=save.disabled=selector.disabled=false;}
        });
        save.className='primary';
        draft.scrollIntoView({block:'start'});
        return {invalidate(){ended=true;}};
      }
    };
  };
})();
