/* "Wrong lot used" on Adjust (migration 118): both lots in one entry, then the batch or shipment
   that was recorded wrong. Nothing here blocks: "I do not know" and "Not sure" both save. */
(function(root){
  const ui=root.FLLedger;if(!ui)return;
  const kinds={make:['Make','Producción'],pack:['Pack','Empaque'],ship:['Shipment','Envío']};
  function entryLine(entry,es){
    const lb=ui.formatNumber(entry.quantity_lb)+' lb',what=(entry.outputs||[]).map(o=>o.product_name+(es?' lote ':' lot ')+o.lot_code).join(', ');
    const target=entry.type==='ship'?entry.customer_name||(es?'cliente sin nombre':'customer not named'):what;
    return [entry.date,(kinds[entry.type]||[entry.type,entry.type])[es?1:0]+' '+(entry.receipt_number||'#'+entry.transaction_id),target,lb].filter(Boolean).join(' · ');
  }
  ui.wrongLotForm=function({fields,choose,invalidate,lot,delta,reason}){
    const box=ui.el('section',undefined,fields);box.className='wide';box.hidden=true;box.dataset.wrongLot='';
    const question=ui.el('h3','',box),help=ui.el('p','',box);help.className='muted';
    const pick=ui.el('div',undefined,box),other=choose('other_lot','The other lot','El otro lote','lot',()=>({product_id:lot()?.product_id}),()=>loadEntries(),pick);
    const label=ui.el('label',undefined,box),unknown=ui.el('input',undefined,label);label.className='check';unknown.type='checkbox';unknown.name='other_lot_unknown';
    ui.el('span',ui.t('I do not know the other lot. Save it, and it goes on the review list.','No sé cuál es el otro lote. Guárdalo, y pasa a la lista de revisión.'),label);
    const list=ui.el('fieldset',undefined,box);list.dataset.wrongEntries='';
    let asked=0,shown=null,chosen=null,side=0;
    const active=()=>reason()==='wrong_lot'&&!!lot()&&!!delta();
    // The wrongly recorded lot gets the pounds back: this lot when stock is added, the other one when it is removed.
    const recorded=()=>delta()>0?lot():unknown.checked?null:other.value;
    unknown.onchange=()=>{pick.hidden=unknown.checked;if(unknown.checked)other.clear();invalidate();loadEntries();};
    async function loadEntries(){
      const source=active()?recorded():null,id=source?Number(source.id||source.lot_id):null;
      if(id===shown&&id!==null)return;
      shown=id;chosen=null;const turn=++asked;list.replaceChildren();list.hidden=!active();if(list.hidden)return;
      ui.el('legend',ui.t('Which batch or shipment was recorded with the wrong lot? (optional)','¿Qué tanda o envío se registró con el lote equivocado? (opcional)'),list);
      const status=ui.el('p','',list);status.setAttribute('role','status');
      const option=(value,en,es,checked)=>{const l=ui.el('label',undefined,list),i=ui.el('input',undefined,l);l.className='check';i.type='radio';i.name='wrong_entry';i.value=value===null?'':String(value);i.checked=checked;i.onchange=()=>{if(i.checked)chosen=value;invalidate();};ui.el('span',ui.t(en,es),l);};
      option(null,'Not sure','No estoy seguro',true);
      if(id===null){ui.setText(status,ui.t('The list appears once the wrongly recorded lot is known.','La lista aparece cuando se sabe cuál lote se registró mal.'));return;}
      ui.setText(status,ui.t('Looking for recent entries…','Buscando entradas recientes…'));
      try{const data=await ui.request('/entry/lots?'+new URLSearchParams({used_lot_id:String(id)}),undefined,{background:true,read:true});
        if(turn!==asked||!list.isConnected)return;const entries=data.entries||[];
        ui.setText(status,entries.length?ui.t('Recent entries that used lot '+source.lot_code+', newest first:','Entradas recientes que usaron el lote '+source.lot_code+', las más nuevas primero:'):ui.t('No Make, Pack or shipment used lot '+source.lot_code+'.','Ninguna producción, empaque o envío usó el lote '+source.lot_code+'.'));
        entries.forEach(entry=>option(entry.transaction_id,entryLine(entry,false),entryLine(entry,true),false));
      }catch(error){if(turn===asked&&list.isConnected){shown=undefined;ui.setText(status,ui.t('The list could not be loaded. You can still save with Not sure.','No se pudo cargar la lista. Aún puedes guardar con No estoy seguro.'));}}
    }
    return {
      lotChanged(){other.clear();shown=undefined;},
      sync(){
        box.hidden=!active();const now=Math.sign(delta());if(box.hidden){shown=undefined;return;}
        if(now!==side){side=now;shown=undefined;}
        const code=lot().lot_code,lb=ui.formatNumber(Math.abs(delta()))+' lb';
        if(now>0){ui.setText(question,ui.t('Which lot was really used?','¿Qué lote se usó realmente?'));
          ui.setText(help,ui.t('Lot '+code+' was recorded by mistake and gets '+lb+' back. FL takes the same '+lb+' from the lot that was really used, in this same entry. Do not enter a separate correction for the other lot.','El lote '+code+' se registró por error y recupera '+lb+'. FL toma las mismas '+lb+' del lote que se usó realmente, en esta misma entrada. No registres otra corrección para el otro lote.'));
        }else{ui.setText(question,ui.t('Lot '+code+' was really used. Which lot was recorded by mistake?','El lote '+code+' se usó realmente. ¿Qué lote se registró por error?'));
          ui.setText(help,ui.t('Lot '+code+' loses '+lb+'. FL gives the same '+lb+' back to the lot recorded by mistake, in this same entry. Do not enter a separate correction for the other lot.','El lote '+code+' pierde '+lb+'. FL devuelve las mismas '+lb+' al lote registrado por error, en esta misma entrada. No registres otra corrección para el otro lote.'));}
        loadEntries();
      },
      apply(body){
        if(!active())return;
        if(!unknown.checked){if(!other.value)throw ui.problem(ui.t('Choose the other lot, or tick "I do not know the other lot".','Elige el otro lote, o marca "No sé cuál es el otro lote".'));
          if(Number(other.value.id)===Number(lot().id))throw ui.problem(ui.t('The other lot must be a different lot.','El otro lote debe ser un lote diferente.'));body.other_lot_id=other.value.id;}
        if(chosen)body.wrong_entry_id=chosen;
      }};
  };
  // Draft and receipt: both lots, before and after, and the corrected batch or shipment.
  ui.wrongLotSides=function(host,data,draft,voided=false){
    const info=data?.wrong_lot,move=data?.move;if(!info)return;
    const box=ui.el('section',undefined,host);box.dataset.wrongLotSides='';const lb=value=>ui.formatNumber(Number(value))+' lb';
    if(move&&move.restored_lot_code){
      ui.el('h3',ui.t('Both sides in one entry','Los dos lados en una entrada'),box);
      const list=ui.el('dl',undefined,box);
      ui.el('dt',ui.t('Recorded by mistake: lot '+move.restored_lot_code,'Registrado por error: lote '+move.restored_lot_code),list);
      ui.el('dd',lb(move.restored_before_lb)+' → '+lb(move.restored_after_lb)+' (+'+lb(move.lb)+')',list);
      ui.el('dt',ui.t('Really used: lot '+move.used_lot_code,'Realmente usado: lote '+move.used_lot_code),list);
      ui.el('dd',lb(move.used_before_lb)+' → '+lb(move.used_after_lb)+' (−'+lb(move.lb)+')',list);
      const p=ui.el('p',voided?ui.t('Voided: both sides and the link were undone together.','Anulado: los dos lados y el enlace se deshicieron juntos.')
        :draft?ui.t('Total stock does not change. Do not enter a separate correction for the other lot.','El inventario total no cambia. No registres otra corrección para el otro lote.')
        :ui.t('Both sides are recorded. Do not enter a separate correction for the other lot.','Los dos lados están registrados. No registres otra corrección para el otro lote.'),box);p.className='notice';
    }else ui.el('p',ui.t('The other lot is not known. Only lot '+(info.recorded_lot_code||info.used_lot_code)+' changes.','No se sabe cuál es el otro lote. Solo cambia el lote '+(info.recorded_lot_code||info.used_lot_code)+'.'),box);
    ui.el('p',info.entry?ui.t('Corrected entry: '+info.entry.label,'Entrada corregida: '+info.entry.label_es):ui.t('Batch or shipment: not sure','Tanda o envío: no es seguro'),box);
  };
})(window);
