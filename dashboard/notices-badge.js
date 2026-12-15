/* Unread notices count on the dashboard (migration 109). Reads only; never blocks the page. */
(function(root){
  'use strict';
  function label(n){return n>99?'99+':String(n);}
  function paint(doc,n){doc.querySelectorAll('[data-fl-notices-count]').forEach(b=>{const show=Number.isFinite(n)&&n>0;b.hidden=!show;b.textContent=show?label(n):'';});}
  async function count({fetch,base,headers}){
    if(!headers)return null;                       // no name chosen: nothing to show
    const response=await fetch(base+'/notices/count',{headers,cache:'no-store',redirect:'error'});   // never carry the key to another address
    if(!response.ok)return null;
    const body=await response.json();
    return body&&body.available?Number(body.unread)||0:null;
  }
  const api={label,paint,count};
  if(typeof module!=='undefined')module.exports=api;
  root.FLNoticesBadge=api;
  if(!root.document||!root.FLDashboard)return;
  const doc=root.document;
  // A name change clears the badge at once; an answer (or error) for an earlier name is dropped.
  let revision=0;
  async function refresh(){
    const mine=++revision;
    try{
      const people=root.FLDashboard.person&&root.FLDashboard.person();
      const named=people&&typeof people.headers==='function'?people.headers({write:false}):null;
      // Like every other dashboard read, send the scoped dashboard key with the name.
      const key=named&&typeof root.FLDashboard.key==='function'?await root.FLDashboard.key():null;
      const headers=named?{...named,...(key?{'X-API-Key':key}:{})}:null;
      const n=await count({fetch:root.fetch.bind(root),base:root.FLDashboard.base,headers});
      if(mine===revision)paint(doc,n===null?0:n);
    }catch(e){if(mine===revision)paint(doc,0);}
  }
  const people=root.FLPersonSelect;
  if(people&&typeof people.on==='function')people.on(()=>{revision++;paint(doc,0);refresh();});
  refresh();
  root.setInterval(refresh,120000);
})(typeof window==='undefined'?globalThis:window);
