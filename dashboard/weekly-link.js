/* The "Week" menu link (card A49) shows only while Michael's name is chosen. This is tidiness, not
   protection: GET /reports/weekly refuses everyone else. */
(function(root){
  'use strict';
  const isMichael=person=>person?.id==='Michael';
  function paint(doc,person){doc.querySelectorAll('[data-fl-michael-only]').forEach(node=>{node.hidden=!isMichael(person);});}
  if(typeof module!=='undefined')module.exports={isMichael,paint};
  const people=root.FLPersonSelect;
  if(!root.document||!people)return;
  people.on(state=>paint(root.document,state.person));paint(root.document,people.person);
})(typeof window==='undefined'?globalThis:window);
