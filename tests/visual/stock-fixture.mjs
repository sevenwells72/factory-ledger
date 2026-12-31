// Fictional stock for browser checks. No inventory entries are recorded.
export function stockFixture(tokens) {
  const date = d => d==null?null:tokens.get('{{TODAY'+(d>0?'+'+d:d||'')+'}}');
  const catalog=[], items=[];
  function product(id,name,kind,lb,extra) {
    const p={product_id:id,name,kind,sku:'00'+id,family:'granola',archived:false,
      on_hand_lb:lb,held_lb:0,used_lb:0,owed_lb:0,packable_lb:0,deliveries:[],recipe:[],parent:null,
      case_size_lb:kind==='finished'?16:null,lots:lb?[{code:'DEMO-L'+id,lb}]:[],...extra};
    catalog.push(p);
    return p;
  }
  const po=(reference_number,lb,d)=>({reference_number,expected_lb:lb,outstanding_lb:lb,
    expected_date:date(d),supplier:'Fablemoon Supply',oats_kind:null});
  const ingredient=(id,name,lb,used_lb,extra)=>product(id,name,'ingredient',lb,{used_lb,...extra});
  ingredient(11,'Skyfruit peel',87.375,441,{family:'other'});
  ingredient(12,'Stardrop flecks',211.25,813,{family:'chips'});
  ingredient(13,'Prism seeds',67,164,{deliveries:[po('00F517',82.75,null)]});
  ingredient(14,'Ember kernels',51,89);
  ingredient(15,'Flintberry flakes',538.75,761);
  ingredient(16,'Sunspell glaze',930.5,811);
  ingredient(17,'Comet oil',912,602,{deliveries:[po('00F401',9.75,-3),po('00F689',8.5,6)]});
  ingredient(18,'Blue moon extract',3.25,1.75);
  ingredient(19,'Moonroot meal',96,5,{family:'graham'});
  ingredient(20,'Halo coconut curls',83421.25,0,{family:'coconut',lots:[{code:'00J31',lb:1321.25},{code:'00K74',lb:82100}]});
  ingredient(21,'Aster grain',66238.5,0,{family:'other'});
  ingredient(22,'Northstar nectar',33174.75,0,{family:'other'});
  ingredient(23,'Starfall petals',0,37,{family:'sprinkles'});
  ingredient(24,'Snowbell crisps',0.375,91,{family:'graham'});
  ingredient(25,'Meadowmist dust',0,0,{archived:true});
  const batch=(id,name,lb,batch_lb,extra)=>product(id,name,'batch',lb,{batch_lb,recipe:[21],...extra});
  batch(31,'Starloop Crunch #73',13739.5,281);
  batch(32,'Orbit Grove #84',11327.625,219);
  batch(33,'Lunar Lattice #61',3231.25,288);
  batch(34,'Orbit Grove #47',2358.5,183);
  batch(35,'Lunar Lattice #61 EXTRA-KOSHER (SS)',1482.25,288);
  batch(36,'Starloop Crunch #73 EXTRA-KOSHER (SS)',1204,172);
  batch(37,'Cloudcap Squares #58 (plain)',112,162,{recipe:[19,21]});
  batch(38,'Halo coconut spirals',0,262,{family:'coconut',recipe:[20]});
  batch(39,'Driftwood Rings',0,113,{family:'graham'});
  batch(40,'Dawnlight Puffs',0,284,{family:'other',held_lb:73,lots:[{code:'DEMO-H',lb:73,held:true}]});
  const packed=(id,name,lb,parent,extra)=>product(id,name,'finished',lb,{parent,...extra});
  packed(41,'Spark Drops 16 lb',496,null,{owed_lb:176,family:'sprinkles'});
  packed(42,'Halo coconut spirals 16 lb',2192,38,{family:'coconut'});
  packed(43,'Halo coconut loops 16 lb',675,38,{family:'coconut'});
  packed(44,'Lunar Lattice 8 lb',2088,33,{case_size_lb:8});
  packed(45,'Lunar Lattice minis 8 lb case',344,33,{case_size_lb:8});
  const retail={case_size_lb:2.625,panel:'retail_bs'};
  packed(46,'Orbit Grove 6 × 7 oz case',23485.875,32,retail);
  packed(47,'Orbit Grove stars 6 × 7 oz case',6607.125,34,retail);
  packed(48,'Lunar Lattice #61 bulk per lb EXTRA-KOSHER (SS)',837,35,{case_size_lb:null});
  packed(49,'Driftwood carton',0,39);
  // The first affected order also accounts for all stock already on hand.
  const customers=['Demo Starbow Cafe','Demo Kite Bakery','Demo Elm Bistro','Demo Fog Market'];
  function short(p,days,gaps,batches,packable=0,missing=[]) {
    const source=catalog.find(x=>x.product_id===p.parent);
    const gap=gaps.reduce((sum,x)=>sum+x,0);
    p.owed_lb=p.on_hand_lb+gap;
    p.packable_lb=packable;
    items.push({product_id:p.product_id,product:p.name,sku:p.sku,owed_lb:p.owed_lb,on_hand_lb:p.on_hand_lb,held_lb:0,
      short_lb:gap,short_cases:Math.ceil(gap/p.case_size_lb),first_date:date(days),how:source?'make':'buy',
      batches,missing,planned_lb:0,leftover_lb:0,ingredients:!source?'buy':missing.length?'short':'enough',
      source:source?{product_id:source.product_id,product:source.name,free_lb:source.on_hand_lb}:null,
      next_delivery:p.deliveries[0]||null,
      orders:gaps.map((short_lb,i)=>({order_id:100*p.product_id+i,order_number:'DEMO-S'+p.product_id+'-'+(i+1),
        customer:customers[i],requested_ship_date:date(days==null?null:days+i),
        short_lb,remaining_lb:short_lb+(i===0?p.on_hand_lb:0)}))});
  }
  short(packed(51,'Halo coconut arcs 16 lb',64,38,{family:'coconut'}),-31,[208],1);
  short(packed(52,'Halo coconut ribbons 16 lb',0,null,{family:'coconut'}),-18,[432],null);
  short(packed(53,'Lunar Lattice 16 lb',2688,33),-9,[416,704,1056,2432],5,3231.25);
  short(packed(54,'Cloudcap Squares 16 lb (plain)',416,37),-2,[208,336,784],8,112,
    [{product_id:19,product:'Moonroot meal',short_lb:168,needed_lb:264,next_delivery:null,yoshon_only:false}]);
  short(packed(55,'Starloop Crunch – constellation collection with individually wrapped stars 6 × 7 oz',157.5,31,retail),
    0,[73.5],0,73.5);
  short(packed(56,'Little Lanterns 16 lb',0,null,{deliveries:[po('00F728',37.25,null)]}),1,[144],null);
  short(packed(57,'Comet Trails 16 lb',0,null,{deliveries:[po('00F347',272,7)]}),4,[272],null);
  short(packed(58,'Sunspell Discs 16 lb',0,null,{deliveries:[po('00F861',304,-6)]}),null,[304],null);
  return {catalog,items,today:date(0),next_due:date(0),as_of:tokens.get('{{NOW}}')};
}
