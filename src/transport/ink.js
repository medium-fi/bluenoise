// Only luminance frames and their inferred 2D displacements enter this kernel.
// Every point coordinate is expressed in analysis pixels.
export const transport = /* wgsl */ `
struct Params {
 size:vec2u, tiles:vec2u, scale:f32, frame:u32, grain:f32, seed:u32,
 ink:f32, speed:f32, follow:u32, budget:u32
}
struct Dot { xy:vec2f, error:f32, id:u32, power:f32, motion:f32 }
struct Field { count:atomic<u32>, next:atomic<u32>, lost:atomic<u32>, dropped:atomic<u32>, dots:array<Dot> }
struct Bin { n:atomic<u32>, goal:f32, first:u32, used:u32, residual:atomic<i32>,want:u32,up:u32,down:u32, list:array<u32,64> }
struct Pixel { rho:f32 }
struct Moments { m:atomic<i32>,x:atomic<i32>,y:atomic<i32> }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> before:array<f32>;
@group(0) @binding(2) var<storage,read> after:array<f32>;
@group(0) @binding(11) var<storage,read> flow:array<vec2f>;
@group(0) @binding(3) var<storage,read_write> pixels:array<Pixel>;
@group(0) @binding(4) var<storage,read_write> bins:array<Bin>;
@group(0) @binding(5) var<storage,read_write> field:Field;
@group(0) @binding(6) var<storage,read_write> landed:array<Dot>;
@group(0) @binding(7) var<storage,read_write> seeds:Field;
@group(0) @binding(8) var<storage,read_write> moments:array<Moments>;

struct Tally { goal:atomic<u32>, planned:atomic<u32>, up:array<atomic<u32>,256>, down:array<atomic<u32>,256>, changed:atomic<u32>, error:array<atomic<i32>> }
@group(0) @binding(9) var<storage,read_write> tally:Tally;
// Deposit with a tent footprint so a boundary crossing changes the
// occupancy estimate continuously. Fixed-point sums avoid ordering drift.
fn splat(pos:vec2f,value:f32,actual:bool){
 let cell=pos/8.-.5;
 let base=vec2i(floor(cell));let f=fract(cell);
 for(var y=0;y<2;y++){for(var x=0;x<2;x++){
  let b=vec2u(clamp(base+vec2i(x,y),vec2i(0),vec2i(p.tiles)-1));
  let weight=select(1.-f.x,f.x,x==1)*select(1.-f.y,f.y,y==1);
  let delta=i32(round(4096.*value*weight));
  if(actual||value>0.){atomicAdd(&tally.error[tile(b)],delta);}
  if(!actual){atomicAdd(&bins[tile(b)].residual,delta);}
 }}
}
@group(0) @binding(10) var<storage,read_write> printData:array<u32>;
fn hash(a:u32)->u32 {
 var n=a; n=(n^(n>>16))*0x7feb352du;n=(n^(n>>15))*0x846ca68bu;return n^(n>>16);
}
fn rand(a:u32)->f32{return f32(hash(a)>>8)*5.96046448e-8;}
fn index(c:vec2u)->u32{return c.y*p.size.x+c.x;}
fn tile(c:vec2u)->u32{return c.y*p.tiles.x+c.x;}
fn inside(x:vec2f)->bool{return all(x>=vec2f(0))&&all(x<vec2f(p.size));}
fn sq(x:vec2f)->f32{return dot(x,x);}
// Deposit the ink mass of the CURRENT image, even for newly exposed regions.
var<workgroup> sums:array<f32,64>;
var<workgroup> changed:atomic<u32>;
@compute @workgroup_size(8,8) fn raster(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) k:u32){
 let c=id.xy;var r=0.;
 if(all(c<p.size)){
  r=clamp((1.-after[index(c)])*p.ink,0.,1.);
  if(abs(after[index(c)]-before[index(c)])>0.00001){atomicStore(&changed,1u);}
  pixels[index(c)].rho=r;
  if(r>0.){ splat(vec2f(c)+.5,r*p.scale,false); }
 }
 sums[k]=r;workgroupBarrier();
 if(k==0u){
  var m=0.;for(var i=0u;i<64u;i++){m+=sums[i];}
  if(atomicLoad(&changed)!=0u){atomicStore(&tally.changed,1u);}
  bins[tile(wg.xy)].goal=m*p.scale; atomicAdd(&tally.goal,u32(round(m*p.scale*4096.)));
 }
}
// Draw velocities at the particle positions, rather than assigning one
// motion to a whole tile. Midpoint tracing follows a curved displacement.
fn sampleGrid(x:vec2f,offset:u32)->vec2f {
 let size=p.size/4u;
 let q=x*.25-.5;let c=vec2i(floor(q));let t=fract(q);
 let a=vec2u(clamp(c,vec2i(0),vec2i(size)-1));
 let b=vec2u(clamp(c+vec2i(1),vec2i(0),vec2i(size)-1));
 let top=offset+a.y*size.x;let bottom=offset+b.y*size.x;
 return mix(mix(flow[top+a.x],flow[top+b.x],t.x),
            mix(flow[bottom+a.x],flow[bottom+b.x],t.x),t.y);
}
// Approximate a constant flux through a changing density. A slope
// of (new-old)/midpoint converts midpoint velocity to time t. Dampen
// the slope near white, where division by small densities is unstable.
const slopeGain=.68;
fn timedVelocity(x:vec2f,t:f32,offset:u32)->vec2f {
 let slope=sampleGrid(x,offset).x;
 return sampleGrid(x,0u)/(1.+slopeGain*(t-.5)*slope);
}
fn infer(x:vec2f)->vec2f {
 let base=p.size.x*p.size.y/16u;
 let shift=flow[base];let y=x+shift;
 let v=sampleGrid(y,0u);
 let ordinary=sampleGrid(y+.5*v,0u);
 let thinning=flow[base+1u].y;
 if(thinning<=0.){return shift+ordinary;}
 // Two half steps share one pressure solve. This also accounts for
 // the curvature of paths which cross a moving silhouette.
 let slope=base+2u+base/4u;
 let start=v/(1.-.5*slopeGain*sampleGrid(y,slope).x);
 let first=.5*timedVelocity(y+.25*start,.25,slope);
 let middle=y+first;
 let second=.5*timedVelocity(middle+.25*sampleGrid(middle,0u),.75,slope);
 return shift+mix(ordinary,first+second,thinning);
}
// Sensor grain can clip a pale pixel to white. Project the center onto
// the nearest pale support within a subpixel step. Inset the candidate
// to keep its float32 round trip inside the chosen pixel.
fn nearbyInk(xy:vec2f)->vec2f{
 let center=vec2i(xy);
 var best=.85*.85;var pos=xy;
 for(var v=-1;v<=1;v++){
   for(var u=-1;u<=1;u++){
     let b=center+vec2i(u,v);
     if(any(b<vec2i(0))||any(b>=vec2i(p.size))){continue;}
     let density=pixels[index(vec2u(b))].rho;
     if(density<=0.||density>.1){continue;}
     let point=clamp(xy,vec2f(b)+.02,vec2f(b)+.98);
     let score=sq(point-xy);
     if(score<best){pos=point;best=score;}
   }
 }
 return pos;
}
@compute @workgroup_size(128) fn advect(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=atomicLoad(&field.count)){return;}
 var d=field.dots[i];
 var xy=d.xy;
 // Translation preserves spacing. Only the remaining image-driven
 // displacement can justify faster local relaxation, in units of pitch.
 d.motion=0.;
 if(p.follow!=0u){
   let v=infer(xy);
   xy+=v;
   let residual=v-flow[(p.size.x*p.size.y)/16u];
   d.motion=smoothstep(.08,.62,length(residual)*sqrt(p.scale));
 }
 if(!inside(xy)){atomicAdd(&field.lost,1u);return;}
 if(pixels[index(vec2u(xy))].rho<=0.){
   var pos=xy;
   if(p.follow==1u){pos=nearbyInk(xy);}
   if(all(pos==xy)){atomicAdd(&field.lost,1u);return;}
   xy=pos;
 }
 d.xy=xy;
 let b=tile(vec2u(xy)/8u);
 let slot=atomicAdd(&bins[b].n,1u);
 if(slot<64u){splat(xy,-1.,false);landed[i]=d;bins[b].list[slot]=i;}
 else{atomicAdd(&field.dropped,1u);}
}
// Only a repeated whole input may settle. Unchanged regions can still
// participate in redistribution when a different part of the image moves.
fn still()->bool {
 return p.follow==1u && p.frame>=16u && atomicLoad(&tally.changed)==0u;
}
// First choose the local exchanges. Rank one optional addition and
// removal per tile, then distribute the global rounding error by priority.
@compute @workgroup_size(128) fn vote(@builtin(global_invocation_id) id:vec3u){
 let b=id.x;if(b>=p.tiles.x*p.tiles.y){return;}
 let goal=bins[b].goal;
 let n=i32(min(64u,atomicLoad(&bins[b].n)));
 let diff=goal-f32(n);
 if(abs(diff)<3.5 && n<=i32(ceil(goal))+2 && still()){
   bins[b].want=u32(n);atomicAdd(&tally.planned,u32(n));
   bins[b].up=4294967295u;bins[b].down=4294967295u;return;
 }
 let filtered=f32(atomicLoad(&bins[b].residual))/4096.;
 let d=select(mix(filtered,diff,.16),diff,p.frame==0u || abs(diff)>3.5);
 let threshold=select(select(.83,1.55,p.follow!=0u),.5,p.frame==0u);
 let adjustment=sign(d)*ceil(max(0.,abs(d)-threshold));
 let want=select(0,clamp(n+i32(adjustment),0,min(27,i32(ceil(goal))+2)),goal>0.);
 bins[b].want=u32(want);
 atomicAdd(&tally.planned,u32(want));
 let priority=mix(d,diff,.18)-f32(want-n);
 // Only rank optional changes. The pressure solve predicts a signed
 // source fraction for this tile. Favor a broad active neighborhood
 // over remote rounding errors when net ink is changing quickly.
 let base=(p.size.x*p.size.y)/16u;
 let weights=select(vec2f(0.),flow[base+1u],p.follow==1u&&p.frame>=6u);
 let strength=weights.x;
 let hint=flow[base+2u+b];
 let bias=strength*clamp(.8*hint.x*goal,-1.,1.);
 let bonus=strength*.48*smoothstep(.005,.09,hint.y);
 // Leave room for both terms within the 256 priority buckets.
 let width=mix(136.,60.,strength);
 bins[b].up=4294967295u;bins[b].down=4294967295u;
 if(goal>0. && f32(want)<goal+.45){
  let bucket=u32(clamp(127.-(priority+bias+bonus)*width-3.*rand(b*1289u),0.,255.));
  let rank=atomicAdd(&tally.up[bucket],1u);bins[b].up=(bucket<<20)|rank;
 }
 if(want>0){
  // If this tile is already shedding dots, charge for a further
  // optional removal. The global quota and mandatory changes stand.
  let penalty=select(0.,1.2*weights.y,i32(want)<n);
  let bucket=u32(clamp(127.+(priority+bias-bonus+penalty)*width-3.*rand(b*7289u),0.,255.));
  let rank=atomicAdd(&tally.down[bucket],1u);bins[b].down=(bucket<<20)|rank;
 }
}
@compute @workgroup_size(1) fn prefix(){
 var hi=0u;var lo=0u;
 for(var i=0u;i<256u;i++){
  hi+=atomicExchange(&tally.up[i],hi);
  lo+=atomicExchange(&tally.down[i],lo);
 }
}
fn quota(b:u32)->u32{
 let planned=atomicLoad(&tally.planned);let goal=min(p.budget,(atomicLoad(&tally.goal)+2048u)/4096u);
 var n=bins[b].want;
 if(goal>planned){
  let code=bins[b].up;
  if(code!=4294967295u&&atomicLoad(&tally.up[code>>20])+(code&1048575u)<goal-planned){n++;}
 }else if(goal<planned){
  let code=bins[b].down;
  if(code!=4294967295u&&atomicLoad(&tally.down[code>>20])+(code&1048575u)<planned-goal){n--;}
 }
 return n;
}
var<workgroup> keep:array<Dot,64>;
var<workgroup> ranks:array<f32,64>;
var<workgroup> mask:array<u32,64>;
var<workgroup> high:atomic<u32>;
var<workgroup> num:u32;
var<workgroup> add:u32;
var<workgroup> start:u32;
var<workgroup> available:u32;
var<workgroup> candidate:array<vec2f,64>;
fn separation(b:vec2u,x:vec2f,omit:u32)->f32{
 var r=100.;
 for(var y=max(0,i32(b.y)-1);y<=min(i32(p.tiles.y)-1,i32(b.y)+1);y++){
  for(var a=max(0,i32(b.x)-1);a<=min(i32(p.tiles.x)-1,i32(b.x)+1);a++){
   let j=tile(vec2u(u32(a),u32(y)));let n=min(64u,atomicLoad(&bins[j].n));
   for(var l=0u;l<n;l++){
    let ix=bins[j].list[l];if(ix!=omit){r=min(r,sq(landed[ix].xy-x));}
   }
  }
 }
 return r;
}
// A small hysteresis band avoids killing and re-birthing a point each
// time it crosses a tile edge. Only the deficit is seeded, never the field.
@compute @workgroup_size(8,8) fn populate(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) k:u32){
 let b=tile(wg.xy);
 if(k==0u){available=min(atomicLoad(&bins[b].n),64u);}
 let n=workgroupUniformLoad(&available);
 if(k==0u){
  let want=quota(b);
  num=min(want,n);add=want-num;start=atomicAdd(&seeds.count,want);
  bins[b].first=start;bins[b].used=want;
 }
 if(k<n){keep[k]=landed[bins[b].list[k]];mask[k]=1u;}
 workgroupBarrier();
 let retained=workgroupUniformLoad(&num);
 let grow=workgroupUniformLoad(&add);
 if(retained<n){
   if(k<n){
    let x=keep[k].xy;
    let sep=separation(wg.xy,x,bins[b].list[k]);
    ranks[k]=pixels[index(vec2u(x))].rho*sep+.0001*rand(keep[k].id);
   }
   workgroupBarrier();
   if(k==0u){
    for(var j=retained;j<n;j++){
      var worst=1e20;var at=0u;
      for(var t=0u;t<n;t++){if(ranks[t]<worst){worst=ranks[t];at=t;}}
      ranks[at]=1e21;mask[at]=0u;
    }
   }
   workgroupBarrier();
 }
 if(k<n && mask[k]>0u){
  var offset=0u;for(var j=0u;j<k;j++){offset+=mask[j];}
  seeds.dots[start+offset]=keep[k];
 }
 if(grow==0u){return;}
 let c=id.xy;let key=index(c);var rho=0.;
 if(all(c<p.size)){rho=pixels[key].rho;}
 let jitter=vec2f(rand(key*7u+p.frame+p.seed),rand(key*13u+17u*p.frame+p.seed));
 let x=vec2f(c)+.1+.8*jitter;
 candidate[k]=x;
 var r=100.;
 if(rho>0.){r=separation(wg.xy,x,4294967295u);}
 for(var i=0u;i<grow;i++){
  if(k==0u){atomicStore(&high,0u);}
  workgroupBarrier();
  let score=r*rho*(.83+.17*rand(key+123u));
  if(rho>0.){atomicMax(&high,((1u+u32(score*200000.))<<6u)|k);}
  workgroupBarrier();
  let win=atomicLoad(&high)&63u;
  let born=candidate[win];
  if(k==0u){
    let uid=atomicAdd(&field.next,1u)+1u;
    seeds.dots[start+retained+i]=Dot(born,0.,uid,0.,0.);
  }
  r=min(r,sq(x-born));workgroupBarrier();
 }
}
fn deposit(i:u32,m:f32,x:vec2f){
 let d=x-seeds.dots[i].xy;
 atomicAdd(&moments[i].m,i32(round(m*4096.)));
 atomicAdd(&moments[i].x,i32(round(m*d.x*4096.)));
 atomicAdd(&moments[i].y,i32(round(m*d.y*4096.)));
}
// Pixel quadrature of the power cells. Split a boundary pixel between the
// closest two sites to avoid integer-pixel locking during slow movement.
@compute @workgroup_size(8,8) fn integrate(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wg:vec3u){
 let c=id.xy;if(any(c>=p.size)){return;}
 let rho=pixels[index(c)].rho;if(rho<=0.){return;}
 let x=vec2f(c)+.5;
 var a=0u;var b=0u;var da=1e5;var db=1e5;
 for(var y=max(0,i32(wg.y)-1);y<=min(i32(p.tiles.y)-1,i32(wg.y)+1);y++){
  for(var u=max(0,i32(wg.x)-1);u<=min(i32(p.tiles.x)-1,i32(wg.x)+1);u++){
   let j=tile(vec2u(u32(u),u32(y)));let end=bins[j].first+bins[j].used;
   for(var l=bins[j].first;l<end;l++){
    let s=seeds.dots[l];let d=sq(x-s.xy)-s.power;
    if(d<da){db=da;b=a;da=d;a=l;}else if(d<db){db=d;b=l;}
   }
  }
 }
 if(da>1e4){return;}
 // Integrate the half square cut by the power bisector in local pixel
 // coordinates. Reflect the normal to the first octant and measure from
 // the nearest corner. h is the intercept on the dominant axis.
 // The smaller piece is a triangle or a trapezoid. Transfer its first
 // moment as well as its mass, so a sweeping edge moves continuously.
 var share=0.;
 var moment=vec2f(0.);
 if(db<1e4){
  let edge=seeds.dots[b].xy-seeds.dots[a].xy;
  let normal=abs(edge);
  let major=max(1e-6,max(normal.x,normal.y));
  let slope=min(normal.x,normal.y)/major;
  let h=.5*(1.+slope)-.5*(db-da)/major;
  if(h>0.){
   if(h<slope){
    share=.5*h*h/slope;
    moment=share*(.5-vec2f(h,h/slope)/3.);
   }else{
    share=h-.5*slope;
    moment=vec2f(.5*(share-h*h+h*slope-slope*slope/3.),slope/12.);
   }
   moment=sign(edge)*select(moment,moment.yx,normal.y>normal.x);
   deposit(b,share*rho,x+moment/max(share,1e-8));
  }
 }
 deposit(a,(1.-share)*rho,x-moment/(1.-share));
}
// A power update only affects motion once we integrate the new cells.
// The prediction fades for balanced cells and grain-sized deviations.
fn fitCell(i:u32,predicting:bool)->Dot {
 var d=seeds.dots[i];
 let mass=f32(atomicLoad(&moments[i].m))/4096.;
 let error=mass*p.scale-1.;
 let disp=vec2f(f32(atomicLoad(&moments[i].x)),f32(atomicLoad(&moments[i].y)))/4096.;
 let delta=disp/max(mass,.6/p.scale);
 // A large residual justifies a longer centroid step. Ease off on
 // small corrections, whose directions are sensitive to grain.
 let fraction=d.motion*smoothstep(.055,.26,length(delta)*sqrt(p.scale));
 let speed=select(mix(p.speed,.92,fraction),.58,p.frame<6u);
 let small=1.-smoothstep(.07,.27,length(delta)*sqrt(p.scale));
 var step=delta*speed*(1.-.45*p.grain*small);
 step*=min(1.,min(1.45,.58*inverseSqrt(p.scale))/max(.0001,length(step)));
 // A soft dead zone suppresses subpixel correction chatter.
 let threshold=select(.014,0.,p.frame<6u);
 step*=max(0.,1.-threshold/max(length(step),1e-5));
 if(still()){step=vec2f(0);}
 let strength=select(1.,smoothstep(.09,.38,abs(error))*(1.-.7*p.grain),predicting);
 var xy=d.xy+strength*step;
 if(!inside(xy)||pixels[index(vec2u(xy))].rho<=0.){xy=d.xy;}

 d.xy=xy;
 d.error=error;
 let power=clamp(.89*d.power-.52*error/p.scale,-.75/p.scale,.75/p.scale);
 d.power=mix(d.power,power,strength);
 return d;
}
// Every invocation owns one seed. The next dispatch reads these updated
// cells with the original bin lists. No second vote or buffer copy.
@compute @workgroup_size(128) fn predict(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=min(p.budget,atomicLoad(&seeds.count))){return;}
 seeds.dots[i]=fitCell(i,true);
 atomicStore(&moments[i].m,0);
 atomicStore(&moments[i].x,0);
 atomicStore(&moments[i].y,0);
}
@compute @workgroup_size(128) fn correct(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;let count=min(p.budget,atomicLoad(&seeds.count));
 if(i==0u){atomicStore(&field.count,count);
  printData[0]=count;printData[1]=atomicLoad(&field.dropped);
  printData[2]=atomicLoad(&field.next);printData[3]=0x1cedu;}
 if(i>=count){return;}
 landed[i]=fitCell(i,false);
}
// First moment of target ink around this point. The neighbor loop below
// subtracts the matching moment of the dots. Scale the footprint with
// pitch, limiting support to the available neighborhood on sparse prints.
fn inkMoment(x:vec2f,pitch:f32,inv:f32)->vec2f {
 let radius=i32(ceil(1.4*min(4.,pitch)));
 var drift=vec2f(0.);
 for(var j=-radius;j<=radius;j++){
  for(var k=-radius;k<=radius;k++){
   let c=vec2i(x)+vec2i(k,j);
   if(any(c<vec2i(0))||any(c>=vec2i(p.size))){continue;}
   let v=vec2f(c)+.5-x;
   drift+=v*exp(-inv*sq(v))*pixels[index(vec2u(c))].rho*p.scale;
  }
 }
 return drift;
}
// Project the centroid proposals onto local spacing constraints. Each
// Jacobi sweep reads an immutable set and moves both ends of a short pair.
// Reuse the two buffers whose old contents were consumed by populate.
fn proposal(i:u32,fromField:bool)->Dot {
 if(fromField){return field.dots[i];}
 return landed[i];
}
fn resolve(i:u32,fromField:bool,last:bool) {
 let count=min(p.budget,atomicLoad(&seeds.count));
 if(i>=count){return;}
 var d=proposal(i,fromField);
 // Bin membership stays attached to the original site during these small steps.
 let b=vec2i(seeds.dots[i].xy)/8;
 let pitch=inverseSqrt(p.scale);
 let rho=pixels[index(vec2u(d.xy))].rho;
 let reach=min(7.,pitch*1.85);
 let fraction=select(.84,.75,last);
 // Apply the density correction once. The remaining two spacing
 // projections absorb any new contacts before the field is printed.
 let update=!fromField&&!last&&p.follow==1u&&p.frame>=6u;
 let inv=1.35*max(p.scale,1./16.);
 var drift=vec2f(0.);
 if(update){drift=inkMoment(d.xy,pitch,inv);}
 var step=vec2f(0.);
 var n=0.;
 for(var y=max(0,b.y-1);y<=min(i32(p.tiles.y)-1,b.y+1);y++){
  for(var x=max(0,b.x-1);x<=min(i32(p.tiles.x)-1,b.x+1);x++){
   let j=tile(vec2u(u32(x),u32(y)));
   let end=min(count,bins[j].first+bins[j].used);
   for(var u=bins[j].first;u<end;u++){
    if(u==i){continue;}
    let other=proposal(u,fromField);
    let diff=d.xy-other.xy;
    let r2=sq(diff);
    if(r2>=reach*reach){continue;}
    if(update){drift+=diff*exp(-inv*r2);}
    // Nominal Paper diameter is .66 pitches. During compression aim
    // for a fraction of the denser side's expected local spacing.
    let density=max(rho,pixels[index(vec2u(other.xy))].rho);
    let motion=max(d.motion,other.motion);
    let local=fraction*inverseSqrt(max(.18,density));
    let gap=min(reach,pitch*mix(.68,local,motion));
    if(r2>=gap*gap){continue;}
    let r=sqrt(r2);
    var dir=diff/max(.000001,r);
    if(r<=1e-6){
      let a=6.2831853*rand(d.id^other.id);
      dir=vec2f(cos(a),sin(a))*select(-1.,1.,d.id<other.id);
    }
    step+=dir*(gap-r);
    n+=1.;
   }
  }
 }
 if((n>0.||update)&&!still()){
  // Limit the combined step at multi-way contacts and near white margins.
  step*=min(.54/max(1.,.5*n),.76/max(1e-5,length(step)));
  if(update){
    let extent=length(drift);
    let amount=(1.-.8*p.grain)*smoothstep(.06,.23,extent/pitch);
    step+=drift*amount*min(.50,.36/max(1e-5,extent));
  }
  let next=d.xy+step;
  if(inside(next)&&pixels[index(vec2u(next))].rho>0.){d.xy=next;}
 }
 if(fromField){landed[i]=d;}else{field.dots[i]=d;}
 if(!last){return;}
 // The next density solve must see the exact same positions we print.
 splat(d.xy,-1.,true);
 let k=i*4u+4u;
 printData[k]=bitcast<u32>(d.xy.x);
 printData[k+1]=bitcast<u32>(d.xy.y);
 printData[k+2]=d.id;
 printData[k+3]=bitcast<u32>(d.error);
}
@compute @workgroup_size(128) fn separate(@builtin(global_invocation_id) id:vec3u){resolve(id.x,false,false);}
@compute @workgroup_size(128) fn rebalance(@builtin(global_invocation_id) id:vec3u){resolve(id.x,true,false);}
@compute @workgroup_size(128) fn finish(@builtin(global_invocation_id) id:vec3u){resolve(id.x,false,true);}
`;
