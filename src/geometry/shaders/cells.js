import { boundaryIntegral, lineIntegral, sampledEdge } from './edges.js';
import { linearSolve } from './linear.js';

function buildTree(stop) {
  return /* wgsl */ `@compute @workgroup_size(64) fn build(@builtin(global_invocation_id) id:vec3u){${stop}
 let i=id.x;if(i>=p.count){return;}let s=sites[i];
 var x=min(u32(max(0.0,s.x)*f32(p.side)/f32(p.width)),p.side-1u);
 var y=min(u32(max(0.0,s.y)*f32(p.side)/f32(p.height)),p.side-1u);
 atomicStore(&tree[p.nodes+p.side*p.side+i],atomicExchange(&tree[p.nodes+y*p.side+x],i));
 var level=p.side;
 loop {let offset=(level*level-1u)/3u;atomicMax(&tree[offset+y*level+x],ordered(s.z));if(level==1u){break;}level/=2u;x/=2u;y/=2u;}
}
`;
}

function clipTree(clip, stack) {
  return /* wgsl */ ` // Every subsequent clip shrinks this convex polygon. Its current box and
 // maximum squared radius therefore conservatively bound the remaining cell.
 var cellLo=vec2f(1e30);var cellHi=vec2f(-1e30);var radius2=0.0;
 for(var k=0u;k<poly.count;k++){let q=position(poly.v[k])+site.xy;cellLo=min(cellLo,q);cellHi=max(cellHi,q);radius2=max(radius2,dot(position(poly.v[k]),position(poly.v[k])));}
 cellLo-=vec2f(.001);cellHi+=vec2f(.001);radius2+=max(.001,radius2*1e-5);
 var stack:array<vec3u,${stack}>;var top=1u;stack[0]=vec3u(1u,0u,0u);
 loop {
  if(top==0u||poly.count==0u){break;}top--;let node=stack[top];let level=node.x;
  let maxBits=atomicLoad(&tree[(level*level-1u)/3u+node.z*level+node.y]);if(maxBits==0u){continue;}
  let lo=vec2f(f32(node.y)*f32(p.width),f32(node.z)*f32(p.height))/f32(level);
  let hi=lo+vec2f(f32(p.width),f32(p.height))/f32(level);var excluded=true;
  let separation=max(max(lo-cellHi,cellLo-hi),vec2f(0.0));
  if(dot(separation,separation)-unordered(maxBits)>radius2-site.z+1e-4){continue;}
  for(var k=0u;k<poly.count;k++){
   let q=position(poly.v[k])+site.xy;let delta=max(max(lo-q,q-hi),vec2f(0.0));
   if(dot(delta,delta)-unordered(maxBits)<dot(position(poly.v[k]),position(poly.v[k]))-site.z+1e-4){excluded=false;break;}
  }
  if(excluded){continue;}
  if(level==p.side){
   var j=atomicLoad(&tree[p.nodes+node.z*p.side+node.y]);
   loop {
    if(j==NONE){break;}
    if(j!=i){
     let other=sites[j];let d=other.xy-site.xy;
     if(dot(d,d)<1e-16){if(other.z>site.z||(other.z==site.z&&j<i)){poly.count=0u;}}
     else if(!${clip}(&poly,2.0*d,dot(d,d)+site.z-other.z,j)){return;}
    }
    j=atomicLoad(&tree[p.nodes+p.side*p.side+j]);
   }
  }else{
   let center=(lo+hi)*0.5;let closest=select(0u,1u,site.x>=center.x)+select(0u,2u,site.y>=center.y);
   for(var k=0u;k<4u;k++){let child=(3u-k)^closest;if(top>=${stack}u){flag(2u);return;}stack[top]=vec3u(level*2u,node.y*2u+(child&1u),node.z*2u+(child>>1u));top++;}
  }
 }
`;
}

const markOverflow =
  'var<private> currentSite:u32; fn flag(reason:u32){work[7u*p.count+currentSite]=1.0;}';
const reportOverflow =
  'fn flag(reason:u32){atomicAdd(&tree[p.nodes+p.side*p.side+p.count],1u);atomicMax(&tree[p.nodes+p.side*p.side+p.count+1u],reason);}';

// Most cells fit in 24 vertices. Only overflowing sites repeat the clip
// with a larger scratch polygon. The stored neighbor limit never changes.
export function cellShader(
  { densitySide, neighborCapacity: neighbors, forceStopOffset },
  levels,
  fast
) {
  const vertices = fast ? 24 : neighbors * 2;
  const stack = fast ? 28 : 40;
  const clip = fast ? 'clipInPlace' : 'clip';
  const retry = fast
    ? 'currentSite=i;work[7u*p.count+i]=0.0;'
    : 'if(work[7u*p.count+i]==0.0){return;}';
  const stop = `\n if(work[${forceStopOffset}u]>0.0){return;}`;
  // Only during recovery can the graph predict the mass of a quiet cell.
  const linearized = `if(work[${forceStopOffset + 2}u]>0.0 && work[${forceStopOffset + 3}u+i]==0.0){return;}`;
  const countPass = `if(id.x==0u){work[${forceStopOffset + 1}u]+=1.0;}`;
  let code = /* wgsl */ `
struct Params { width:u32,height:u32,count:u32,side:u32,nodes:u32,leafStart:u32,groups:u32,pad:u32,targetMass:f32,step:f32,ridge:f32,linearTolerance2:f32 }
struct Vertex { x:f32, y:f32, neighbor:u32 }
fn vertex(q:vec2f,neighbor:u32,pad:u32)->Vertex{return Vertex(q.x,q.y,neighbor);}
fn position(v:Vertex)->vec2f{return vec2f(v.x,v.y);}
struct Polygon { v:array<Vertex,${vertices}>, count:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read_write> sites:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> density:array<f32>;
@group(0) @binding(3) var<storage,read_write> tree:array<atomic<u32>>;
@group(0) @binding(4) var<storage,read_write> moments:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> edges:array<vec2f>;
@group(0) @binding(6) var<storage,read_write> work:array<f32>;
@group(0) @binding(7) var<storage,read_write> partials:array<vec4f>;
@group(0) @binding(8) var<storage,read_write> state:array<f32>;
const NONE:u32=0xffffffffu;
// Horizontal moment tree: nodes store mass and first/second x moments about
// their own left endpoint. Queries add local moments; they never subtract
// large global antiderivatives.
const DENSITY_SIDE:u32=${densitySide}u; // Specialized to the fixed image width at initialization.
fn densitySide()->u32 {return DENSITY_SIDE;}
fn densityNode(row:u32,node:u32)->vec3f {let base=4u*p.width*p.height+3u*(row*2u*densitySide()+node);return vec3f(density[base],density[base+1u],density[base+2u]);}
fn shiftMoments(v:vec3f,offset:f32)->vec3f {return vec3f(v.x,v.y+offset*v.x,v.z+2.0*offset*v.y+offset*offset*v.x);}
fn densityUp(i:u32,span:u32){
 let side=densitySide();let nodes=side/span;if(i>=p.height*nodes){return;}let row=i/nodes;let node=nodes+i%nodes;
 let value=densityNode(row,node*2u)+shiftMoments(densityNode(row,node*2u+1u),f32(span*2u));
 let out=4u*p.width*p.height+3u*(row*2u*side+node);density[out]=value.x;density[out+1u]=value.y;density[out+2u]=value.z;
}
fn ordered(v:f32)->u32 {let b=bitcast<u32>(v);return select(b^0x80000000u,~b,(b&0x80000000u)!=0u);}
fn unordered(v:u32)->f32{return bitcast<f32>(select(~v,v^0x80000000u,(v&0x80000000u)!=0u));}
${fast ? markOverflow : reportOverflow}
// Block-local antiderivatives avoid subtracting large global x/x² moments.
// Green's theorem then integrates a cell using only its boundary crossings.
@compute @workgroup_size(64) fn prefix(@builtin(global_invocation_id) id:vec3u){
 let blocks=(p.width+3u)/4u;let row=id.x/blocks;let start=(id.x%blocks)*4u;if(row>=p.height){return;}
 var sums=vec3f(0.0);
 for(var x=start;x<min(start+4u,p.width);x++){
  let i=row*p.width+x;let out=p.width*p.height+3u*i;
  density[out]=sums.x;density[out+1u]=sums.y;density[out+2u]=sums.z;
  let t=f32(x-start);sums+=density[i]*vec3f(1.0,t+0.5,t*t+t+1.0/3.0);
 }
 let out=4u*p.width*p.height+3u*(row*2u*densitySide()+densitySide()+start/4u);density[out]=sums.x;density[out+1u]=sums.y;density[out+2u]=sums.z;
}
@compute @workgroup_size(64) fn clear(@builtin(global_invocation_id) id:vec3u){${stop}${countPass}
 let i=id.x;if(i<p.nodes){atomicStore(&tree[i],0u);}if(i<p.side*p.side){atomicStore(&tree[p.nodes+i],NONE);}
 if(i==0u && p.pad!=2u){atomicStore(&tree[p.nodes+p.side*p.side+p.count],0u);atomicStore(&tree[p.nodes+p.side*p.side+p.count+1u],0u);}
}
${buildTree(stop)}fn append(poly:ptr<function,Polygon>,q:vec2f,neighbor:u32)->bool{
 // Re-clipping a cached plane can round its intersection onto an existing
 // endpoint. Keep the first vertex's incoming edge; the new edge has zero
 // length. Exact equality only: no short, nonzero edge is approximated away.
 if((*poly).count>0u && all(position((*poly).v[(*poly).count-1u])==q)){return true;}
 if((*poly).count>=${vertices}u){flag(1u);return false;}
 (*poly).v[(*poly).count]=vertex(q,neighbor,0u);(*poly).count++;return true;
}
fn clip(poly:ptr<function,Polygon>,normal:vec2f,c:f32,neighbor:u32)->bool{
 // A surviving edge certifies that this exact competitor plane was already
 // applied to this polygon. Periodic copies have different planes per ID.
 for(var k=0u;k<(*poly).count;k++){if((*poly).v[k].neighbor==neighbor){return true;}}
 // Cached neighbors and certified leaf visits often supply planes that do
 // not cut this cell. Avoid rebuilding an unchanged polygon in that case.
 var cuts=false;
 for(var k=0u;k<(*poly).count;k++){if(dot(normal,position((*poly).v[k]))-c>0.0){cuts=true;break;}}
 if(!cuts){return true;}
 var out:Polygon;out.count=0u;let n=(*poly).count;
 for(var k=0u;k<n;k++){
  let a=(*poly).v[k];let b=(*poly).v[(k+1u)%n];let u=dot(normal,position(a))-c;let v=dot(normal,position(b))-c;
  if((u<=0.0)!=(v<=0.0)){
   if(!append(&out,position(a)+(u/(u-v))*(position(b)-position(a)),select(neighbor,b.neighbor,u<=0.0))){return false;}
  }
  if(v<=0.0){if(!append(&out,position(b),b.neighbor)){return false;}}
 }
 // At the closing seam, the last vertex owns the real incoming edge and
 // the first owns the zero-length closing edge. Preserve the real tag.
 if(out.count>1u && all(position(out.v[0])==position(out.v[out.count-1u]))){out.v[0].neighbor=out.v[out.count-1u].neighbor;out.count--;}
 (*poly).count=out.count;for(var k=0u;k<out.count;k++){(*poly).v[k]=out.v[k];}return true;
}
fn clipInPlace(poly:ptr<function,Polygon>,normal:vec2f,c:f32,neighbor:u32)->bool{
 for(var k=0u;k<(*poly).count;k++){if((*poly).v[k].neighbor==neighbor){return true;}}
 let n=(*poly).count;if(n==0u){return true;}
 var firstOutside=n;var transitions=0u;
 var previousInside=dot(normal,position((*poly).v[n-1u]))-c<=0.0;
 for(var k=0u;k<n;k++){
  let inside=dot(normal,position((*poly).v[k]))-c<=0.0;
  if(!inside && firstOutside==n){firstOutside=k;}
  if(inside!=previousInside){transitions++;}previousInside=inside;
 }
 if(firstOutside==n){return true;}
 if(transitions==0u){(*poly).count=0u;return true;}
 // Starting outside a convex polygon's single inside chain leaves room for
 // each output before its next unread input. Roundoff can break that chain;
 // let the generic fallback handle such a polygon without overwriting it.
 if(transitions!=2u){flag(1u);return false;}
 if(firstOutside!=0u){
  var moved=0u;var cycle=0u;
  while(moved<n){
   let saved=(*poly).v[cycle];var current=cycle;
   loop{
    let next=(current+firstOutside)%n;if(next==cycle){break;}
    (*poly).v[current]=(*poly).v[next];current=next;moved++;
   }
   (*poly).v[current]=saved;moved++;cycle++;
  }
 }
 let first=(*poly).v[0];var a=first;var u=dot(normal,position(a))-c;
 (*poly).count=0u;
 for(var k=1u;k<=n;k++){
  var b=first;if(k<n){b=(*poly).v[k];}
  let v=dot(normal,position(b))-c;
  if((u<=0.0)!=(v<=0.0)){
   if(!append(poly,position(a)+(u/(u-v))*(position(b)-position(a)),select(neighbor,b.neighbor,u<=0.0))){return false;}
  }
  if(v<=0.0){if(!append(poly,position(b),b.neighbor)){return false;}}
  a=b;u=v;
 }
 let count=(*poly).count;
 if(count>1u && all(position((*poly).v[0])==position((*poly).v[count-1u]))){(*poly).v[0].neighbor=(*poly).v[count-1u].neighbor;(*poly).count--;}
 return true;
}
fn sample(q:vec2f)->f32{
 let x=min(u32(max(0.0,q.x)),p.width-1u);let y=min(u32(max(0.0,q.y)),p.height-1u);return density[y*p.width+x];
}
fn primitive(x:f32,row:u32,start:u32)->vec3f{
 let end=min(start+4u,p.width);let col=min(max(u32(max(0.0,floor(x))),start),end-1u);
 let index=row*p.width+col;let base=p.width*p.height+3u*index;let a=f32(col-start);let b=clamp(x-f32(start),a,a+1.0);let r=density[index];
 return vec3f(density[base],density[base+1u],density[base+2u])+r*vec3f(b-a,(b*b-a*a)*0.5,(b*b*b-a*a*a)/3.0);
}
fn flux(q:vec2f,origin:vec2f)->vec4f{
 let low=clamp(min(q.x,origin.x),0.0,f32(p.width));let high=clamp(max(q.x,origin.x),0.0,f32(p.width));
 let row=min(u32(max(0.0,q.y)),p.height-1u);var sum=vec3f(0.0);
 let first=min(u32(low)/4u,(p.width-1u)/4u);let last=min(u32(high)/4u,(p.width-1u)/4u);
 let a=first*4u;let b=last*4u;
 if(first==last){sum=shiftMoments(primitive(high,row,a)-primitive(low,row,a),f32(a)-origin.x);}
 else{
  sum=shiftMoments(primitive(f32(a+4u),row,a)-primitive(low,row,a),f32(a)-origin.x);
  sum+=shiftMoments(primitive(high,row,b)-primitive(f32(b),row,b),f32(b)-origin.x);
  let side=densitySide();var left=side+first+1u;var right=side+last;var level=side;var span=4u;
  while(left<right){
   if((left&1u)!=0u){sum+=shiftMoments(densityNode(row,left),f32((left-level)*span)-origin.x);left++;}
   if((right&1u)!=0u){right--;sum+=shiftMoments(densityNode(row,right),f32((right-level)*span)-origin.x);}
   left/=2u;right/=2u;level/=2u;span*=2u;
  }
 }

 let dy=q.y-origin.y;let sign=select(-1.0,1.0,q.x>=origin.x);
 return sign*vec4f(sum.x,sum.y,dy*sum.x,sum.z+dy*dy*sum.x);
}
${boundaryIntegral()}${lineIntegral()}@compute @workgroup_size(64) fn integrate(@builtin(global_invocation_id) id:vec3u){${stop}
 let i=id.x;if(i>=p.count){return;}${linearized}${retry}let site=sites[i];var poly:Polygon;poly.count=4u;
 poly.v[0]=vertex(-site.xy,NONE,0u);poly.v[1]=vertex(vec2f(f32(p.width),0.0)-site.xy,NONE,0u);
 poly.v[2]=vertex(vec2f(f32(p.width),f32(p.height))-site.xy,NONE,0u);poly.v[3]=vertex(vec2f(0.0,f32(p.height))-site.xy,NONE,0u);
 // Previous cell neighbors are a conservative warm start, never a shortlist:
 // the certified quadtree below still checks every possible new competitor.
  var last=NONE;
  for(var k=0u;k<${neighbors}u;k++){
   let cached=edges[i*${neighbors}u+k].x;if(cached<0.0){break;}let j=u32(cached);
   if(j==i || j>=p.count || j==last){continue;}last=j;
   let other=sites[j];let d=other.xy-site.xy;
   if(dot(d,d)>1e-16){if(!${clip}(&poly,2.0*d,dot(d,d)+site.z-other.z,j)){return;}}
  }
${clipTree(clip, stack)} if(poly.count>${neighbors}u){flag(3u);return;}
 var edgeCount=0u;
 // Exact fast path for constant-density cells. Test the complete pixel box
 // (including the boundary's opposite side for Hessian conductances).
 var uniform=false;var rho=0.0;
 if(poly.count>=3u){
  var lo=vec2f(f32(p.width),f32(p.height));var hi=vec2f(0.0);
  for(var k=0u;k<poly.count;k++){let q=position(poly.v[k])+site.xy;lo=min(lo,q);hi=max(hi,q);}
  let start=vec2u(max(floor(lo)-1.0,vec2f(0.0)));
  let end=vec2u(min(ceil(hi),vec2f(f32(p.width-1u),f32(p.height-1u))));
  if((end.x-start.x+1u)*(end.y-start.y+1u)<=64u){
   uniform=true;rho=density[start.y*p.width+start.x];
   for(var y=start.y;y<=end.y;y++){for(var x=start.x;x<=end.x;x++){if(density[y*p.width+x]!=rho){uniform=false;break;}}if(!uniform){break;}}
  }
 }
 var result=vec4f(0.0);
 if(poly.count>=3u){
  for(var k=0u;k<poly.count;k++){
   let b=poly.v[k];let a=poly.v[(k+poly.count-1u)%poly.count];
   if(uniform){
    let cross=position(a).x*position(b).y-position(b).x*position(a).y;
    result+=rho*vec4f(cross*0.5,(position(a)+position(b))*cross/6.0,(dot(position(a),position(a))+dot(position(a),position(b))+dot(position(b),position(b)))*cross/12.0);
    if(b.neighbor!=NONE){
     edges[i*${neighbors}u+edgeCount]=vec2f(f32(b.neighbor),rho*distance(position(a),position(b))/(2.0*distance(site.xy,sites[b.neighbor].xy)));
     edgeCount++;
    }
   }else{
${sampledEdge(neighbors)}   }
  }
 }
 // Distinguish an empty geometric cell from a full viewport cell with no
 // neighbors. Both can have zero mass, depending on the current image.
 if(edgeCount<${neighbors}u){edges[i*${neighbors}u+edgeCount]=vec2f(-1.0,select(0.0,-1.0,poly.count<3u));}
 moments[i]=result;
}
// Fixed-work regularized dual correction with race-free ping-pong vectors.
@compute @workgroup_size(64) fn streamInit(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=p.count){return;}work[i]=0.0;work[p.count+i]=0.0;
 var diagonal=0.0;for(var k=0u;k<${neighbors}u;k++){let e=edges[${neighbors}u*i+k];if(e.x<0.0){break;}diagonal+=e.y;}
 work[2u*p.count+i]=diagonal;
}
// Causal proximal unbalanced quantization. The quadratic capacity penalty
// kappa/(2m) * (M_i-m)^2 has dual regularizer m/(2kappa) * w_i^2.
// p.ridge=m/kappa, p.step is the temporal proximal coefficient.
fn timeSolve(i:u32,src:u32,dst:u32){
 if(i>=p.count){return;}var sum=0.0;
 for(var k=0u;k<${neighbors}u;k++){let e=edges[${neighbors}u*i+k];if(e.x<0.0){break;}{sum+=e.y*work[src+u32(e.x)];}}
 let residual=p.targetMass-moments[i].x-p.ridge*sites[i].z;
 work[dst+i]=mix(work[src+i],(residual+sum)/max(work[2u*p.count+i]+p.ridge,1e-8),0.7);
}
@compute @workgroup_size(64) fn timeA(@builtin(global_invocation_id) id:vec3u){timeSolve(id.x,0u,p.count);}
@compute @workgroup_size(64) fn timeB(@builtin(global_invocation_id) id:vec3u){timeSolve(id.x,p.count,0u);}
@compute @workgroup_size(64) fn timePropose(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=p.count){return;}let s=sites[i];let m=moments[i];
 let anchor=vec2f(work[4u*p.count+i],work[5u*p.count+i]);
 let temporal=p.step*p.targetMass;
 var delta=0.8*(m.yz+temporal*(anchor-s.xy))/max(m.x+temporal,1e-8);
 let average=p.targetMass*f32(p.count)/f32(p.width*p.height);
 let spacing=sqrt(p.targetMass/max(sample(s.xy),average*0.1));
 delta*=min(1.0,0.45*spacing/max(length(delta),1e-8));
 // Conservative separating planes: each endpoint can consume at most half
 // the available gap. This also limits deformation during a partial solve.
 for(var k=0u;k<${neighbors}u;k++){let e=edges[${neighbors}u*i+k];if(e.x<0.0){break;}let j=u32(e.x);
  let d=sites[j].xy-s.xy;let distance=length(d);if(distance<1e-8){continue;}
  let radius=0.45*sqrt(p.targetMass/max(max(sample(s.xy),sample(sites[j].xy)),average*0.1));
  let toward=dot(delta,d)/distance;let available=max(0.0,(distance-radius)*0.5);
  if(toward>available){delta*=available/toward;}
 }
 work[3u*p.count+i]=delta.x;work[6u*p.count+i]=delta.y;
}
@compute @workgroup_size(64) fn timeCommit(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=p.count){return;}let s=sites[i];let delta=vec2f(work[3u*p.count+i],work[6u*p.count+i]);
 let area=f32(p.width*p.height)/f32(p.count);
 sites[i]=vec4f(clamp(s.xy+delta,vec2f(0.0001),vec2f(f32(p.width),f32(p.height))-0.0001),s.z+clamp(0.7*work[i],-area,area),s.w);
}
`;
  code += linearSolve(neighbors);
  for (const span of levels)
    code += `
@compute @workgroup_size(64) fn densityUp${span}(@builtin(global_invocation_id) id:vec3u){densityUp(id.x,${span}u);}`;
  code += '\nstruct IntegratedEdge { moments:vec4f, line:f32 }\n' + boundaryIntegral(true);
  return code;
}
