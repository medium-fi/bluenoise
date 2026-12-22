// Pixel crossings split each edge into segments with cubic flux.
// The value and curvature at the midpoint integrate each segment exactly.
const midpoint = /* wgsl */ `
  let midpoint=a+mid*d;let value=flux(midpoint,origin);let rho=sample(midpoint);let relative=midpoint-origin;
  let curvature=vec4f(0.0,rho*d.x*d.x,2.0*rho*d.x*d.y,
    2.0*rho*relative.x*d.x*d.x+2.0*d.y*d.y*value.x+4.0*rho*relative.y*d.x*d.y);
  sum+=d.y*(end-t)*(value+(half*half/6.0)*curvature);`;
const faceDensity = /* wgsl */ `
  let ex=select(0.0,1e-4,abs(d.x)<1e-8&&abs(midpoint.x-round(midpoint.x))<1e-5);
  var faceDensity=rho;if(ex>0.0){faceDensity=0.5*(sample(midpoint-vec2f(ex,0.0))+sample(midpoint+vec2f(ex,0.0)));}
  line+=(end-t)*faceDensity;`;

export function boundaryIntegral(fused = false) {
  const integrand = fused ? midpoint + faceDensity : midpoint;
  const horizontal = fused
    ? 'if(abs(d.y)<1e-8){return IntegratedEdge(boundaryIntegral(a,b,origin),lineIntegral(a,b));}'
    : 'if(abs(d.y)<1e-10){return vec4f(0.0);}';
  return /* wgsl */ `fn ${fused ? 'boundaryAndLine' : 'boundaryIntegral'}(a:vec2f,b:vec2f,origin:vec2f)->${fused ? 'IntegratedEdge' : 'vec4f'}{
 let d=b-a;${horizontal}var t=0.0;var sum=vec4f(0.0);${fused ? 'var line=0.0;' : ''}
 for(var k=0u;k<p.width+p.height+4u;k++){
  if(t>=1.0){break;}let q=a+t*d;var end=1.0;
  if(abs(d.x)>1e-8){let boundary=select(ceil(q.x-1e-4)-1.0,floor(q.x+1e-4)+1.0,d.x>0.0);end=min(end,t+(boundary-q.x)/d.x);}
  let boundary=select(ceil(q.y-1e-4)-1.0,floor(q.y+1e-4)+1.0,d.y>0.0);end=min(end,t+(boundary-q.y)/d.y);
  end=clamp(end,t+1e-7,1.0);let mid=(t+end)*0.5;let half=(end-t)*0.5;
  ${integrand}t=end;
 }
 return ${fused ? 'IntegratedEdge(sum,select(0.0,length(d)*line,length(d)>=1e-7))' : 'sum'};
}
`;
}

export function lineIntegral() {
  return /* wgsl */ `fn lineIntegral(a:vec2f,b:vec2f)->f32{
 let d=b-a;let length=length(d);if(length<1e-7){return 0.0;}
 var t=0.0;var sum=0.0;
 // Split exactly at pixel-grid crossings. Guard against roundoff at a crossing.
 for(var k=0u;k<p.width+p.height+4u;k++){
  if(t>=1.0){break;}
  let q=a+t*d;var end=1.0;
  if(abs(d.x)>1e-8){let boundary=select(ceil(q.x-1e-4)-1.0,floor(q.x+1e-4)+1.0,d.x>0.0);end=min(end,t+(boundary-q.x)/d.x);}
  if(abs(d.y)>1e-8){let boundary=select(ceil(q.y-1e-4)-1.0,floor(q.y+1e-4)+1.0,d.y>0.0);end=min(end,t+(boundary-q.y)/d.y);}
  end=clamp(end,t+1e-7,1.0);let mid=a+0.5*(t+end)*d;
  let ex=select(0.0,1e-4,abs(d.x)<1e-8&&abs(mid.x-round(mid.x))<1e-5);
  let ey=select(0.0,1e-4,abs(d.y)<1e-8&&abs(mid.y-round(mid.y))<1e-5);
  sum+=(end-t)*0.5*(sample(mid-vec2f(ex,ey))+sample(mid+vec2f(ex,ey)));t=end;
 }
 return length*sum;
}
`;
}

export function sampledEdge(neighbors) {
  return /* wgsl */ `    if(b.neighbor!=NONE){let d=distance(site.xy,sites[b.neighbor].xy);let value=boundaryAndLine(position(a)+site.xy,position(b)+site.xy,site.xy);edges[i*${neighbors}u+edgeCount]=vec2f(f32(b.neighbor),value.line/(2.0*d));edgeCount++;result+=value.moments;}
    else{result+=boundaryIntegral(position(a)+site.xy,position(b)+site.xy,site.xy);}
`;
}
