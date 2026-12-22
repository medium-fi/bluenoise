export function linearSolve(neighbors) {
  return /* wgsl */ `// PCG vectors: solution, residual, preconditioned residual, direction, A*p,
// diagonal, saved weight, spare. Reductions stay on the device.
// Soft-capacity dual. PCG solves the zero-mean subspace; callers restore the
// analytically solvable constant mode, mean(residual)/ridge, separately.
@compute @workgroup_size(64) fn initializeSoftCG(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=p.count){return;}var diagonal=0.0;
 for(var k=0u;k<${neighbors}u;k++){let e=edges[i*${neighbors}u+k];if(e.x<0.0){break;}diagonal+=e.y;}
 let r=p.targetMass-moments[i].x-p.ridge*sites[i].z;let z=r/max(diagonal+p.ridge,1e-8);
 work[i]=0.0;work[p.count+i]=r;work[2u*p.count+i]=z;work[3u*p.count+i]=z;work[5u*p.count+i]=diagonal;
 work[6u*p.count+i]=sites[i].z;if(i==0u){state[8]=0.0;}
}
// Additive spatial multilevel preconditioner. Each level contributes a
// positive block correction; the PCG operator and acceptance objective stay
// unchanged. Coarse diagonals estimate boundary energy from fine diagonals.
@compute @workgroup_size(64) fn coarseLeaf(@builtin(global_invocation_id) id:vec3u){
 let leaf=id.x;if(leaf>=p.side*p.side){return;}var i=atomicLoad(&tree[p.nodes+leaf]);var sums=vec3f(0.0);
 loop {if(i==NONE){break;}sums+=vec3f(work[p.count+i],work[5u*p.count+i],1.0);i=atomicLoad(&tree[p.nodes+p.side*p.side+i]);}
 let node=p.leafStart+leaf;let offset=8u*p.count;
 work[offset+node]=sums.x;work[offset+p.nodes+node]=sums.y;work[offset+2u*p.nodes+node]=sums.z;
}
fn coarseUp(i:u32,level:u32){
 if(i>=level*level){return;}let x=i%level;let y=i/level;let childLevel=2u*level;let start=(childLevel*childLevel-1u)/3u;var sums=vec3f(0.0);let offset=8u*p.count;
 for(var k=0u;k<4u;k++){let node=start+(2u*y+(k>>1u))*childLevel+2u*x+(k&1u);sums+=vec3f(work[offset+node],work[offset+p.nodes+node],work[offset+2u*p.nodes+node]);}
 let node=(level*level-1u)/3u+i;work[offset+node]=sums.x;work[offset+p.nodes+node]=sums.y;work[offset+2u*p.nodes+node]=sums.z;
}
@compute @workgroup_size(64) fn up2(@builtin(global_invocation_id) id:vec3u){coarseUp(id.x,2u);}
@compute @workgroup_size(64) fn up4(@builtin(global_invocation_id) id:vec3u){coarseUp(id.x,4u);}
@compute @workgroup_size(64) fn up8(@builtin(global_invocation_id) id:vec3u){coarseUp(id.x,8u);}
@compute @workgroup_size(64) fn up16(@builtin(global_invocation_id) id:vec3u){coarseUp(id.x,16u);}
@compute @workgroup_size(64) fn up32(@builtin(global_invocation_id) id:vec3u){coarseUp(id.x,32u);}
@compute @workgroup_size(64) fn up64(@builtin(global_invocation_id) id:vec3u){coarseUp(id.x,64u);}
@compute @workgroup_size(64) fn up128(@builtin(global_invocation_id) id:vec3u){coarseUp(id.x,128u);}
@compute @workgroup_size(64) fn precondition(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=p.count){return;}let site=sites[i];var level=p.side;
 var x=min(u32(max(0.0,site.x)*f32(level)/f32(p.width)),level-1u);var y=min(u32(max(0.0,site.y)*f32(level)/f32(p.height)),level-1u);
 var z=work[p.count+i]/max(work[5u*p.count+i]+p.ridge,1e-8);let offset=8u*p.count;
 loop {if(level<=1u){break;}let node=(level*level-1u)/3u+y*level+x;let n=work[offset+2u*p.nodes+node];let diagonal=work[offset+p.nodes+node];
  if(n>1.0&&diagonal>1e-8){z+=work[offset+node]*sqrt(n)/(diagonal+p.ridge*n);}
  level/=2u;x/=2u;y/=2u;
 }
 work[2u*p.count+i]=z;
}
@compute @workgroup_size(64) fn multiply(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=p.count){return;}let v=work[3u*p.count+i];var result=p.ridge*v;
 for(var k=0u;k<${neighbors}u;k++){let e=edges[i*${neighbors}u+k];if(e.x<0.0){break;}{result+=e.y*(v-work[3u*p.count+u32(e.x)]);}}
 work[4u*p.count+i]=result;
}
var<workgroup> reduction:array<vec4f,64>;
@compute @workgroup_size(64) fn reduceCG(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) lid:vec3u,@builtin(workgroup_id) group:vec3u){
 let i=id.x;var value=vec4f(0.0);
 if(i<p.count){let r=work[p.count+i];value=vec4f(r*work[2u*p.count+i],work[3u*p.count+i]*work[4u*p.count+i],r*r,work[3u*p.count+i]);}
 reduction[lid.x]=value;workgroupBarrier();
 for(var stride=32u;stride>0u;stride/=2u){if(lid.x<stride){reduction[lid.x]+=reduction[lid.x+stride];}workgroupBarrier();}
 if(lid.x==0u){partials[group.x]=reduction[0];}
}
@compute @workgroup_size(1) fn finishCG(){
 var sum=vec4f(0.0);for(var i=0u;i<p.groups;i++){sum+=partials[i];}
 state[0]=sum.x;state[1]=sum.y;state[2]=sum.z;state[6]=sum.w/f32(p.count);
 if(state[8]==0.0){state[8]=max(sum.z,1e-30);}
}
@compute @workgroup_size(64) fn advanceCG(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=p.count){return;}let alpha=select(0.0,state[0]/max(state[1],1e-30),state[1]>1e-25&&state[2]>max(1e-18,state[8]*p.linearTolerance2));
 work[i]+=alpha*work[3u*p.count+i];work[p.count+i]-=alpha*work[4u*p.count+i];
 work[2u*p.count+i]=work[p.count+i]/max(work[5u*p.count+i]+p.ridge,1e-8);
}
@compute @workgroup_size(64) fn reduceNext(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) lid:vec3u,@builtin(workgroup_id) group:vec3u){
 let i=id.x;var value=vec4f(0.0);if(i<p.count){value=vec4f(work[p.count+i]*work[2u*p.count+i],work[p.count+i],work[2u*p.count+i],work[i]);}
 reduction[lid.x]=value;workgroupBarrier();for(var stride=32u;stride>0u;stride/=2u){if(lid.x<stride){reduction[lid.x]+=reduction[lid.x+stride];}workgroupBarrier();}
 if(lid.x==0u){partials[group.x]=reduction[0];}
}
@compute @workgroup_size(1) fn finishNext(){
 var sum=vec4f(0.0);for(var i=0u;i<p.groups;i++){sum+=partials[i];}
 state[3]=max(0.0,sum.x-sum.y*sum.z/f32(p.count))/max(state[0],1e-30);
 state[4]=sum.y/f32(p.count);state[5]=sum.z/f32(p.count);state[7]=sum.w/f32(p.count);
}
@compute @workgroup_size(64) fn centerInitial(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i<p.count){work[p.count+i]-=state[4];work[2u*p.count+i]-=state[5];work[3u*p.count+i]=work[2u*p.count+i];}
}
@compute @workgroup_size(64) fn directionCG(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i<p.count){work[p.count+i]-=state[4];work[2u*p.count+i]-=state[5];work[i]-=state[7];work[3u*p.count+i]=work[2u*p.count+i]+state[3]*(work[3u*p.count+i]-state[6]);}
}
`;
}
