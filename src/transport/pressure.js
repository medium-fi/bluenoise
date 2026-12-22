// A linearized unbalanced transport step. With r the midpoint density,
// find the minimum of integral r (|v|² + L² s²) subject to
// new - old = -div(r v) + r s. The multiplier u solves
// -div(r grad u) + r u / L² = new - old. Use v = grad u.
// When total ink changes rapidly, vary the source cost L² smoothly
// across the page. The transport term keeps its full spatial coupling.
// Units throughout the pyramid are pixels, including on the coarse grids.
export function grids(width, height) {
  const levels = [];
  let w = width / 4,
    h = height / 4,
    stride = 4,
    offset = 0;
  for (;;) {
    levels.push({ w, h, stride, offset });
    if (Math.min(w, h) <= 5 || stride >= 128) break;
    offset += w * h;
    w = Math.ceil(w / 2);
    h = Math.ceil(h / 2);
    stride *= 2;
  }
  return levels;
}
const shader = /* wgsl */ `
struct Level {
 size:vec2u, base:u32, cell:f32, parent:vec2u, next:u32, width:u32
}
@group(0) @binding(0) var<uniform> p: Level;
@group(0) @binding(1) var<storage,read> before:array<f32>;
@group(0) @binding(2) var<storage,read> after:array<f32>;
@group(0) @binding(3) var<storage,read_write> field:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> a:array<f32>;
@group(0) @binding(5) var<storage,read_write> b:array<f32>;
@group(0) @binding(6) var<storage,read_write> flow:array<vec2f>;
struct Input { data:vec4f, smoothing:f32, rigid:f32, gain:f32, flags:u32, feedback:f32, persistence:f32 }
@group(0) @binding(7) var<uniform> config:Input;
@group(0) @binding(8) var<storage,read_write> memory:array<f32>;

@group(0) @binding(9) var<storage,read> residual:array<i32>;
// Both site mass and target ink are projected with the same tent basis.
// The latest error is stored in units of 1/4096 dot per 8x8 cell.
fn discrepancy(c:vec2i)->f32 {
 let size=p.size/2u;
 let a=vec2u(clamp(c,vec2i(0),vec2i(size)-1));
 return f32(residual[515u+a.y*size.x+a.x])/4096.;
}
fn empirical(x:vec2f)->f32 {
 let q=x/8.-.5;let i=vec2i(floor(q));let t=fract(q);
 return mix(mix(discrepancy(i),discrepancy(i+vec2i(1,0)),t.x),
  mix(discrepancy(i+vec2i(0,1)),discrepancy(i+vec2i(1,1)),t.x),t.y);
}
fn at(c:vec2i)->u32 {
 let v=vec2u(clamp(c,vec2i(0),vec2i(p.size)-1));
 return p.base+v.x+v.y*p.size.x;
}
fn coarse(c:vec2i)->u32 {
 let v=vec2u(clamp(c,vec2i(0),vec2i(p.parent)-1));
 return p.next+v.x+v.y*p.parent.x;
}
@compute @workgroup_size(8,8) fn density(@builtin(global_invocation_id) id:vec3u){
 if(any(id.xy>=p.size)){return;}
 let ink=config.data;
 var sum=vec2f(0.);
 for(var y=0u;y<4u;y++){for(var x=0u;x<4u;x++){
  let k=(4u*id.y+y)*p.width+4u*id.x+x;
  let pos=vec2i(4u*id.xy+vec2u(x,y))-vec2i(round(ink.zw));
  let src=vec2u(clamp(pos,vec2i(0),vec2i(p.size)*4-1));
  let previous=select(1.,before[src.x+p.width*src.y],all(vec2i(src)==pos));
  let old=select(previous,after[k],config.rigid>0.);
  sum+=clamp((1.-vec2f(old,after[k]))*ink.xy,vec2f(0.),vec2f(1.));
 }}
 sum/=16.;
 let i=at(vec2i(id.xy));
 // Filter the temporal derivative alone. Accumulate unapplied differences
 // so gradual tone changes still contribute. Always integrate raw ink.
 let carry=select(memory[i],0.,any(ink.zw!=vec2f(0.)) || config.flags!=0u);
 let change=select(sum.y-sum.x+carry,0.,(config.flags&1u)!=0u);
 // The previous unspent increment is a first order temporal regularizer
 // on the forcing. Strong discontinuities can spend it more quickly.
 let gain=mix(.06,.89,smoothstep(.032,.115,abs(change)));

 let drive=mix(1.,gain,config.smoothing)*change;
 memory[i]=change-drive;
 let mean=select(.5*(sum.x+sum.y),sum.y,(config.flags&1u)!=0u);
 // Discount the part of the mismatch already deferred in memory.
 let error=empirical(4.*vec2f(id.xy)+2.-ink.zw)*config.gain;
 // Store the activity separately from the pressure forcing. It must
 // ignore feedback from imperfect placements in otherwise quiet regions.
 let mob=max(.035,mean);
 let local=smoothstep(.012,.18,abs(drive));
 field[i]=vec4f(mob,drive+error-config.feedback*carry,local,sum.y-sum.x);
 if(i==0u){flow[p.size.x*p.size.y]=ink.zw;}
}
// Restrict both the material and the signed change. Partial cells at the
// image boundary are normalized by their actual number of children.
@compute @workgroup_size(8,8) fn reduce(@builtin(global_invocation_id) id:vec3u){
 if(any(id.xy>=p.parent)){return;}
 var v=vec4f(0.);var n=0.;
 for(var y=0;y<2;y++){for(var x=0;x<2;x++){
   let c=2*vec2i(id.xy)+vec2i(x,y);
   if(all(c<vec2i(p.size))){v+=field[at(c)];n+=1.;}
 }}
 // Sum the raw change without averaging to include partial edge cells.
 field[coarse(vec2i(id.xy))]=vec4f(v.xyz/n,v.w);
}
// Keep the response after the velocity grid and the frame shift.
// The second coefficient measures how fast the existing ink is thinning.
fn response()->vec2f {return flow[arrayLength(&memory)+1u];}
// A single invocation on the coarsest grid. One memory entry per
// finest cell gives the denominator even for a partial last parent.
@compute @workgroup_size(1) fn balance(){
 var net=0.;var activity=0.;var material=0.;
 for(var j=0u;j<p.size.x*p.size.y;j++){
   let t=field[p.base+j];
   net+=t.w;activity+=t.z;material+=t.x;
 }
 let n=f32(p.size.x*p.size.y);
 let change=net/f32(arrayLength(&memory));
 let support=activity/n;
 // Fractional loss relative to regularized midpoint ink. A change
 // near 1% of the sheet means more on a light print than on a dark one.
 let loss=-change/(material/n);
 let moving=smoothstep(.00065,.003,abs(change))*smoothstep(.0015,.007,support);
 let skip=any(config.data.zw!=vec2f(0.)) || (config.flags&1u)!=0u;
 let thinning=moving*smoothstep(.015,.035,loss);
 flow[arrayLength(&memory)+1u]=select(vec2f(moving,thinning),vec2f(0.),skip);
}
// Inverse source cost relative to an ordinary balanced frame. Retain a
// positive floor so an isolated change never disables sources elsewhere.
fn mobility(activity:f32)->f32 {
 // A fast retreat exposes pale paper. Cap the peak removal rate so
 // the pressure field carries more ink inward across the receding rim.
 let weight=response();
 let rate=.06+4.*activity;
 return mix(1.,rate,weight.x)-weight.y*max(0.,rate-.60);
}
@compute @workgroup_size(8,8) fn prolong(@builtin(global_invocation_id) id:vec3u){
 if(any(id.xy>=p.size)){return;}
 let r=vec2f(id.xy)*.5-.25;let c=vec2i(floor(r));let t=fract(r);
 // Interpolate activity from the 64 px grid. A pointwise estimate
 // would stack the new dots directly on the expanding silhouette.
 if(p.cell<64.){
   let z=mix(mix(field[coarse(c)].z,field[coarse(c+vec2i(1,0))].z,t.x),
   mix(field[coarse(c+vec2i(0,1))].z,field[coarse(c+vec2i(1,1))].z,t.x),t.y);
   field[at(vec2i(id.xy))].z=z;
 }
 a[at(vec2i(id.xy))]+=mix(mix(a[coarse(c)],a[coarse(c+vec2i(1,0))],t.x),
   mix(a[coarse(c+vec2i(0,1))],a[coarse(c+vec2i(1,1))],t.x),t.y);
}
// Symmetric face mobility. Clamped neighbors impose zero normal flux.
fn relax(id:vec2u,reverse:bool,residual:bool){
 if(any(id>=p.size)){return;}
 let c=vec2i(id);
 let k=at(c);let m=field[k];
 let l=at(c-vec2i(1,0));let r=at(c+vec2i(1,0));
 let u=at(c-vec2i(0,1));let d=at(c+vec2i(0,1));
 let n=vec4f(field[l].x,field[r].x,field[u].x,field[d].x);
 let weight=2.*m.x*n/(m.x+n);
 var v:vec4f;var old:f32;
 if(reverse){v=vec4f(b[l],b[r],b[u],b[d]);old=b[k];}
 else{v=vec4f(a[l],a[r],a[u],a[d]);old=a[k];}
 let area=p.cell*p.cell;
 let diag=dot(weight,vec4f(1.))+area*m.x*mobility(m.z)/(112.*112.);
 let rhs=area*m.y+dot(weight,v);
 if(residual){b[k]=(rhs-diag*old)/area;return;}
 let solve=rhs/diag;
 let next=mix(old,solve,.8);
 if(reverse){a[k]=next;}else{b[k]=next;}
}
@compute @workgroup_size(8,8) fn forward(@builtin(global_invocation_id) id:vec3u){relax(id.xy,false,false);}
@compute @workgroup_size(8,8) fn backward(@builtin(global_invocation_id) id:vec3u){relax(id.xy,true,false);}
@compute @workgroup_size(8,8) fn defect(@builtin(global_invocation_id) id:vec3u){relax(id.xy,false,true);}
@compute @workgroup_size(8,8) fn restrictDefect(@builtin(global_invocation_id) id:vec3u){
 if(any(id.xy>=p.parent)){return;}
 var v=0.;var n=0.;
 for(var y=0;y<2;y++){for(var x=0;x<2;x++){
   let c=2*vec2i(id.xy)+vec2i(x,y);
   if(all(c<vec2i(p.size))){v+=b[at(c)];n+=1.;}
 }}
 let j=coarse(vec2i(id.xy));
 field[j].y=v/n;a[j]=0.;
}
fn face(k:u32,j:u32)->f32{
 return (a[j]-a[k])*2.*field[j].x/(field[k].x+field[j].x);
}
@compute @workgroup_size(8,8) fn gradient(@builtin(global_invocation_id) id:vec3u){
 if(any(id.xy>=p.size)){return;}
 let c=vec2i(id.xy);let k=at(c);
 let v=vec2f(face(k,at(c+vec2i(1,0)))-face(k,at(c-vec2i(1,0))),
             face(k,at(c+vec2i(0,1)))-face(k,at(c-vec2i(0,1))))/(2.*p.cell);
 // Penalize acceleration of the pressure field during continuous motion.
 // Drop velocity history across holds, refinement and coordinate changes.
 // A quickly receding edge needs the current velocity immediately.
 // Keep the existing damping for smaller displacements.
 let persistence=config.persistence*(1.-.65*response().y*smoothstep(1.5,6.,length(v)));
 // Average small velocity fluctuations on noisy input. Shed the extra
 // history when the velocity changes sharply, including at a stop.
 let change=length(v-flow[k]);
 let quiet=1.-smoothstep(.04,.34,change);
 let history=mix(persistence,1.,.45*smoothstep(0.,.55,config.smoothing)*quiet);
 let fraction=select(history,0.,config.flags!=0u||any(config.data.zw!=vec2f(0.)));
 flow[k]=mix(v*min(1.,24./max(.00001,length(v))),flow[k],fraction);
 // One entry per 8 x 8 population tile follows the velocity grid and
 // the frame shift. Store the fractional source and the local activity.
 let base=p.size.x*p.size.y;
 // Relative temporal slope of the raw density. One value per
 // velocity sample follows the tile hints, for substep tracing.
 let slope=clamp(field[k].w/field[k].x,-1.8,1.8);
 flow[base+2u+base/4u+k]=vec2f(slope,0.);
 if(all(id.xy%2u==vec2u(0))){
   let tile=(id.y/2u)*(p.size.x/2u)+id.x/2u;
   let q=k+p.size.x;
   let activity=.25*(field[k].z+field[k+1u].z+field[q].z+field[q+1u].z);
   let source=.25*(a[k]+a[k+1u]+a[q]+a[q+1u])*mobility(activity)/(112.*112.);
   flow[base+2u+tile]=vec2f(source,activity);
 }
}
`;

// The same grain estimate controls both pressure and local corrections.
export function grainLevel(noise) {
  const t = Math.min(1, Math.max(0, noise / 0.1));
  return t * t * (3 - 2 * t);
}

// The three coefficients describe the same global solve. Leave clean
// motion responsive. Smooth velocity during noisy movement, then reduce
// its persistence and the strength of late corrections as motion ends.
export function response(noise) {
  // The noise estimate approaches 0.1 during a noisy pan and 1 at rest.
  const grain = grainLevel(noise);
  return {
    smoothing: Math.max(noise, 0.62 * grain),
    feedback: 0.36 + grain * (0.17 - 0.145 * noise - 0.36),
    persistence: 0.2 + grain * (0.59 - 0.56 * noise - 0.2),
  };
}

export async function pressure(d, w, h, before, after, buf, tally, count) {
  const levels = grids(w, h);
  const total = levels.reduce((n, l) => n + l.w * l.h, 0);
  // The grid samples, two frame entries and tile hints share a binding.
  const samples = levels[0].w * levels[0].h;
  const field = buf(total * 16),
    a = buf(total * 4),
    b = buf(total * 4),
    flow = buf(8 * (2 * samples + 2 + samples / 4)),
    memory = buf(4 * samples);
  const uniform = (n) => buf(n, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const ink = uniform(48),
    stillInk = uniform(48);
  const module = d.createShaderModule({ code: shader });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw Error(errors.map((m) => m.lineNum + ' ' + m.message).join('\n'));
  const layout = d.createBindGroupLayout({
    entries: [
      'uniform',
      'read-only-storage',
      'read-only-storage',
      'storage',
      'storage',
      'storage',
      'storage',
      'uniform',
      'storage',
      'read-only-storage',
    ].map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
  });
  const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [layout] });
  const [density, reduce, prolong, forward, backward, gradient, defect, restrictDefect, balance] =
    await Promise.all(
      [
        'density',
        'reduce',
        'prolong',
        'forward',
        'backward',
        'gradient',
        'defect',
        'restrictDefect',
        'balance',
      ].map((entryPoint) =>
        d.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } })
      )
    );
  const bind = (ink) =>
    levels.map(({ w: width, h: height, stride, offset }, i) => {
      const up = levels[i + 1] ?? levels[i];
      const args = uniform(32);
      const params = new Uint32Array([width, height, offset, 0, up.w, up.h, up.offset, w]);
      new Float32Array(params.buffer)[3] = stride;
      d.queue.writeBuffer(args, 0, params);
      return d.createBindGroup({
        layout,
        entries: [args, before, after, field, a, b, flow, ink, memory, tally].map(
          (buffer, binding) => ({ binding, resource: { buffer } })
        ),
      });
    });
  const live = bind(ink),
    held = bind(stillInk);
  return {
    flow,
    encode(
      encoder,
      oldInk,
      newInk,
      x = 0,
      y = 0,
      noise = 0,
      rigid = 0,
      refine = false,
      rested = false
    ) {
      const groups = refine ? held : live;
      // Convert tent mass in dots to density. Correct more aggressively
      // during a held solve. Preserve exact translations in the live step.
      const { smoothing, feedback, persistence } = response(noise);
      const correction = refine ? 0.58 : rigid ? 0 : feedback;
      const gain = (correction * w * h) / (count * 64);
      const data = new Float32Array([
        oldInk,
        newInk,
        x,
        y,
        smoothing,
        rigid,
        gain,
        0,
        correction,
        persistence,
        0,
        0,
      ]);
      new Uint32Array(data.buffer)[7] = refine ? 1 : rested ? 2 : 0;
      d.queue.writeBuffer(refine ? stillInk : ink, 0, data);
      const top = levels.length - 1;
      encoder.clearBuffer(a);
      const pass = encoder.beginComputePass();
      function run(p, i) {
        pass.setPipeline(p);
        pass.dispatchWorkgroups(Math.ceil(levels[i].w / 8), Math.ceil(levels[i].h / 8));
      }
      pass.setBindGroup(0, groups[0]);
      run(density, 0);
      for (let i = 0; i < top; i++) {
        pass.setBindGroup(0, groups[i]);
        run(reduce, i + 1);
      }
      pass.setBindGroup(0, groups[top]);
      pass.setPipeline(balance);
      pass.dispatchWorkgroups(1);
      for (let i = top; i >= 0; i--) {
        pass.setBindGroup(0, groups[i]);
        if (i < top) run(prolong, i);
        for (let k = 0; k < (i === top ? 12 : 4); k++) {
          run(forward, i);
          run(backward, i);
        }
      }
      // A residual V-cycle corrects the low-frequency error left after
      // interpolating a coarse solution across a steep change in density.
      for (let i = 0; i < top; i++) {
        pass.setBindGroup(0, groups[i]);
        if (i)
          for (let k = 0; k < 2; k++) {
            run(forward, i);
            run(backward, i);
          }
        run(defect, i);
        run(restrictDefect, i + 1);
      }
      for (let i = top; i >= 0; i--) {
        pass.setBindGroup(0, groups[i]);
        if (i < top) run(prolong, i);
        for (let k = 0; k < (i === top ? 10 : 2); k++) {
          run(forward, i);
          run(backward, i);
        }
      }
      run(gradient, 0);
      pass.end();
    },
  };
}
