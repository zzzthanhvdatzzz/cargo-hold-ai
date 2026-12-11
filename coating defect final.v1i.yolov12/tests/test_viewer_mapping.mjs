import assert from 'node:assert/strict';
import {surfacePoint,faceFrame,fitDistance,validMarker,cutawayVisible,faceNames} from '../CargoHold_AI_Project/code/hold3d/mapping.mjs';
const d={length:20,width:10,height:8},sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
assert.deepEqual(surfacePoint('floor',0,0,d),[-5,0,10]);
assert.deepEqual(surfacePoint('fore',1,1,d),[5,8,-10]);
assert.deepEqual(surfacePoint('aft',1,1,d),[-5,8,10]);
assert.deepEqual(surfacePoint('port',1,1,d),[-5,8,-10]);
assert.deepEqual(surfacePoint('starboard',1,1,d),[5,8,10]);
for(const face of Object.keys(faceNames)){
 const f=faceFrame(face,d),p=surfacePoint(face,.5,.5,d),du=sub(surfacePoint(face,.6,.5,d),p),dv=sub(surfacePoint(face,.5,.6,d),p),right=cross(f.up,f.normal);
 assert(dot(du,right)>0,face+' screen u increases right');assert(dot(dv,f.up)>0,face+' screen v increases up');assert(Math.abs(dot(du,f.normal))<1e-10);assert(Math.abs(dot(dv,f.normal))<1e-10);
 for(const aspect of [.25,.75,1,2.5]){const dist=fitDistance(f.width,f.height,aspect);const half=dist*Math.tan(36*Math.PI/360);assert(half>=f.height/2);assert(half*aspect>=f.width/2);}
}
const direction=[1,1,1].map(x=>x/Math.sqrt(3));assert(cutawayVisible('fore',direction,d));assert(cutawayVisible('port',direction,d));assert(cutawayVisible('floor',direction,d));assert(!cutawayVisible('aft',direction,d));assert(!cutawayVisible('starboard',direction,d));
assert(validMarker({id:'a',face:'floor',u:0,v:1}));for(const m of [{id:'a',face:'roof',u:0,v:0},{id:'a',face:'floor',u:NaN,v:0},{id:'a',face:'floor',u:1.01,v:0},{id:'a',face:'floor',u:'0',v:0}])assert(!validMarker(m));
console.log('PASS: five UV screen bases, dimensions, camera fit, cutaway, invalid marker guards');
