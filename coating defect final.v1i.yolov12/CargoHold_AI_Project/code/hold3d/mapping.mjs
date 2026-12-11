// Inward face normals; u points screen-right and v screen-up from inside.
export const faceNames={floor:'Đáy hầm',fore:'Vách trước',aft:'Vách sau',port:'Vách trái',starboard:'Vách phải'};
export function surfacePoint(face,u,v,{length:L,width:W,height:H}){
  switch(face){
    case 'floor':return [(u-.5)*W,0,(.5-v)*L];
    case 'fore':return [(u-.5)*W,v*H,-L/2];
    case 'aft':return [(.5-u)*W,v*H,L/2];
    case 'port':return [-W/2,v*H,(.5-u)*L];
    case 'starboard':return [W/2,v*H,(u-.5)*L];
    default:return null;
  }
}
export function faceFrame(face,d){
  return {center:surfacePoint(face,.5,.5,d),normal:({floor:[0,1,0],fore:[0,0,1],aft:[0,0,-1],port:[1,0,0],starboard:[-1,0,0]})[face],up:face==='floor'?[0,0,-1]:[0,1,0],width:['floor','fore','aft'].includes(face)?d.width:d.length,height:face==='floor'?d.length:d.height};
}
export function fitDistance(width,height,aspect,fov=36){
  const tangent=Math.tan(fov*Math.PI/360);
  return Math.max(height/(2*tangent),width/(2*tangent*aspect))*1.1;
}
export function validMarker(m){return Boolean(m&&(typeof m.id==='string'||typeof m.id==='number')&&Object.hasOwn(faceNames,m.face)&&Number.isFinite(m.u)&&Number.isFinite(m.v)&&m.u>=0&&m.u<=1&&m.v>=0&&m.v<=1);}
export function cutawayVisible(face,direction,d){const n=faceFrame(face,d).normal;return face==='floor'||n.reduce((s,x,i)=>s+x*direction[i],0)>-.22;}
