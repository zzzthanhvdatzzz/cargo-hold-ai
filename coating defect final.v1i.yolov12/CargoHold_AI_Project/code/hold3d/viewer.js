import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

// Schematic rectangular envelope + data-driven 3D GLB ship viewer.
// Schematic envelope coordinates: x=starboard, y=up, z=aft; UV is screen-left->right,
// bottom->top from inside hold. Floor screen top points fore.
// Real ship GLB uses glTF Y-up: +X=bow, +Y=up, +Z=starboard, -Z=port.
import {faceNames,surfacePoint,faceFrame,fitDistance,validMarker,cutawayVisible} from './mapping.mjs';

const host=document.getElementById('scene');
const readonly=new URLSearchParams(location.search).get('readonly')==='1';
const scene=new THREE.Scene(); scene.background=new THREE.Color('#17283b');
const camera=new THREE.PerspectiveCamera(36,1,.01,2500);
const renderer=new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));
renderer.outputColorSpace=THREE.SRGBColorSpace;
renderer.toneMapping=THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure=1.22;
renderer.localClippingEnabled=true;
host.append(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);
controls.enableDamping=true; controls.minPolarAngle=0; controls.maxPolarAngle=Math.PI;
scene.add(new THREE.HemisphereLight(0xeaf5ff,0x6d7a8a,2.5));
const light=new THREE.DirectionalLight(0xffffff,2.1); light.position.set(60,90,70); scene.add(light);
const fillLight=new THREE.DirectionalLight(0xbad6f5,.65); fillLight.position.set(-70,40,-80); scene.add(fillLight);

let dimensions={length:24,width:17,height:10};
let holdInfo={}, vesselInfo={}, markers=[], activeFace=null, selectedMarker=null, currentView='overview';
const hold=new THREE.Group(), markerGroup=new THREE.Group(); scene.add(hold,markerGroup);
const faces=new Map(), details=new THREE.Group(); hold.add(details);
let grid=null;

// Real 3D GLB ship state (activated only when vesselInfo.model_id is non-empty)
const shipRootGroup=new THREE.Group(); shipRootGroup.visible=false; scene.add(shipRootGroup);
const sliceFrameGroup=new THREE.Group(); sliceFrameGroup.visible=false; scene.add(sliceFrameGroup);
const slicePlane=new THREE.Plane(new THREE.Vector3(-1,0,0),95);
const gltfLoader=new GLTFLoader();
const manifestCache=new Map();
let renderMode='box'; // 'box' | 'ship'
let currentModelId='', currentManifest=null, currentShipObj=null, currentShipCargo=false;
let activeHoldNode='', shipLoadToken=0;
let hatchMixer=null, hatchPlaying=false;
const hatchState=new Map(); // holdNode -> 0..1
const shipSurfaceMeshes=new Map(); // "Hold_03:floor" -> Mesh
const shipMaterials=[];
const shipCutUniforms={
  uCutawayOn:{value:0},
  uSliceX:{value:95},
  uSliceMax:{value:93.5},
  uCutZone:{value:new THREE.Vector4(-65.2,63.2,0.22,0.20)},
};
const MAX_HATCH_RAD=85*Math.PI/180;
const clock=new THREE.Clock();

function installShipCutShader(mat, allowCutaway) {
  if(mat.userData._shipCutPatched) return;
  mat.userData._shipCutPatched=true;
  mat.side=THREE.DoubleSide;
  mat.customProgramCacheKey=()=>allowCutaway?'ship-cut-1':'ship-cut-0';
  mat.onBeforeCompile=shader=>{
    shader.uniforms.uCutawayOn=shipCutUniforms.uCutawayOn;
    shader.uniforms.uSliceX=shipCutUniforms.uSliceX;
    shader.uniforms.uSliceMax=shipCutUniforms.uSliceMax;
    shader.uniforms.uCutZone=shipCutUniforms.uCutZone;
    shader.uniforms.uAllowCutaway={value:allowCutaway?1.0:0.0};
    shader.vertexShader=shader.vertexShader
      .replace('#include <common>','#include <common>\nvarying vec3 vShipWorldPos;')
      .replace('#include <worldpos_vertex>','#include <worldpos_vertex>\nvShipWorldPos=(modelMatrix*vec4(transformed,1.0)).xyz;');
    shader.fragmentShader=shader.fragmentShader
      .replace('#include <common>',`#include <common>
varying vec3 vShipWorldPos;
uniform float uCutawayOn;
uniform float uSliceX;
uniform float uSliceMax;
uniform vec4 uCutZone;
uniform float uAllowCutaway;`)
      .replace('#include <dithering_fragment>',`#include <dithering_fragment>
{
  bool nearCutEdge=false;
  if(vShipWorldPos.x>uSliceX) discard;
  if(uSliceX<uSliceMax && abs(vShipWorldPos.x-uSliceX)<0.28) nearCutEdge=true;
  if(uCutawayOn>0.5 && uAllowCutaway>0.5) {
    float x0=uCutZone.x, x1=uCutZone.y, y0=uCutZone.z, z0=uCutZone.w;
    if(vShipWorldPos.z>z0 && vShipWorldPos.x>x0 && vShipWorldPos.x<x1 && vShipWorldPos.y>y0) discard;
    if(vShipWorldPos.x>x0-0.3 && vShipWorldPos.x<x1+0.3 && vShipWorldPos.y>y0-0.22) {
      if((abs(vShipWorldPos.z-z0)<0.24 && vShipWorldPos.x>x0 && vShipWorldPos.x<x1 && vShipWorldPos.y>y0) ||
         (abs(vShipWorldPos.x-x0)<0.26 && vShipWorldPos.z>z0 && vShipWorldPos.y>y0) ||
         (abs(vShipWorldPos.x-x1)<0.26 && vShipWorldPos.z>z0 && vShipWorldPos.y>y0) ||
         (abs(vShipWorldPos.y-y0)<0.18 && vShipWorldPos.z>z0 && vShipWorldPos.x>x0 && vShipWorldPos.x<x1)) {
        nearCutEdge=true;
      }
    }
  }
  if(nearCutEdge) {
    gl_FragColor=vec4(1.0,0.28,0.04,1.0);
  }
}`);
  };
  mat.needsUpdate=true;
}

const normalFor=face=>new THREE.Vector3(...faceFrame(face,dimensions).normal);
const post=message=>{if(window.parent!==window)window.parent.postMessage(message,location.origin);};
const statusColor=status=>({open:0xf6b94d,treated:0x4dbbe8,confirmed_clean:0x4bd5a3}[status]||0xf6b94d);
const statusNames={open:'Cần kiểm tra',treated:'Đã xử lý, chờ kiểm tra',confirmed_clean:'Đã xác nhận sạch'};

function disposeGroup(group) {
  for(const child of [...group.children]) {
    child.traverse(object=>{
      object.geometry?.dispose();
      if(object.material){
        for(const material of Array.isArray(object.material)?object.material:[object.material]) material.dispose();
      }
    });
    group.remove(child);
  }
}

function buildSliceFrame(beam=30, height=38, yMin=-7) {
  disposeGroup(sliceFrameGroup);
  const hw=beam*0.56, yTop=yMin+height;
  const pts=[
    new THREE.Vector3(0,yMin,-hw), new THREE.Vector3(0,yMin,hw),
    new THREE.Vector3(0,yMin,hw),  new THREE.Vector3(0,yTop,hw),
    new THREE.Vector3(0,yTop,hw),  new THREE.Vector3(0,yTop,-hw),
    new THREE.Vector3(0,yTop,-hw), new THREE.Vector3(0,yMin,-hw),
  ];
  const geo=new THREE.BufferGeometry().setFromPoints(pts);
  const mat=new THREE.LineBasicMaterial({color:0xff4d14});
  sliceFrameGroup.add(new THREE.LineSegments(geo,mat));
}

function buildHold() {
  hold.remove(details); disposeGroup(details); disposeGroup(hold); hold.add(details); faces.clear();
  for(const face of Object.keys(faceNames)) {
    const corners=[[0,0],[1,0],[1,1],[0,1]].map(([u,v])=>new THREE.Vector3(...surfacePoint(face,u,v,dimensions)));
    const geometry=new THREE.BufferGeometry().setFromPoints([corners[0],corners[1],corners[2],corners[0],corners[2],corners[3]]); geometry.computeVertexNormals();
    const material=new THREE.MeshStandardMaterial({color:face==='floor'?0x9baeb8:0xc4cfd0,roughness:.8,side:THREE.DoubleSide});
    const panel=new THREE.Mesh(geometry,material); panel.userData.face=face;
    const edges=new THREE.LineSegments(new THREE.EdgesGeometry(geometry),new THREE.LineBasicMaterial({color:0x4d8297})); panel.add(edges);
    faces.set(face,panel); hold.add(panel);
    // Reference seams only: no invented structural ribs or surveyed dimensions.
    for(const fraction of [.25,.5,.75]) {
      const points=[surfacePoint(face,fraction,0,dimensions),surfacePoint(face,fraction,1,dimensions)].map(p=>new THREE.Vector3(...p).addScaledVector(normalFor(face),.002));
      const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),new THREE.LineBasicMaterial({color:0x648899,transparent:true,opacity:.4}));
      line.userData.face=face; details.add(line);
    }
  }
  if(grid){scene.remove(grid);grid.geometry.dispose();grid.material.dispose();}
  const span=Math.max(dimensions.length,dimensions.width)*2;
  grid=new THREE.GridHelper(span,20,0x496375,0x263e52);grid.position.y=-.02*dimensions.height;scene.add(grid);
  grid.visible=document.getElementById('grid').checked && renderMode==='box';
  details.visible=document.getElementById('details').checked;
  if(renderMode==='box') {
    const max=Math.max(...Object.values(dimensions));
    controls.minDistance=max*.015;controls.maxDistance=max*25;camera.far=max*100;camera.near=max*.0001;camera.updateProjectionMatrix();
  }
}

// Expected inward unit normal (pointing INTO the cargo hold) in glTF Y-up coordinates:
// +X=bow(fore), -X=stern(aft), +Y=up, +Z=starboard, -Z=port
const SHIP_INWARD_NORMAL={
  floor: new THREE.Vector3(0,1,0),
  fore: new THREE.Vector3(-1,0,0),
  aft: new THREE.Vector3(1,0,0),
  port: new THREE.Vector3(0,0,1),
  hopper_port: new THREE.Vector3(0,0.7,0.7).normalize(),
  topside_port: new THREE.Vector3(0,-0.45,0.89).normalize(),
  starboard: new THREE.Vector3(0,0,-1),
  hopper_starboard: new THREE.Vector3(0,0.7,-0.7).normalize(),
  topside_starboard: new THREE.Vector3(0,-0.45,-0.89).normalize(),
};

// Compute exact 3D world point & inward normal on an actual UV-unwrapped hold mesh (or array of multi-material primitive meshes) for (u,v) in [0,1]^2.
function uvSampleOnMesh(meshOrList, u, v, faceHint='') {
  const list=Array.isArray(meshOrList)?meshOrList:(meshOrList?[meshOrList]:[]);
  if(!list.length) return null;
  const a=new THREE.Vector3(), b=new THREE.Vector3(), c=new THREE.Vector3();
  const ab=new THREE.Vector3(), ac=new THREE.Vector3(), nrm=new THREE.Vector3();
  let best=null, bestDist=Infinity;

  for(const mesh of list) {
    const geom=mesh?.geometry;
    const uvAttr=geom?.attributes?.uv, posAttr=geom?.attributes?.position;
    if(!uvAttr||!posAttr) continue;
    mesh.updateMatrixWorld(true);
    const idx=geom.index;
    const triCount=idx ? idx.count/3 : posAttr.count/3;
    const nMat=new THREE.Matrix3().getNormalMatrix(mesh.matrixWorld);
    const expected=SHIP_INWARD_NORMAL[faceHint||mesh.userData?.face];

    for(let t=0;t<triCount;t++) {
      const i0=idx?idx.getX(t*3):t*3, i1=idx?idx.getX(t*3+1):t*3+1, i2=idx?idx.getX(t*3+2):t*3+2;
      const u0=uvAttr.getX(i0), v0=uvAttr.getY(i0);
      const u1=uvAttr.getX(i1), v1=uvAttr.getY(i1);
      const u2=uvAttr.getX(i2), v2=uvAttr.getY(i2);
      const det=(v1-v2)*(u0-u2)+(u2-u1)*(v0-v2);
      if(Math.abs(det)<1e-10) continue;
      const w0=((v1-v2)*(u-u2)+(u2-u1)*(v-v2))/det;
      const w1=((v2-v0)*(u-u2)+(u0-u2)*(v-v2))/det;
      const w2=1-w0-w1;
      const outside=Math.max(0,-w0,-w1,-w2);
      if(outside<bestDist) {
        bestDist=outside;
        const cw0=Math.max(0,w0), cw1=Math.max(0,w1), cw2=Math.max(0,w2);
        const sum=cw0+cw1+cw2||1;
        a.fromBufferAttribute(posAttr,i0); b.fromBufferAttribute(posAttr,i1); c.fromBufferAttribute(posAttr,i2);
        const pt=new THREE.Vector3().addScaledVector(a,cw0/sum).addScaledVector(b,cw1/sum).addScaledVector(c,cw2/sum).applyMatrix4(mesh.matrixWorld);
        ab.subVectors(b,a); ac.subVectors(c,a); nrm.crossVectors(ab,ac).applyMatrix3(nMat).normalize();
        if(expected && nrm.dot(expected)<0) nrm.negate();
        best={point:pt,normal:nrm.clone()};
        if(outside<=1e-4) return best;
      }
    }
  }
  return best;
}

function resolveHoldNodeForContext(manifest, hInfo) {
  const holds=manifest?.holds||[];
  if(!holds.length) return '';
  if(hInfo?.model_hold_node && holds.some(h=>h.node_name===hInfo.model_hold_node)) return hInfo.model_hold_node;
  const text=(hInfo?.name||'')+' '+(hInfo?.position||'');
  const m=text.match(/\b(\d+)\b/);
  if(m) {
    const num=Number(m[1]);
    const hit=holds.find(h=>h.hold_id===num);
    if(hit) return hit.node_name;
  }
  return holds[0].node_name;
}

function getShipSurfaceMesh(holdNode, face) {
  return shipSurfaceMeshes.get(`${holdNode}:${face}`)||null;
}

function markerWorldPoint(marker) {
  if(renderMode==='ship' && currentShipObj && activeHoldNode) {
    const mesh=getShipSurfaceMesh(activeHoldNode, marker.face);
    const sampled=mesh ? uvSampleOnMesh(mesh, marker.u, marker.v, marker.face) : null;
    if(sampled) return sampled;
  }
  return {
    point: new THREE.Vector3(...surfacePoint(marker.face, marker.u, marker.v, dimensions)),
    normal: normalFor(marker.face),
  };
}

function buildMarkers() {
  disposeGroup(markerGroup);
  const size=renderMode==='ship' ? 0.42 : Math.min(dimensions.width,dimensions.height,dimensions.length)*.026;
  for(const marker of markers) {
    const hit=markerWorldPoint(marker);
    const dot=new THREE.Mesh(new THREE.SphereGeometry(size,18,12),new THREE.MeshBasicMaterial({color:statusColor(marker.status),depthTest:true}));
    dot.position.copy(hit.point).addScaledVector(hit.normal,size*.7); dot.renderOrder=10;
    dot.userData.marker=marker;dot.userData.face=marker.face;markerGroup.add(dot);
  }
  updateVisibility(); renderMarkerList();
}

function renderMarkerList() {
  const list=document.getElementById('markerList'); if(!list)return; list.replaceChildren();
  const visible=markers.filter(m=>currentView!=='face'||m.face===activeFace);
  document.getElementById('markerCount').textContent=visible.length?`${visible.length} vị trí đã gán`:'Chưa có vị trí đã gán';
  if(list.closest('.marker-strip')?.hidden) return;
  for(const marker of visible) {
    const button=document.createElement('button');button.type='button';button.dataset.markerId=String(marker.id);
    button.textContent=`${faceNames[marker.face]} · ${marker.label||'Phát hiện'} · ${statusNames[marker.status]||'Chưa xác nhận'}`;
    button.setAttribute('aria-pressed',String(String(marker.id)===String(selectedMarker)));
    button.disabled=readonly;
    button.addEventListener('click',()=>selectMarker(marker,true));list.append(button);
  }
}

// Recover when an older cached HTML shell is paired with this module.
function ensureFaceSpecs(){let dl=document.getElementById('faceSpecs');if(dl)return dl;dl=document.createElement('dl');dl.id='faceSpecs';dl.hidden=true;dl.setAttribute('aria-label','Thông số mặt đang chọn');dl.setAttribute('aria-live','polite');(host.closest('.viewport')||host.parentElement).append(dl);const style=document.createElement('style');style.textContent='#faceSpecs{position:absolute;top:10px;right:12px;margin:0;max-width:190px;padding:10px 12px;background:#102738e8;color:#e3eef6;border:1px solid #64879a;border-radius:7px;pointer-events:none;font-size:12px}#faceSpecs[hidden]{display:none}#faceSpecs div{display:flex;justify-content:space-between;gap:14px;margin-top:5px}#faceSpecs div:first-child{display:block;margin-bottom:7px}#faceSpecs div:first-child dt{display:none}#faceSpecs dt{color:#b9d0dd}#faceSpecs dd{margin:0;font-weight:650}.corner{max-width:calc(100% - 210px)}.detail-mode #faceSpecs{font-size:10px;padding:6px 8px;max-width:155px}';document.head.append(style);return dl;}
let faceSpecsKey='';
function renderFaceSpecs(){
  const key=JSON.stringify([activeFace,holdInfo.width,holdInfo.length,holdInfo.height,holdInfo.faces?.[activeFace]]);
  if(key===faceSpecsKey)return;
  faceSpecsKey=key;
  const dl=ensureFaceSpecs();dl.replaceChildren();dl.hidden=!activeFace;if(!activeFace)return;
  const pair=activeFace==='floor'?[holdInfo.width,holdInfo.length]:['fore','aft'].includes(activeFace)?[holdInfo.width,holdInfo.height]:[holdInfo.length,holdInfo.height];
  const size=holdInfo.faces?.[activeFace];
  const metric=x=>typeof x==='number'&&Number.isFinite(x)&&x>0?x.toLocaleString('vi-VN')+' m':'Chưa khai báo';
  for(const [label,value] of [['Mặt đang chọn',faceNames[activeFace]],['Ngang',metric(size?.width??pair[0])],[activeFace==='floor'?'Dọc':'Cao',metric(size?.height??pair[1])]]){
    const row=document.createElement('div'),dt=document.createElement('dt'),dd=document.createElement('dd');
    dt.textContent=label;dd.textContent=value;row.append(dt,dd);dl.append(row);
  }
}

// Apply articulated 4-panel folding hatch rotation for a hold node (0=closed, 1=open 85 deg)
function applyHatchAngle(holdNode, t) {
  if(!currentShipObj) return;
  const clamped=Math.max(0,Math.min(1,t));
  hatchState.set(holdNode, clamped);
  const num=holdNode.replace('Hold_','');
  const aftP1=currentShipObj.getObjectByName(`Hatch_${num}_Aft_P1`);
  const aftP2=currentShipObj.getObjectByName(`Hatch_${num}_Aft_P2`);
  const foreP1=currentShipObj.getObjectByName(`Hatch_${num}_Fore_P1`);
  const foreP2=currentShipObj.getObjectByName(`Hatch_${num}_Fore_P2`);
  const ang=MAX_HATCH_RAD*clamped;
  // In glTF Y-up: +X is bow, +Y is up, +Z is starboard -> folding +X up toward +Y is +Z rotation
  if(aftP1){aftP1.rotation.set(0,0,ang);}
  if(aftP2){aftP2.rotation.set(0,0,-2*ang);}
  if(foreP1){foreP1.rotation.set(0,0,-ang);}
  if(foreP2){foreP2.rotation.set(0,0,2*ang);}
  // Orient articulated hydraulic rams if present
  for(const end of ['Aft','Fore']) {
    for(const side of ['Port','Stbd']) {
      const barrel=currentShipObj.getObjectByName(`Hatch_${num}_${end}_Ram_${side}_Barrel`);
      const rod=currentShipObj.getObjectByName(`Hatch_${num}_${end}_Ram_${side}_Rod`);
      const anchor=currentShipObj.getObjectByName(`Hatch_${num}_${end}_Ram_${side}_RodAnchor`);
      if(barrel&&anchor){
        const wp=new THREE.Vector3(); anchor.getWorldPosition(wp);
        barrel.lookAt(wp);
      }
      if(rod&&barrel){
        const bp=new THREE.Vector3(); barrel.getWorldPosition(bp);
        rod.lookAt(bp);
      }
    }
  }
}

function syncHatchSliderUI() {
  const slider=document.getElementById('hatchSlider'), pct=document.getElementById('hatchPct');
  if(!slider||!pct) return;
  const val=Math.round((hatchState.get(activeHoldNode)??1)*100);
  slider.value=String(val);
  pct.textContent=val+'%';
}

function applyShipCrossSection() {
  if(!currentShipObj||!currentManifest) return;
  const cutOn=document.getElementById('shipCutaway').checked;
  const inspectingFace=currentView==='face'&&Boolean(activeFace)&&Boolean(activeHoldNode);
  // In face-inspection mode, isolate the active hold's real interior geometry and hide the wall behind the camera
  // so every face (floor, fore, aft, port, starboard) is viewed unobstructed from INSIDE the cargo hold.
  currentShipObj.traverse(obj=>{
    if(!obj.isMesh) return;
    if(inspectingFace) {
      const refName=obj.userData.partName||obj.name;
      const isSameHold=refName.startsWith(activeHoldNode+'_');
      if(!isSameHold) {
        obj.visible=false;
        return;
      }
      const f=obj.userData.face||'';
      const hideOpp=(activeFace==='port' && (f==='starboard'||f==='hopper_starboard'||f==='topside_starboard'))
        ||(activeFace==='starboard' && (f==='port'||f==='hopper_port'||f==='topside_port'))
        ||(activeFace==='fore' && f==='aft')
        ||(activeFace==='aft' && f==='fore')
        ||(activeFace==='floor' && (refName.endsWith('_coaming')||f.startsWith('topside_')));
      obj.visible=!hideOpp;
      return;
    }
    // Full-ship mode: keep all meshes visible; GPU box cutaway slices cleanly with glowing orange rim!
    obj.visible=true;
  });
  // Highlight active hold surface subtly
  for(const [key,meshes] of shipSurfaceMeshes) {
    const isTarget=key===`${activeHoldNode}:${activeFace}`;
    for(const mesh of meshes) {
      for(const mat of Array.isArray(mesh.material)?mesh.material:[mesh.material]) {
        if(mat.emissive) mat.emissive.setHex(isTarget?0x0a3b44:0x000000);
      }
    }
  }
  // Drive GPU Starboard Cutaway + Longitudinal X-Slice uniforms (exact match to mohinh3dtau.html!)
  const xRange=currentManifest.x_range||[-90,95];
  const cz=currentManifest.cutaway_zone||{x_min:-65.2,x_max:63.2,y_min:-0.3,z_cut:0.2};
  // Cut above Tank Top floor (y=0.28) so the entire flat cargo hold floor & its AI defect markers stay visible!
  shipCutUniforms.uCutZone.value.set(cz.x_min, cz.x_max, 0.28, cz.z_cut??0.20);
  shipCutUniforms.uCutawayOn.value=(!inspectingFace && cutOn) ? 1.0 : 0.0;

  const sliceSlider=document.getElementById('sliceX');
  const val=Number(sliceSlider.value);
  const activeSlice=!inspectingFace && val < (xRange[1] - 1.5);
  shipCutUniforms.uSliceMax.value=xRange[1]-1.5;
  shipCutUniforms.uSliceX.value=activeSlice ? val : (xRange[1]+50);

  sliceFrameGroup.visible=renderMode==='ship' && activeSlice;
  sliceFrameGroup.position.x=val;
  document.getElementById('sliceXVal').textContent=activeSlice ? `${Math.round(val)} m` : 'Nguyên tàu';
}

function updateVisibility() {
  renderFaceSpecs();
  const isShip=renderMode==='ship' && Boolean(currentShipObj);
  hold.visible=!isShip;
  shipRootGroup.visible=isShip;
  if(grid) grid.visible=!isShip && document.getElementById('grid').checked;

  if(isShip) {
    applyShipCrossSection();
    for(const dot of markerGroup.children) {
      dot.visible=currentView!=='face' || dot.userData.face===activeFace;
      dot.scale.setScalar(String(dot.userData.marker.id)===String(selectedMarker)?1.45:1);
    }
    const hSpec=(currentManifest?.holds||[]).find(h=>h.node_name===activeHoldNode);
    const hLabel=hSpec?.name||activeHoldNode||'Tàu 3D';
    document.getElementById('viewName').textContent=currentView==='face'
      ? `${hLabel} · ${faceNames[activeFace]}`
      : `${currentManifest?.name||'Tàu 3D'} · ${hLabel}`;
  } else {
    sliceFrameGroup.visible=false;
    const direction=camera.position.clone().sub(controls.target).normalize();
    const cut=document.getElementById('cutaway').checked;
    for(const [face,panel] of faces) {
      panel.visible=currentView==='face'?face===activeFace:!cut||cutawayVisible(face,direction.toArray(),dimensions);
      panel.material.color.set(face===activeFace?0x398d99:face==='floor'?0x9baeb8:0xc4cfd0);
      panel.material.emissive.set(face===activeFace?0x062f36:0);
    }
    for(const line of details.children)line.visible=faces.get(line.userData.face)?.visible;
    for(const dot of markerGroup.children){dot.visible=Boolean(faces.get(dot.userData.face)?.visible);dot.scale.setScalar(String(dot.userData.marker.id)===String(selectedMarker)?1.45:1);}
    document.getElementById('viewName').textContent=currentView==='face'?`${faceNames[activeFace]} · CHÍNH DIỆN`:'PHỐI CẢNH / HÌNH HỘP QUY ƯỚC';
  }
  for(const key of ['overview','top','front','side'])document.getElementById(key).setAttribute('aria-pressed',String(key===currentView));
}

function focusFace(face) {
  if(renderMode==='ship' && currentShipObj && activeHoldNode) {
    const meshes=getShipSurfaceMesh(activeHoldNode, face);
    if(meshes?.length) {
      activeFace=face; currentView='face';
      if(hatchPlaying) toggleHatchPlay(false);
      applyHatchAngle(activeHoldNode, 1.0);
      syncHatchSliderUI();
      const box=new THREE.Box3();
      for(const mesh of meshes) { mesh.updateMatrixWorld(true); box.expandByObject(mesh); }
      const center=box.getCenter(new THREE.Vector3());
      const sz=box.getSize(new THREE.Vector3());
      const normal=(SHIP_INWARD_NORMAL[face]||new THREE.Vector3(0,1,0)).clone();
      const up=face==='floor' ? new THREE.Vector3(1,0,0) : new THREE.Vector3(0,1,0);
      const spanW=face==='floor' ? sz.z : (['fore','aft'].includes(face)?sz.z:sz.x);
      const spanH=face==='floor' ? sz.x : sz.y;
      const dist=Math.max(fitDistance(spanW,spanH,camera.aspect,camera.fov)*1.05, 10);
      camera.up.copy(up);
      controls.target.copy(center);
      const eye=center.clone().addScaledVector(normal, dist);
      if(face!=='floor') eye.y=Math.max(eye.y, center.y + 1.5);
      camera.position.copy(eye);
      camera.lookAt(controls.target); controls.update(); updateVisibility(); renderMarkerList();
      return;
    }
  }
  const frame=faceFrame(face,dimensions); if(!frame.center)return;
  activeFace=face;currentView='face';camera.up.set(...frame.up);controls.target.set(...frame.center);
  const distance=fitDistance(frame.width,frame.height,camera.aspect,camera.fov);
  camera.position.copy(controls.target).addScaledVector(new THREE.Vector3(...frame.normal),distance);
  camera.lookAt(controls.target);controls.update();updateVisibility();renderMarkerList();
}

function fit(view=currentView) {
  if(view==='face'&&activeFace){
    const marker=markers.find(m=>String(m.id)===String(selectedMarker));
    if(marker) selectMarker(marker); else focusFace(activeFace);
    return;
  }
  currentView=view; camera.up.set(0,1,0);
  if(renderMode==='ship' && currentShipObj && currentManifest) {
    const cams=currentManifest.cameras||{};
    const loa=currentManifest.vessel?.loa_m||176;
    const preset={
      overview: cams.overview || {pos:[loa*0.64, loa*0.30, loa*0.74], target:[-2,5,0]},
      top:      cams.top      || {pos:[0, loa*0.95, 28], target:[-2,2,0]},
      front:    cams.bow      || {pos:[loa*0.72, 26, 56], target:[loa*0.25,4,0]},
      side:     cams.port     || {pos:[0, 24, loa*0.88], target:[0,5,0]},
    }[view] || cams.overview || {pos:[112,54,132], target:[-2,5,0]};
    controls.target.set(...preset.target);
    camera.position.set(...preset.pos);
    camera.lookAt(controls.target); controls.update(); updateVisibility(); renderMarkerList();
    return;
  }
  const center=new THREE.Vector3(0,dimensions.height/2,0);
  const direction={overview:[1,1,1.3],top:[0,1,.00001],front:[0,.15,1],side:[1,.15,0]}[view]||[1,1,1.3];
  const radius=Math.hypot(dimensions.width,dimensions.height,dimensions.length)/2;
  const angle=Math.min(camera.fov*Math.PI/360,Math.atan(Math.tan(camera.fov*Math.PI/360)*camera.aspect));
  controls.target.copy(center);camera.position.copy(center).add(new THREE.Vector3(...direction).normalize().multiplyScalar(radius/Math.sin(angle)*1.04));
  camera.lookAt(center);controls.update();updateVisibility();renderMarkerList();
}

function highlightFace(face,focus=false) {
  if(!Object.hasOwn(faceNames,face))return;
  activeFace=face; selectedMarker=null;document.getElementById('notice').textContent=faceNames[face]+' · Chọn điểm để xem ảnh và lịch sử.';
  if(focus)focusFace(face); else {updateVisibility();renderMarkerList();}
}

function selectMarker(marker,notify=false) {
  activeFace=marker.face;selectedMarker=marker.id;focusFace(marker.face);
  const hit=markerWorldPoint(marker);
  if(renderMode==='ship' && currentShipObj) {
    controls.target.copy(hit.point);
    camera.position.copy(hit.point).addScaledVector(hit.normal, 9.5);
    if(marker.face!=='floor') camera.position.y=Math.max(camera.position.y, hit.point.y+3.0);
  } else {
    const frame=faceFrame(marker.face,dimensions),distance=fitDistance(frame.width*.45,frame.height*.45,camera.aspect,camera.fov);
    controls.target.copy(hit.point);camera.position.copy(controls.target).addScaledVector(new THREE.Vector3(...frame.normal),distance);
  }
  camera.lookAt(controls.target);controls.update();updateVisibility();renderMarkerList();
  document.getElementById('notice').textContent=`${marker.label||'Phát hiện '+marker.id} · ${faceNames[marker.face]} · u=${marker.u.toFixed(3)}, v=${marker.v.toFixed(3)} · Vị trí gán thủ công/hiệu chuẩn.`;
  if(notify)post({type:'cargo:select-marker',id:marker.id,face:marker.face});
}

function focusShipHold(holdNode, notifyParent=false) {
  if(!currentManifest) return;
  const hSpec=(currentManifest.holds||[]).find(h=>h.node_name===holdNode);
  if(!hSpec) return;
  activeHoldNode=holdNode;
  for(const btn of document.getElementById('holdPills').querySelectorAll('button')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.holdNode===holdNode));
  }
  if(hatchPlaying) toggleHatchPlay(false);
  applyHatchAngle(holdNode, 1.0);
  syncHatchSliderUI();
  // Frame camera neatly looking into this hold
  const floorMeshes=getShipSurfaceMesh(holdNode, 'floor');
  if(floorMeshes?.length && currentView!=='face') {
    const box=new THREE.Box3();
    for(const fm of floorMeshes) box.expandByObject(fm);
    const c=box.getCenter(new THREE.Vector3());
    controls.target.set(c.x, c.y+2.5, c.z);
    camera.position.set(c.x+24, c.y+26, c.z+34);
    camera.lookAt(controls.target); controls.update();
  }
  buildMarkers();
  if(notifyParent) post({type:'cargo:pick-hold', holdNode, holdNumber:hSpec.hold_id});
}

function renderHoldPills() {
  const wrap=document.getElementById('holdPills');
  wrap.replaceChildren();
  for(const h of currentManifest?.holds||[]) {
    const b=document.createElement('button');
    b.type='button';
    b.dataset.holdNode=h.node_name;
    b.textContent=`H${h.hold_id}`;
    b.title=h.name||h.node_name;
    b.setAttribute('aria-pressed', String(h.node_name===activeHoldNode));
    b.addEventListener('click',()=>focusShipHold(h.node_name, true));
    wrap.append(b);
  }
}

function toggleHatchPlay(forceState=null) {
  hatchPlaying=forceState!==null ? forceState : !hatchPlaying;
  const btn=document.getElementById('hatchPlay');
  btn.setAttribute('aria-pressed', String(hatchPlaying));
  btn.textContent=hatchPlaying ? '⏸ Dừng nắp' : '▶ Chạy nắp';
  if(hatchMixer) {
    hatchMixer.timeScale=hatchPlaying ? 1 : 0;
  }
}

function updateModeButtons() {
  document.getElementById('modeSwitch').hidden=true;
  document.getElementById('modeShip').setAttribute('aria-pressed', String(renderMode==='ship'));
  document.getElementById('modeBox').setAttribute('aria-pressed', String(renderMode==='box'));
  document.getElementById('shipControls').hidden=readonly || renderMode!=='ship' || !currentShipObj;
  const boxSettings=document.getElementById('boxSettings');
  if(boxSettings) boxSettings.hidden=readonly || renderMode==='ship';
}

async function loadShipModel(modelId, withCargo=false) {
  const token=++shipLoadToken;
  document.getElementById('notice').textContent='Đang nạp mô hình tàu 3D…';
  try {
    let manifest=manifestCache.get(modelId);
    if(!manifest) {
      const resp=await fetch(`./assets/ships/${encodeURIComponent(modelId)}/manifest.json`);
      if(!resp.ok) throw Error('Không tìm thấy manifest mẫu tàu '+modelId);
      manifest=await resp.json();
      manifestCache.set(modelId, manifest);
    }
    if(token!==shipLoadToken) return;
    const glbFile=(withCargo && manifest.model_with_cargo_file) ? manifest.model_with_cargo_file : (manifest.model_file||'model.glb');
    const url=`./assets/ships/${encodeURIComponent(modelId)}/${glbFile}`;
    const gltf=await new Promise((res,rej)=>gltfLoader.load(url,res,undefined,rej));
    if(token!==shipLoadToken) return;

    disposeGroup(shipRootGroup);
    shipSurfaceMeshes.clear();
    shipMaterials.length=0;
    hatchMixer=null;
    toggleHatchPlay(false);

    currentManifest=manifest;
    currentModelId=modelId;
    currentShipCargo=Boolean(withCargo && manifest.model_with_cargo_file);
    currentShipObj=gltf.scene;
    shipRootGroup.add(currentShipObj);

    const cutMatCache=new Map(), keepMatCache=new Map();
    const isNonCuttableMesh=name=>/^(Crane_|Cargo_|Superstructure|Funnel|Lifeboat|Forecastle_Signal|Propulsion|DoubleBottom)|^Hold_\d+_(floor|details)/.test(name);
    const surfaceRe=/^(Hold_\d+)_(floor|fore|aft|port|starboard|hopper_port|hopper_starboard|topside_port|topside_starboard)(?:_\d+)?$/;
    currentShipObj.traverse(obj=>{
      if(obj.isMesh) {
        const partName=(obj.parent && /^(Hold_\d+_|Crane_|Cargo_|Superstructure|Funnel|Lifeboat|Forecastle_Signal|Propulsion|DoubleBottom|Hull_|Deck_|Hatch_)/.test(obj.parent.name)) ? obj.parent.name : obj.name;
        obj.userData.partName=partName;
        const allowCut=!isNonCuttableMesh(partName) && !isNonCuttableMesh(obj.name);
        const cache=allowCut?cutMatCache:keepMatCache;
        const mapMat=mat=>{
          if(!mat) return mat;
          let cloned=cache.get(mat);
          if(!cloned) {
            cloned=mat.clone();
            installShipCutShader(cloned, allowCut);
            cache.set(mat, cloned);
            shipMaterials.push(cloned);
          }
          return cloned;
        };
        obj.material=Array.isArray(obj.material)?obj.material.map(mapMat):mapMat(obj.material);
        // Index UV-mapped inspectable hold surfaces (handles both single- and multi-primitive meshes like Hold_03_fore_1..3!)
        const m=partName.match(surfaceRe) || obj.name.match(surfaceRe);
        if(m) {
          obj.userData.holdNode=m[1];
          obj.userData.face=m[2];
          const key=`${m[1]}:${m[2]}`;
          if(!shipSurfaceMeshes.has(key)) shipSurfaceMeshes.set(key, []);
          shipSurfaceMeshes.get(key).push(obj);
        }
      }
    });

    // Setup glTF AnimationMixer for baked 60-channel hatch + hydraulic ram wave animation
    if(gltf.animations?.length) {
      hatchMixer=new THREE.AnimationMixer(currentShipObj);
      for(const clip of gltf.animations) {
        const action=hatchMixer.clipAction(clip);
        action.loop=THREE.LoopRepeat;
        action.play();
      }
      hatchMixer.timeScale=0;
    }

    // Configure dynamic X cross-section slider & frame from manifest
    const xr=manifest.x_range||[-90,95];
    const sliceSlider=document.getElementById('sliceX');
    sliceSlider.min=String(xr[0]); sliceSlider.max=String(xr[1]); sliceSlider.value=String(xr[1]);
    buildSliceFrame(manifest.vessel?.beam_m||30, (manifest.vessel?.depth_m||15)+26, -(manifest.vessel?.depth_m||14)*0.55);

    // Optional cargo checkbox visibility
    const hasCargoFile=Boolean(manifest.model_with_cargo_file);
    document.getElementById('shipCargoWrap').hidden=!hasCargoFile;
    document.getElementById('shipCargo').checked=currentShipCargo;

    // Resolve active hold & set default open hatches (active hold open)
    activeHoldNode=resolveHoldNodeForContext(manifest, holdInfo);
    for(const h of manifest.holds||[]) {
      const defOpen=(h.node_name===activeHoldNode || h.hold_id===3 || h.hold_id===4) ? 1.0 : 0.0;
      applyHatchAngle(h.node_name, defOpen);
    }
    renderHoldPills();
    syncHatchSliderUI();

    const loa=manifest.vessel?.loa_m||180;
    controls.minDistance=2.0; controls.maxDistance=loa*3.5; camera.near=0.3; camera.far=loa*15; camera.updateProjectionMatrix();

    updateModeButtons();
    buildMarkers();
    fit(currentView==='face' ? 'face' : 'overview');
    document.getElementById('notice').textContent='';
  } catch(err) {
    if(token!==shipLoadToken) return;
    renderMode='box';
    updateModeButtons();
    buildHold(); buildMarkers(); fit();
    document.getElementById('notice').textContent='Không tải được tàu 3D ('+err.message+'). Dùng sơ đồ hình hộp.';
  }
}

function setContext(data) {
  holdInfo=data.hold&&typeof data.hold==='object'?data.hold:{};
  vesselInfo=data.vessel&&typeof data.vessel==='object'?data.vessel:{};
  const measured=['length','width','height'].every(key=>Number.isFinite(holdInfo[key])&&holdInfo[key]>0);
  dimensions=measured?{length:holdInfo.length,width:holdInfo.width,height:holdInfo.height}:{length:24,width:17,height:10};
  markers=Array.isArray(data.markers)?data.markers.filter(validMarker):[];
  selectedMarker=null;
  document.getElementById('holdTitle').textContent=holdInfo.name||vesselInfo.name||'Không gian hầm hàng 3D';
  document.getElementById('geometryNotice').textContent=measured?'':'Chưa có kích thước';
  document.getElementById('notice').textContent=activeFace?faceNames[activeFace]+' · Chọn điểm để xem ảnh và lịch sử.':'';

  const modelId=(vesselInfo.model_id&&vesselInfo.model_id!=='schematic_box') ? vesselInfo.model_id : '';
  if(modelId) {
    if(renderMode!=='box' || currentModelId!==modelId) renderMode='ship';
    updateModeButtons();
    if(renderMode==='ship') {
      if(currentModelId!==modelId || !currentShipObj) {
        buildHold();
        loadShipModel(modelId, false);
        return;
      }
      activeHoldNode=resolveHoldNodeForContext(currentManifest, holdInfo);
      renderHoldPills();
      syncHatchSliderUI();
      buildMarkers();
      updateVisibility();
      return;
    }
  } else {
    renderMode='box';
    currentModelId='';
    updateModeButtons();
  }
  buildHold(); buildMarkers(); fit();
}

window.addEventListener('message',event=>{
  if(event.origin!==location.origin||event.source!==window.parent)return;
  const data=event.data;if(!data||typeof data!=='object')return;
  if(data.type==='cargo:context')setContext(data);
  if(data.type==='cargo:face')highlightFace(data.face,Boolean(data.focus));
  if(data.type==='cargo:focus-marker') {const marker=markers.find(m=>String(m.id)===String(data.id));if(marker)selectMarker(marker);}
});

// UI controls
document.getElementById('modeShip').addEventListener('click',()=>{
  if(!vesselInfo?.model_id) return;
  renderMode='ship'; updateModeButtons();
  if(currentModelId!==vesselInfo.model_id || !currentShipObj) loadShipModel(vesselInfo.model_id, currentShipCargo);
  else { buildMarkers(); fit('overview'); }
});
document.getElementById('modeBox').addEventListener('click',()=>{
  renderMode='box'; updateModeButtons();
  buildHold(); buildMarkers(); fit(currentView==='face'?'face':'overview');
});
document.getElementById('hatchOpenAll').addEventListener('click',()=>{
  toggleHatchPlay(false);
  for(const h of currentManifest?.holds||[]) applyHatchAngle(h.node_name, 1.0);
  syncHatchSliderUI();
});
document.getElementById('hatchCloseAll').addEventListener('click',()=>{
  toggleHatchPlay(false);
  for(const h of currentManifest?.holds||[]) applyHatchAngle(h.node_name, 0.0);
  syncHatchSliderUI();
});
document.getElementById('hatchPlay').addEventListener('click',()=>toggleHatchPlay());
document.getElementById('hatchSlider').addEventListener('input',e=>{
  if(!activeHoldNode) return;
  toggleHatchPlay(false);
  const t=Number(e.target.value)/100;
  applyHatchAngle(activeHoldNode, t);
  document.getElementById('hatchPct').textContent=Math.round(t*100)+'%';
});
document.getElementById('shipCutaway').addEventListener('change',updateVisibility);
document.getElementById('sliceX').addEventListener('input',updateVisibility);
document.getElementById('shipCargo').addEventListener('change',e=>{
  if(currentModelId) loadShipModel(currentModelId, e.target.checked);
});

for(const key of ['overview','top','front','side'])document.getElementById(key).addEventListener('click',()=>fit(key));
document.getElementById('reset').addEventListener('click',()=>{
  if(renderMode==='ship' && currentManifest) {
    const xr=currentManifest.x_range||[-90,95];
    document.getElementById('sliceX').value=String(xr[1]);
    document.getElementById('shipCutaway').checked=false;
    activeFace=null; currentView='overview';
  }
  fit(renderMode==='ship'?'overview':currentView);
});
document.getElementById('cutaway').addEventListener('change',updateVisibility);
document.getElementById('details').addEventListener('change',event=>{details.visible=event.target.checked;});
document.getElementById('grid').addEventListener('change',event=>{if(grid)grid.visible=event.target.checked && renderMode==='box';});
controls.addEventListener('change',updateVisibility);
function zoom(factor){const offset=camera.position.clone().sub(controls.target);offset.setLength(THREE.MathUtils.clamp(offset.length()*factor,controls.minDistance,controls.maxDistance));camera.position.copy(controls.target).add(offset);controls.update();}
document.getElementById('zoomIn').addEventListener('click',()=>zoom(.8));document.getElementById('zoomOut').addEventListener('click',()=>zoom(1.25));
document.getElementById('fullscreen').addEventListener('click',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{document.getElementById('notice').textContent='Không thể toàn màn hình trong trình duyệt này.';}});
document.addEventListener('fullscreenchange',()=>{document.getElementById('fullscreen').textContent=document.fullscreenElement?'⛶ Thu nhỏ':'⛶ Toàn màn hình';});
new ResizeObserver(()=>{const {width,height}=host.getBoundingClientRect();if(!width||!height)return;renderer.setSize(width,height);camera.aspect=width/height;camera.updateProjectionMatrix();fit();}).observe(host);
renderer.domElement.addEventListener('webglcontextlost',event=>{event.preventDefault();const error=document.getElementById('error');error.hidden=false;error.textContent='Mất kết nối đồ họa WebGL. Hãy tải lại trang.';});

const raycaster=new THREE.Raycaster();let pointerStart=null;
const visibleObject=object=>{for(let item=object;item;item=item.parent)if(!item.visible)return false;return true;};
renderer.domElement.addEventListener('pointerdown',event=>{pointerStart=event.button===0?[event.clientX,event.clientY,event.pointerId]:null;});
renderer.domElement.addEventListener('pointercancel',()=>{pointerStart=null;});
renderer.domElement.addEventListener('pointerup',event=>{
  const start=pointerStart;pointerStart=null;
  if(readonly||!start||event.pointerId!==start[2]||Math.hypot(event.clientX-start[0],event.clientY-start[1])>5)return;
  const bounds=renderer.domElement.getBoundingClientRect();
  scene.updateMatrixWorld(true);camera.updateMatrixWorld(true);
  raycaster.setFromCamera(new THREE.Vector2((event.clientX-bounds.left)/bounds.width*2-1,-(event.clientY-bounds.top)/bounds.height*2+1),camera);
  const targetRoot=renderMode==='ship' && currentShipObj ? shipRootGroup : hold;
  const faceHit=raycaster.intersectObject(targetRoot,true).find(hit=>hit.object.isMesh&&visibleObject(hit.object)&&(hit.object.userData.face||renderMode==='box'));
  const markerHit=raycaster.intersectObject(markerGroup,true).find(hit=>visibleObject(hit.object));
  if(markerHit&&(!faceHit||markerHit.distance<=faceHit.distance+camera.near)){selectMarker(markerHit.object.userData.marker,true);return;}
  if(faceHit && faceHit.object.userData.face){
    if(renderMode==='ship' && faceHit.object.userData.holdNode && faceHit.object.userData.holdNode!==activeHoldNode) {
      focusShipHold(faceHit.object.userData.holdNode, true);
      return;
    }
    const face=faceHit.object.userData.face;
    if(Object.hasOwn(faceNames, face)) {
      highlightFace(face,true);post({type:'cargo:select-face',face});
    }
  }
});

buildHold();buildMarkers();fit();post({type:'cargo:ready'});

// Support standalone demo preview via URL query ?model=handysize_31785
const urlModel=new URLSearchParams(location.search).get('model');
if(urlModel && window.parent===window) {
  vesselInfo={model_id:urlModel, name:urlModel};
  renderMode='ship';
  updateModeButtons();
  loadShipModel(urlModel, false);
}

let visible=true;new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;}).observe(host);
renderer.setAnimationLoop(()=>{
  if(!visible||document.hidden)return;
  const dt=clock.getDelta();
  if(hatchMixer && hatchPlaying) hatchMixer.update(dt);
  controls.update();
  renderer.render(scene,camera);
});
if(readonly){for(const key of ['overview','top','front','side'])document.getElementById(key).disabled=true;}
window.cargoViewer={
  getState:()=>({mode:renderMode,modelId:currentModelId,activeHoldNode,dimensions:{...dimensions},activeFace,currentView,selectedMarker,markers:markers.length,cameraPosition:camera.position.toArray(),cameraUp:camera.up.toArray(),target:controls.target.toArray()}),
  projectMarker:id=>{scene.updateMatrixWorld(true);camera.updateMatrixWorld(true);const dot=markerGroup.children.find(o=>String(o.userData.marker.id)===String(id));if(!dot)return null;const p=dot.position.clone().project(camera),r=renderer.domElement.getBoundingClientRect();return {x:r.left+(p.x+1)*r.width/2,y:r.top+(1-p.y)*r.height/2,visible:dot.visible};}
};
