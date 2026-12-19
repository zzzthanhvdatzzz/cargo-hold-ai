import {assessImage} from './image-assessment.mjs';
const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
const faces={floor:'Đáy hầm',fore:'Vách trước',aft:'Vách sau',port:'Vách trái',starboard:'Vách phải'};
const statuses={open:'Còn tồn tại',treated:'Đã xử lý, chờ kiểm tra',confirmed_clean:'Đã xác nhận sạch'};
const FIXED_PRESETS={
  full:{label:'Tự động 4 mốc — Toàn mặt (1 vị trí chụp)',norm_image_points:[[0.02,0.02],[0.98,0.02],[0.98,0.98],[0.02,0.98]],map_points:[[0,1],[1,1],[1,0],[0,0]]},
  left_half:{label:'Tự động 4 mốc — Nửa trái mặt (u: 0 → 0.5)',norm_image_points:[[0.02,0.02],[0.98,0.02],[0.98,0.98],[0.02,0.98]],map_points:[[0,1],[0.5,1],[0.5,0],[0,0]]},
  right_half:{label:'Tự động 4 mốc — Nửa phải mặt (u: 0.5 → 1)',norm_image_points:[[0.02,0.02],[0.98,0.02],[0.98,0.98],[0.02,0.98]],map_points:[[0.5,1],[1,1],[1,0],[0.5,0]]},
  center:{label:'Tự động 4 mốc — Vùng giữa mặt (cận cảnh)',norm_image_points:[[0.02,0.02],[0.98,0.02],[0.98,0.98],[0.02,0.98]],map_points:[[0.15,0.85],[0.85,0.85],[0.85,0.15],[0.15,0.15]]},
};
const S={user:null,epoch:0,context:0,vessels:[],shipModels:[],vesselId:'',holdId:'',face:'floor',records:[],locations:[],record:null,report:null,detail:null,detailToken:0,calibration:null,points:[],preview:null,busy:false,aiConfig:null,aiConfigBusy:false};
const node=(tag,text,cls)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n;};
const date=v=>new Date(v).toLocaleString('vi-VN');
const vessel=()=>S.vessels.find(v=>v.id===S.vesselId);
const hold=()=>vessel()?.holds?.find(h=>h.id===S.holdId);
function faceSize(h,f){const pair=f==='floor'?[h?.width,h?.length]:['fore','aft'].includes(f)?[h?.width,h?.height]:[h?.length,h?.height];return {width:h?.faces?.[f]?.width??pair[0],height:h?.faces?.[f]?.height??pair[1]};}
const json=(method,data)=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
function notice(text){$('#globalNotice').textContent=text;$('#globalNotice').hidden=!text;}
async function api(url,opts={}){const epoch=S.epoch,r=await fetch(url,{credentials:'same-origin',...opts});let d;try{d=await r.json();}catch{throw Error('Máy chủ trả về dữ liệu không hợp lệ.');}if(!r.ok){if(r.status===401&&S.user&&epoch===S.epoch)signOut();throw Error(typeof d.detail==='string'?d.detail:'Dữ liệu chưa hợp lệ hoặc không thực hiện được yêu cầu.');}return d;}
function guarded(fn){return async(...args)=>{try{await fn(...args);}catch(e){notice(e.message);}};}
function signOut(){S.epoch++;S.context++;S.detailToken++;Object.assign(S,{user:null,vessels:[],shipModels:[],records:[],locations:[],record:null,report:null,detail:null,calibration:null,preview:null,points:[],vesselId:'',holdId:'',busy:false,aiConfig:null,aiConfigBusy:false});all('dialog[open]').forEach(d=>d.close());$('#workspace').hidden=true;$('#landing').hidden=false;$('#boot').hidden=true;for(const id of ['#holdViewer','#detailViewer'])$(id).removeAttribute('src');for(const id of ['#historyRows','#reportBody','#statsBody','#findingsList','#locationsList','#locationHistory','#reviewEvidence','#detailDescription','#detailCoordinates','#holdSpecs','#vesselSelect','#holdSelect','#fleetManagerList'])$(id).replaceChildren();$('#scanFile').value='';$('#aiConfigApiKey').value='';$('#scanButton').disabled=false;for(const id of ['#calibrationCanvas','#evidenceCanvas','#locationMap']){const c=$(id);c.getContext('2d').clearRect(0,0,c.width,c.height);}notice('');}
async function signIn(user){if(!user?.role){try{const s=await api('/api/session');if(s?.user)user={...user,...s.user};}catch{}}S.user=user;S.epoch++;$('#landing').hidden=true;$('#workspace').hidden=false;$('#boot').hidden=true;$('#loginDialog').close();$('#loginForm').elements.password.value='';$('#accountName').textContent=user.username;$('#holdViewer').src='/hold3d/?v=20261209-cutawayfix&embedded=1';setTab('home');await Promise.all([loadShipModels(),loadFleet(),loadHistory(),loadHealth()]);}
$('#openLogin').onclick=()=>{$('#loginError').textContent='';$('#loginDialog').showModal();};$('#closeLogin').onclick=()=>$('#loginDialog').close();
$('#loginForm').onsubmit=async e=>{e.preventDefault();$('#loginSubmit').disabled=true;$('#loginError').textContent='';try{const f=e.currentTarget;const r=await api('/api/login',json('POST',{username:f.elements.username.value.trim(),password:f.elements.password.value}));await signIn(r.user);}catch(e){$('#loginError').textContent=e.message;}finally{$('#loginSubmit').disabled=false;}};
$('#logout').onclick=guarded(async()=>{await api('/api/logout',{method:'POST'});signOut();});
$('#openPassword').onclick=()=>{$('#passwordForm').reset();$('#passwordError').textContent='';$('#passwordDialog').showModal();};
$('#closePassword').onclick=()=>$('#passwordDialog').close();
$('#passwordForm').onsubmit=async e=>{e.preventDefault();$('#passwordSubmit').disabled=true;$('#passwordError').textContent='';try{const f=e.currentTarget,cur=f.elements.current_password.value,nw=f.elements.new_password.value,cf=f.elements.confirm_password.value;if(nw.length<8)throw Error('Mật khẩu mới phải có ít nhất 8 ký tự.');if(nw!==cf)throw Error('Mật khẩu nhập lại không khớp.');await api('/api/password',json('POST',{current_password:cur,new_password:nw}));f.reset();$('#passwordDialog').close();notice('Đã đổi mật khẩu thành công.');}catch(err){$('#passwordError').textContent=err.message;}finally{$('#passwordSubmit').disabled=false;}};
function setTab(tab){if(!['home','history','reports','fleet','guide'].includes(tab))tab='home';all('.tab-panel').forEach(p=>p.hidden=p.id!=='tab-'+tab);all('[data-tab]').forEach(b=>{b.classList.toggle('active',b.dataset.tab===tab);b.setAttribute('aria-current',b.dataset.tab===tab?'page':'false');});if(tab==='reports')loadStats().catch(e=>notice(e.message));}
all('[data-tab]').forEach(b=>b.onclick=()=>setTab(b.dataset.tab));
function option(select,value,label){const n=node('option',label);n.value=value;select.append(n);}
function shipModelFor(v){return S.shipModels.find(m=>m.id===v?.model_id)||null;}
async function loadShipModels(){const epoch=S.epoch;try{const d=await api('/api/ship-models');if(epoch!==S.epoch)return;S.shipModels=d.models||[];}catch{S.shipModels=[];}renderShipModelOptions();populateFleetForm();}
function renderShipModelOptions(){const sel=$('#vesselModel');sel.replaceChildren();for(const m of S.shipModels)option(sel,m.id,m.name);if(!S.shipModels.length)option(sel,'','Chưa có mẫu tàu 3D');}
function renderHoldModelNodeOptions(){const sel=$('#holdModelNode'),m=shipModelFor(vessel());sel.replaceChildren();option(sel,'','Tự khớp theo tên/số hầm');for(const h of m?.holds||[])option(sel,h.node_name,h.name+' ('+h.node_name+')');}
async function loadFleet(preferVessel=S.vesselId,preferHold=S.holdId){const epoch=S.epoch;const d=await api('/api/vessels');if(epoch!==S.epoch)return;S.vessels=d.vessels||[];$('#vesselSelect').replaceChildren();for(const v of S.vessels)option($('#vesselSelect'),v.id,v.name);if(!S.vessels.length)option($('#vesselSelect'),'','Chưa có tàu — thêm tại Tàu & hầm');S.vesselId=S.vessels.some(v=>v.id===preferVessel)?preferVessel:S.vessels[0]?.id||'';$('#vesselSelect').value=S.vesselId;populateHolds(preferHold);}
function populateHolds(preferred=''){const hs=vessel()?.holds||[];$('#holdSelect').replaceChildren();for(const h of hs)option($('#holdSelect'),h.id,h.name+(h.position?' · '+h.position:''));if(!hs.length)option($('#holdSelect'),'','Chưa có hầm');S.holdId=hs.some(h=>h.id===preferred)?preferred:hs[0]?.id||'';$('#holdSelect').value=S.holdId;contextChanged();}
function contextChanged(){S.context++;S.lastStats=null;S.record=null;S.locations=[];$('#calibrationDialog').close();$('#findingDialog').close();renderPresetOptions();clearCalibration();applyAutoCalibrationIfReady();renderSpecs();populateFleetForm();renderHistory();renderReportOptions();clearAiReport();renderFindings();renderLocations();sendContext();loadLocations().catch(e=>notice(e.message));if(!$('#tab-reports').hidden)loadStats().catch(e=>notice(e.message));if(!hold())notice('Chưa có hầm hàng. Mở “Tàu & hầm” để khai báo.');else notice('');}
$('#vesselSelect').onchange=()=>{S.vesselId=$('#vesselSelect').value;populateHolds();};$('#holdSelect').onchange=()=>{S.holdId=$('#holdSelect').value;contextChanged();};
function renderSpecs(){const h=hold(),dl=$('#holdSpecs');dl.replaceChildren();const val=(x,u)=>typeof x==='number'?x.toLocaleString('vi-VN')+' '+u:'Chưa khai báo';for(const [k,v] of [['Vị trí hầm',h?.position||'Chưa khai báo'],['Dài × rộng × cao',h?[h.length,h.width,h.height].map(x=>val(x,'m')).join(' × '):'Chưa khai báo'],[h?.area_source==='rectangular_estimate'?'Diện tích đáy (hình chiếu)':'Diện tích theo hồ sơ',val(h?.area,'m²')+(h?.area_source==='rectangular_estimate'?' (ước tính)':'' )],['Dung tích',val(h?.volume,'m³')+(h?.volume_source==='rectangular_estimate'?' (ước tính)':'')]]){const row=node('div');row.append(node('dt',k),node('dd',v));dl.append(row);}}
function populateFleetForm(){const v=vessel(),h=hold();$('#vesselName').value=v?.name||'';$('#vesselType').value=v?.type||'';$('#vesselModel').value=v?.model_id||S.shipModels[0]?.id||'';renderHoldModelNodeOptions();$('#holdModelNode').value=h?.model_hold_node||'';$('#seedTemplateHolds').disabled=!shipModelFor(v);$('#deleteVessel').disabled=!v;$('#deleteHold').disabled=!h;for(const [id,key] of [['Name','name'],['Position','position'],['Length','length'],['Width','width'],['Height','height'],['Area','declared_area'],['Volume','declared_volume']])$('#hold'+id).value=h?.[key]??'';const root=$('#faceMapFields');root.replaceChildren();for(const [face,label] of Object.entries(faces)){const row=node('div',null,'dimension-fields');row.append(node('strong',label));for(const axis of ['width','height']){const l=node('label',axis==='width'?'Ngang (m)':'Dọc (m)'),i=node('input');i.type='number';i.min='.01';i.step='any';i.id='map-'+face+'-'+axis;i.value=h?.faces?.[face]?.[axis]??'';l.append(i);row.append(l);}root.append(row);}if($('#fleetManagerDialog').open)renderFleetManager();}
async function removeVesselById(v){if(!v)throw Error('Chọn tàu cần xóa.');const hCount=(v.holds||[]).length;if(!window.confirm('Xóa tàu "'+v.name+'"'+(hCount?' cùng '+hCount+' hầm và dữ liệu kiểm tra liên quan':'')+'? Thao tác này không thể hoàn tác.'))return;const r=await api('/api/vessels/'+encodeURIComponent(v.id),{method:'DELETE'});await Promise.all([loadFleet(S.vesselId===v.id?'':S.vesselId,''),loadHistory()]);const msg='Đã xóa tàu "'+v.name+'"'+(r.deleted_holds?' ('+r.deleted_holds+' hầm)':'')+'.';$('#fleetStatus').textContent=msg;$('#fleetManagerStatus').textContent=msg;if($('#fleetManagerDialog').open)renderFleetManager();}
async function removeHoldById(h,vesselName=''){if(!h)throw Error('Chọn hầm cần xóa.');if(!window.confirm('Xóa hầm "'+h.name+'"'+(vesselName?' của tàu "'+vesselName+'"':'')+' và lịch sử kiểm tra của hầm này?'))return;await api('/api/holds/'+encodeURIComponent(h.id),{method:'DELETE'});await Promise.all([loadFleet(S.vesselId,S.holdId===h.id?'':S.holdId),loadHistory()]);const msg='Đã xóa hầm "'+h.name+'".';$('#fleetStatus').textContent=msg;$('#fleetManagerStatus').textContent=msg;if($('#fleetManagerDialog').open)renderFleetManager();}
function renderFleetManager(){const root=$('#fleetManagerList');root.replaceChildren();if(!S.vessels.length){root.append(node('p','Chưa có tàu nào. Bấm "+ Thêm tàu mới" để tạo tàu.','empty'));return;}for(const v of S.vessels){const card=node('article',null,'fleet-item'+(v.id===S.vesselId?' active-vessel':''));const head=node('div',null,'fleet-item-head');head.append(node('strong',v.name+(v.id===S.vesselId?' (đang chọn)':'')));const actions=node('div',null,'row');const bUse=node('button','Chọn xem');bUse.type='button';bUse.onclick=()=>{S.vesselId=v.id;$('#vesselSelect').value=v.id;populateHolds();$('#fleetManagerDialog').close();setTab('home');};const bEdit=node('button','Sửa');bEdit.type='button';bEdit.onclick=()=>{S.vesselId=v.id;$('#vesselSelect').value=v.id;populateHolds();$('#fleetManagerDialog').close();setTab('fleet');};const bDel=node('button','Xóa tàu','danger');bDel.type='button';bDel.onclick=guarded(()=>removeVesselById(v));actions.append(bUse,bEdit,bDel);head.append(actions);card.append(head);const m=shipModelFor(v);card.append(node('p',(v.type||'Chưa rõ loại tàu')+' · Mẫu 3D: '+(m?.name||'Mặc định')+' · '+(v.holds?.length||0)+' hầm','fleet-item-meta'));if(v.holds?.length){const chips=node('div',null,'fleet-holds-chips');for(const h of v.holds){const chip=node('span',null,'hold-chip');chip.append(node('span',h.name+(h.model_hold_node?' ('+h.model_hold_node+')':'')));const bh=node('button','× Xóa','danger');bh.type='button';bh.title='Xóa hầm '+h.name;bh.onclick=guarded(()=>removeHoldById(h,v.name));chip.append(bh);chips.append(chip);}card.append(chips);}root.append(card);}}
$('#openFleetManager').onclick=()=>{$('#fleetManagerStatus').textContent='';renderFleetManager();$('#fleetManagerDialog').showModal();};
$('#closeFleetManager').onclick=()=>$('#fleetManagerDialog').close();
$('#managerAddVessel').onclick=()=>{$('#fleetManagerDialog').close();setTab('fleet');$('#vesselName').value='';$('#vesselType').value='';$('#vesselName').focus();};
$('#deleteVessel').onclick=guarded(()=>removeVesselById(vessel()));
$('#deleteHold').onclick=guarded(()=>removeHoldById(hold(),vessel()?.name||''));
$('#vesselModel').onchange=()=>{const m=S.shipModels.find(x=>x.id===$('#vesselModel').value);if(m&&!$('#vesselType').value.trim())$('#vesselType').value=m.vessel_type||'';};
const SHIP_SPEC_PROMPT=`Hãy tạo thông số kỹ thuật JSON (CHỈ trả về 1 khối JSON hợp lệ, không thêm lời giải thích) cho tàu: [NHẬP TÊN / CỠ TÀU VÀ SỐ HẦM Ở ĐÂY, ví dụ: Tàu hàng rời Supramax 58.000 DWT, 5 hầm, 4 cẩu].

Cấu trúc JSON bắt buộc:
{
  "name": "Tên hiển thị của tàu",
  "vessel_type": "Loại tàu (vd: Tàu hàng rời Supramax)",
  "dwt": 58000,
  "loa_m": 190.0,
  "beam_m": 32.26,
  "depth_m": 18.5,
  "draft_m": 12.8,
  "hold_count": 5,
  "crane_count": 4,
  "colors": {
    "antifouling": [0.54, 0.14, 0.10],
    "hull_upper": [0.10, 0.14, 0.20],
    "deck": [0.22, 0.42, 0.30],
    "hatch": [0.66, 0.20, 0.15],
    "funnel": [0.12, 0.32, 0.58]
  }
}

Quy tắc: các kích thước tính bằng mét đúng thực tế hàng hải (loa_m từ 40–450, beam_m từ 8–80, draft_m < depth_m - 0.5), hold_count từ 1–15, crane_count là 0 nếu tàu không cẩu (gearless), màu sắc RGB chuẩn hóa 0–1.`;
function setShipModelFile(f){$('#shipModelFileName').textContent=f?f.name+' · '+(f.size/1048576).toFixed(2)+' MB':'Chưa chọn tệp';if(f&&!$('#shipModelName').value.trim()&&!/\.json$/i.test(f.name))$('#shipModelName').value=f.name.replace(/\.(blend|glb)$/i,'').replace(/[_-]+/g,' ').trim();}
function setShipBusy(busy){const isAdmin=!S.user?.role||S.user.role==='admin',aiReady=Boolean(S.shipAiReady);$('#uploadShipModel').disabled=busy||!isAdmin;$('#shipAiGenerateSpec').disabled=busy||!isAdmin||!aiReady;$('#shipAiBuildNow').disabled=busy||!isAdmin||!aiReady;}
function applyImportedShipModel(d){S.shipModels=d.models||[];renderShipModelOptions();$('#vesselModel').value=d.model.id;if(!vessel()||$('#vesselName').value.trim()===vessel()?.name)$('#vesselName').value=d.model.name;$('#vesselType').value=d.model.vessel_type||'';renderHoldModelNodeOptions();$('#shipModelDialog').close();const msg='Đã thêm mẫu tàu 3D "'+d.model.name+'"'+(d.model.hold_count?' ('+d.model.hold_count+' hầm nhận diện tự động)':'')+'. Bấm "Thêm tàu" để tạo tàu mới theo mẫu này.';$('#fleetStatus').textContent=msg;notice(msg);$('#vesselName').focus();}
async function loadShipAiStatus(){const epoch=S.epoch;S.shipAiReady=false;$('#shipAiStatus').textContent='Đang kiểm tra AI…';$('#shipAiProviderWrap').hidden=true;setShipBusy(false);try{const st=await api('/api/ship-models/ai-status');if(epoch!==S.epoch)return;S.shipAiReady=Boolean(st.ready);$('#shipAiStatus').textContent=st.ready?'AI sẵn sàng · '+st.detail:st.detail;const avail=st.available||[];const sel=$('#shipAiProvider');sel.replaceChildren();for(const a of avail)option(sel,a.provider,a.label+' ('+a.model+')');if(avail.length>1){sel.value=st.provider;$('#shipAiProviderWrap').hidden=false;}else{$('#shipAiProviderWrap').hidden=true;}if(!st.ready)$('#manualShipDetails').open=true;}catch(e){if(epoch===S.epoch){$('#shipAiStatus').textContent='Không kiểm tra được trạng thái AI.';$('#manualShipDetails').open=true;}}setShipBusy(false);}
$('#openShipModelUpload').onclick=()=>{$('#shipModelForm').reset();$('#shipModelFileName').textContent='Chưa chọn tệp';$('#copyPromptNotice').textContent='';$('#shipModelStatus').textContent='';$('#shipModelError').textContent='';$('#shipAiPreview').hidden=true;$('#shipAiPreview').textContent='';$('#manualShipDetails').open=false;const isAdmin=!S.user?.role||S.user.role==='admin';if(!isAdmin)$('#shipModelError').textContent='Chỉ quản trị viên được thêm mô hình tàu 3D.';setShipBusy(false);$('#shipModelDialog').showModal();loadShipAiStatus();};
$('#closeShipModelDialog').onclick=()=>$('#shipModelDialog').close();
async function runShipAi(buildNow){const prompt=$('#shipAiPrompt').value.trim();if(!prompt){$('#shipModelError').textContent='Hãy nhập tên hoặc mô tả tàu (ví dụ: Tàu Supramax 58.000 DWT, 5 hầm, 4 cẩu).';return;}const provider=$('#shipAiProviderWrap').hidden?undefined:$('#shipAiProvider').value;setShipBusy(true);$('#shipModelError').textContent='';$('#shipModelStatus').textContent=buildNow?'Đang gọi AI tạo thông số và dựng mô hình 3D bằng Blender… (vui lòng đợi 10–30 giây)':'Đang gọi AI sinh thông số kỹ thuật tàu…';try{const epoch=S.epoch,d=await api('/api/ship-models/ai-spec',json('POST',{prompt,build:buildNow,...(provider?{provider}:{})}));if(epoch!==S.epoch)return;const s=d.spec||{};$('#shipModelJson').value=JSON.stringify(s,null,2);$('#shipModelName').value=s.name||'';$('#shipModelType').value=s.vessel_type||'';$('#shipAiPreview').textContent=(d.label||d.provider)+' gợi ý: '+s.loa_m+'m × '+s.beam_m+'m × '+s.depth_m+'m (mớn '+s.draft_m+'m) · '+s.hold_count+' hầm · '+s.crane_count+' cẩu.';$('#shipAiPreview').hidden=false;if(buildNow){applyImportedShipModel(d);}else{$('#manualShipDetails').open=true;$('#shipModelStatus').textContent='AI đã điền xong thông số vào ô JSON bên dưới. Kiểm tra/chỉnh sửa nếu cần rồi bấm "Dựng / Tải lên từ JSON hoặc tệp".';}}catch(err){$('#shipModelError').textContent=err.message;$('#shipModelStatus').textContent='';}finally{setShipBusy(false);}}
$('#shipAiGenerateSpec').onclick=()=>runShipAi(false);
$('#shipAiBuildNow').onclick=()=>runShipAi(true);
$('#copyShipPrompt').onclick=async()=>{try{await navigator.clipboard.writeText(SHIP_SPEC_PROMPT);$('#copyPromptNotice').textContent='Đã sao chép prompt! Dán vào ChatGPT/Gemini và thay tên tàu.';}catch{$('#shipModelJson').value=SHIP_SPEC_PROMPT;$('#copyPromptNotice').textContent='Đã chèn prompt vào ô dưới để bạn sao chép.';}};
$('#shipModelFile').onchange=()=>setShipModelFile($('#shipModelFile').files[0]||null);
$('#shipModelDrop').ondragover=e=>{e.preventDefault();$('#shipModelDrop').classList.add('dragover');};
$('#shipModelDrop').ondragleave=()=>$('#shipModelDrop').classList.remove('dragover');
$('#shipModelDrop').ondrop=e=>{e.preventDefault();$('#shipModelDrop').classList.remove('dragover');const f=e.dataTransfer?.files?.[0];if(!f)return;try{const dt=new DataTransfer();dt.items.add(f);$('#shipModelFile').files=dt.files;}catch{}setShipModelFile(f);};
$('#shipModelForm').onsubmit=async e=>{e.preventDefault();const f=$('#shipModelFile').files[0],rawJson=$('#shipModelJson').value.trim();if(!f&&!rawJson){$('#shipModelError').textContent='Hãy dùng AI phía trên, hoặc chọn tệp (.json, .blend, .glb) / dán JSON thông số tàu.';return;}if(f&&f.size>150*1048576){$('#shipModelError').textContent='Tệp vượt quá 150 MB.';return;}setShipBusy(true);$('#shipModelError').textContent='';$('#shipModelStatus').textContent='Đang dựng / chuyển đổi mô hình tàu 3D bằng Blender… (vài giây)';try{const fd=new FormData();if(rawJson){const cleaned=rawJson.replace(/^```(?:json)?\s*/i,'').replace(/\s*```$/,'').trim();fd.append('spec_json',cleaned);}else{fd.append('file',f);}fd.append('name',$('#shipModelName').value.trim());fd.append('vessel_type',$('#shipModelType').value.trim());const epoch=S.epoch,d=await api('/api/ship-models',{method:'POST',body:fd});if(epoch!==S.epoch)return;applyImportedShipModel(d);}catch(err){$('#shipModelError').textContent=err.message;$('#shipModelStatus').textContent='';}finally{setShipBusy(false);}};
const AI_CLOUD_PROVIDERS=new Set(['anthropic','gemini','openai']);
function updateAiConfigButtons(){const isAdmin=!S.user?.role||S.user.role==='admin',busy=Boolean(S.aiConfigBusy),provider=$('#aiConfigProvider').value||'auto',pInfo=S.aiConfig?.providers?.[provider];$('#saveAiConfig').disabled=busy||!isAdmin;$('#testAiConfig').disabled=busy||!isAdmin;$('#deleteAiKey').disabled=busy||!isAdmin||!AI_CLOUD_PROVIDERS.has(provider)||pInfo?.key_source!=='saved';if(!isAdmin)$('#aiConfigError').textContent='Chỉ quản trị viên được thay đổi cấu hình AI dùng chung.';}
function renderAiConfigProviderFields(){const provider=$('#aiConfigProvider').value||'auto',pInfo=S.aiConfig?.providers?.[provider]||{},active=S.aiConfig?.active||{},presetSel=$('#aiConfigModelPreset'),modelInput=$('#aiConfigModel'),baseWrap=$('#aiConfigBaseUrlWrap'),baseLabel=$('#aiConfigBaseUrlLabel'),baseInput=$('#aiConfigBaseUrl'),keyWrap=$('#aiConfigKeyWrap'),keyInput=$('#aiConfigApiKey'),keyStatus=$('#aiConfigKeyStatus'),hint=$('#aiConfigHint');presetSel.replaceChildren();keyInput.value='';if(provider==='auto'){option(presetSel,'','Tự động theo nhà cung cấp sẵn sàng');presetSel.disabled=true;modelInput.value='';modelInput.disabled=true;modelInput.placeholder='Tự động theo nhà cung cấp đang hoạt động';baseWrap.hidden=true;baseInput.disabled=true;baseInput.value='';keyWrap.hidden=true;keyInput.disabled=true;keyStatus.textContent='';hint.textContent=active.ready?'Chế độ tự động sẽ ưu tiên: '+(active.detail||active.provider)+'.':'Chế độ tự động: '+(active.detail||'chưa có nhà cung cấp nào sẵn sàng (hãy bật Ollama cục bộ hoặc cấu hình Claude / Gemini / OpenAI).');updateAiConfigButtons();return;}const suggested=Array.isArray(pInfo.suggested_models)?pInfo.suggested_models:[],detected=Array.isArray(pInfo.detected_models)?pInfo.detected_models:[],defModel=pInfo.default_model||'';presetSel.disabled=false;modelInput.disabled=false;if(provider==='ollama')option(presetSel,'','Tự chọn model Ollama ('+(defModel||'gemma4:12b')+')');for(const m of suggested)option(presetSel,m,m);option(presetSel,'__custom__','Nhập tên model khác…');const modelVal=pInfo.model||(provider==='ollama'?'':defModel);modelInput.value=modelVal;modelInput.placeholder=defModel?'Mặc định: '+defModel:'Nhập tên model';if(!modelVal&&provider==='ollama')presetSel.value='';else if(suggested.includes(modelVal))presetSel.value=modelVal;else presetSel.value='__custom__';if(provider==='ollama'){baseWrap.hidden=false;baseLabel.textContent='Địa chỉ Ollama cục bộ (127.0.0.1 / localhost)';baseInput.disabled=false;baseInput.value=pInfo.host||'http://127.0.0.1:11434';baseInput.placeholder='http://127.0.0.1:11434';keyWrap.hidden=true;keyInput.disabled=true;keyStatus.textContent='';hint.textContent=detected.length?'Đã phát hiện '+detected.length+' model trên Ollama cục bộ.':'Chưa thấy Ollama cục bộ phản hồi (hãy chạy Ollama và tải model trước khi kiểm tra).';}else{if(provider==='openai'){baseWrap.hidden=false;baseLabel.textContent='Base URL (https:// — để trống nếu dùng OpenAI mặc định)';baseInput.disabled=false;baseInput.value=pInfo.base_url||'';baseInput.placeholder='https://api.openai.com/v1';}else{baseWrap.hidden=true;baseInput.disabled=true;baseInput.value='';}keyWrap.hidden=false;keyInput.disabled=false;if(pInfo.key_source==='saved')keyStatus.textContent='Đã lưu an toàn trên máy chủ ('+(pInfo.key_masked||'đã che mờ')+'). Để trống ô trên nếu giữ nguyên key cũ.';else if(pInfo.key_source==='env')keyStatus.textContent='Đang dùng key từ biến môi trường / .env ('+(pInfo.key_masked||'đã cấu hình')+'). Nhập key mới nếu muốn ghi đè.';else keyStatus.textContent='Chưa có API key.';if(pInfo.package_installed===false)hint.textContent=provider==='anthropic'?'Cảnh báo: máy chủ chưa cài gói Python anthropic (pip install anthropic).':'Cảnh báo: máy chủ chưa cài gói Python google-genai (pip install google-genai).';else if(provider==='openai')hint.textContent='Hỗ trợ OpenAI và các dịch vụ tương thích chuẩn OpenAI (OpenRouter, DeepSeek…) qua https://.';else if(provider==='anthropic')hint.textContent='Dùng Claude API chính thức qua Anthropic SDK.';else hint.textContent='Dùng Gemini API qua Google GenAI SDK.';}updateAiConfigButtons();}
function aiConfigPayload(){const provider=$('#aiConfigProvider').value||'auto';if(provider==='auto')return {provider:'auto'};const model=$('#aiConfigModel').value.trim();if(provider==='ollama')return {provider:'ollama',model,host:$('#aiConfigBaseUrl').value.trim()};const payload={provider,model},apiKey=$('#aiConfigApiKey').value.trim();if(provider==='openai')payload.base_url=$('#aiConfigBaseUrl').value.trim();if(apiKey)payload.api_key=apiKey;return payload;}
$('#openAiConfig').onclick=async()=>{const epoch=S.epoch;S.aiConfig=null;S.aiConfigBusy=true;$('#aiConfigError').textContent='';$('#aiConfigStatus').textContent='Đang tải cấu hình AI…';$('#aiConfigApiKey').value='';$('#aiConfigProvider').value='auto';renderAiConfigProviderFields();$('#aiConfigDialog').showModal();try{const cfg=await api('/api/ai-config');if(epoch!==S.epoch||!$('#aiConfigDialog').open)return;S.aiConfig=cfg;$('#aiConfigProvider').value=cfg.provider||'auto';renderAiConfigProviderFields();$('#aiConfigStatus').textContent=cfg.active?.ready?'Đang hoạt động: '+(cfg.active.detail||cfg.active.provider):(cfg.active?.detail||'Chưa có nhà cung cấp AI sẵn sàng.');}catch(err){if(epoch===S.epoch){$('#aiConfigError').textContent=err.message;$('#aiConfigStatus').textContent='';}}finally{if(epoch===S.epoch){S.aiConfigBusy=false;updateAiConfigButtons();}}};
$('#closeAiConfig').onclick=()=>$('#aiConfigDialog').close();
$('#aiConfigDialog').addEventListener('close',()=>{$('#aiConfigApiKey').value='';});
$('#aiConfigProvider').onchange=()=>{if(!S.user?.role||S.user.role==='admin')$('#aiConfigError').textContent='';renderAiConfigProviderFields();};
$('#aiConfigModelPreset').onchange=()=>{const v=$('#aiConfigModelPreset').value;if(v!=='__custom__')$('#aiConfigModel').value=v;else $('#aiConfigModel').focus();};
$('#aiConfigModel').oninput=()=>{const v=$('#aiConfigModel').value.trim(),hasOpt=[...$('#aiConfigModelPreset').options].some(o=>o.value===v&&v!=='__custom__');$('#aiConfigModelPreset').value=hasOpt?v:'__custom__';};
$('#testAiConfig').onclick=async()=>{if(S.aiConfigBusy||(S.user?.role&&S.user.role!=='admin'))return;const epoch=S.epoch;S.aiConfigBusy=true;updateAiConfigButtons();$('#aiConfigError').textContent='';$('#aiConfigStatus').textContent='Đang kiểm tra kết nối AI…';try{const res=await api('/api/ai-config/test',json('POST',aiConfigPayload()));if(epoch!==S.epoch||!$('#aiConfigDialog').open)return;$('#aiConfigStatus').textContent='Kết nối thành công · '+(res.detail||(res.provider+' ('+res.model+')'));}catch(err){if(epoch===S.epoch){$('#aiConfigError').textContent=err.message;$('#aiConfigStatus').textContent='';}}finally{if(epoch===S.epoch){S.aiConfigBusy=false;updateAiConfigButtons();}}};
$('#aiConfigForm').onsubmit=async e=>{e.preventDefault();if(S.aiConfigBusy||(S.user?.role&&S.user.role!=='admin'))return;const epoch=S.epoch;S.aiConfigBusy=true;updateAiConfigButtons();$('#aiConfigError').textContent='';$('#aiConfigStatus').textContent='Đang lưu cấu hình AI…';try{const res=await api('/api/ai-config',json('PUT',aiConfigPayload()));if(epoch!==S.epoch)return;$('#aiConfigApiKey').value='';S.aiConfig=res;$('#aiConfigProvider').value=res.provider||$('#aiConfigProvider').value;renderAiConfigProviderFields();$('#aiConfigStatus').textContent='Đã lưu cấu hình AI. '+(res.active?.ready?'Đang hoạt động: '+(res.active.detail||res.active.provider):(res.active?.detail||''));loadShipAiStatus();}catch(err){if(epoch===S.epoch){$('#aiConfigError').textContent=err.message;$('#aiConfigStatus').textContent='';}}finally{if(epoch===S.epoch){S.aiConfigBusy=false;updateAiConfigButtons();}}};
$('#deleteAiKey').onclick=async()=>{if(S.aiConfigBusy||(S.user?.role&&S.user.role!=='admin'))return;const provider=$('#aiConfigProvider').value;if(!AI_CLOUD_PROVIDERS.has(provider)||!window.confirm('Xóa API key đã lưu cho '+provider+'?'))return;const epoch=S.epoch;S.aiConfigBusy=true;updateAiConfigButtons();$('#aiConfigError').textContent='';$('#aiConfigStatus').textContent='Đang xóa API key…';try{const res=await api('/api/ai-config/keys/'+encodeURIComponent(provider),{method:'DELETE'});if(epoch!==S.epoch)return;$('#aiConfigApiKey').value='';S.aiConfig=res;renderAiConfigProviderFields();$('#aiConfigStatus').textContent='Đã xóa API key đã lưu.';loadShipAiStatus();}catch(err){if(epoch===S.epoch){$('#aiConfigError').textContent=err.message;$('#aiConfigStatus').textContent='';}}finally{if(epoch===S.epoch){S.aiConfigBusy=false;updateAiConfigButtons();}}};
async function saveVessel(edit){const name=$('#vesselName').value.trim();if(!name)throw Error('Nhập tên tàu.');if(edit&&!vessel())throw Error('Chọn tàu cần sửa.');const model_id=$('#vesselModel').value;const d=await api('/api/vessels'+(edit?'/'+encodeURIComponent(S.vesselId):''),json(edit?'PUT':'POST',{name,type:$('#vesselType').value.trim(),model_id}));await loadFleet(d.id,edit?S.holdId:'');$('#fleetStatus').textContent='Đã lưu tàu.';}
$('#vesselForm').onsubmit=e=>{e.preventDefault();guarded(()=>saveVessel(false))();};$('#updateVessel').onclick=guarded(()=>saveVessel(true));
$('#seedTemplateHolds').onclick=guarded(async()=>{const v=vessel(),m=shipModelFor(v);if(!v||!m)throw Error('Chọn tàu đã gắn mẫu tàu 3D trước.');if(!(m.holds||[]).length)throw Error('Mẫu 3D này chưa có danh sách hầm tự động; hãy thêm hầm thủ công ở bảng bên phải.');const existing=new Set((v.holds||[]).map(h=>h.model_hold_node).filter(Boolean));let created=0,lastId=S.holdId;for(const th of m.holds||[]){if(existing.has(th.node_name))continue;const d=await api('/api/vessels/'+encodeURIComponent(v.id)+'/holds',json('POST',{name:th.name||('Hầm '+th.hold_id),position:th.position||('Hầm '+th.hold_id),length:th.tank_top_length_m||null,width:th.tank_top_width_m||null,height:th.height_m||null,declared_volume:th.volume_m3||null,model_hold_node:th.node_name}));lastId=d.id;created++;}await loadFleet(v.id,lastId);$('#fleetStatus').textContent=created?'Đã tạo nhanh '+created+' hầm theo mẫu '+m.name+'.':'Tàu đã có đủ các hầm của mẫu 3D này.';});
function optionalNumber(id){const x=$(id).value;if(x==='')return null;const n=Number(x);if(!Number.isFinite(n)||n<=0)throw Error('Kích thước phải là số dương hoặc để trống.');return n;}
async function saveHold(edit){if(!vessel())throw Error('Thêm/chọn tàu trước.');if(edit&&!hold())throw Error('Chọn hầm cần sửa.');const name=$('#holdName').value.trim();if(!name)throw Error('Nhập tên hầm.');const data={name,position:$('#holdPosition').value.trim(),model_hold_node:$('#holdModelNode').value,length:optionalNumber('#holdLength'),width:optionalNumber('#holdWidth'),height:optionalNumber('#holdHeight'),declared_area:optionalNumber('#holdArea'),declared_volume:optionalNumber('#holdVolume'),faces:{}};for(const f of Object.keys(faces))data.faces[f]={width:optionalNumber('#map-'+f+'-width'),height:optionalNumber('#map-'+f+'-height')};const d=await api(edit?'/api/holds/'+encodeURIComponent(S.holdId):'/api/vessels/'+encodeURIComponent(S.vesselId)+'/holds',json(edit?'PUT':'POST',data));await loadFleet(S.vesselId,d.id);$('#fleetStatus').textContent='Đã lưu hầm. Thay đổi kích thước bản đồ tạo phiên bản tọa độ mới.';}
$('#holdForm').onsubmit=e=>{e.preventDefault();guarded(()=>saveHold(false))();};$('#updateHold').onclick=guarded(()=>saveHold(true));
function selectFace(face,focus=true){if(!Object.hasOwn(faces,face))return;if(S.face!==face){S.face=face;S.context++;$('#calibrationDialog').close();renderPresetOptions();clearCalibration();applyAutoCalibrationIfReady();}$('#currentFace').textContent=faces[face];all('[data-face]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.face===face)));postViewer({type:'cargo:face',face,focus});renderFindings();renderLocations();renderBaseline();}
all('[data-face]').forEach(b=>b.onclick=()=>selectFace(b.dataset.face));
function postViewer(data,id='#holdViewer'){if(S.user)$(id).contentWindow?.postMessage(data,location.origin);}
function currentLocations(){return S.locations.filter(l=>l.map_revision===hold()?.map_revision);}
const classLabelsVi={surface_rust:'Gỉ bề mặt',paint_peeling:'Bong tróc sơn dạng mảng',paint_flaking:'Bong vảy sơn',paint_blistering:'Phồng rộp sơn',paint_crack:'Nứt sơn',paint_sagging:'Chảy xệ sơn',paint_orange_peel:'Sần da cam',paint_scratches:'Trầy xước sơn',paint_damage:'Hư hại lớp sơn',wet_area_water:'Vùng ướt/đọng nước',water_marks:'Vết nước',oil_marks:'Vết dầu',paint_pinholes:'Lỗ kim trên màng sơn',paint_solvent_pop:'Lỗ dung môi',paint_dust_nibs:'Hạt bụi trên màng sơn',paint_fisheye:'Khuyết tật mắt cá',cargo_residue:'Cặn hàng cũ',dust_dirt:'Bụi, đất bẩn',debris:'Rác, vật lạ',loose_rust_scale:'Gỉ vảy bong rời'};
const groupOrder=['contamination','moisture','loose_coating','rust','coating_defect','cosmetic','unknown'];
const groupLabels={contamination:'Chất bẩn, cặn hàng, dầu',moisture:'Ẩm ướt, đọng nước',loose_coating:'Gỉ vảy, sơn bong rời',rust:'Gỉ bề mặt',coating_defect:'Hư hỏng lớp phủ khác',cosmetic:'Lỗi hoàn thiện sơn',unknown:'Chưa có quy tắc'};
const verdictLabels={fail:'Chưa đạt',attention:'Cần xác nhận',pass:'Chưa thấy yếu tố không đạt',unassessed:'Hồ sơ cũ chưa đánh giá'};
function markers(){return currentLocations().map(l=>({id:l.id,face:l.face,u:l.u,v:l.v,status:l.status,label:classLabelsVi[l.cls]||l.cls||statuses[l.status]||'Phát hiện'}));}
function sendContext(id='#holdViewer',record=null){const h=record?.hold_snapshot||hold(),v=vessel(),mid=v?.model_id||S.shipModels[0]?.id||'';postViewer({type:'cargo:context',vessel:v?{id:v.id,name:v.name,type:v.type,model_id:mid}:(mid?{id:'default',name:'Tàu 3D',type:'',model_id:mid}:null),hold:h||{id:'illustrative'},markers:id==='#detailViewer'&&S.detail?.d.location?[{id:S.detail.d.location_id||'selected',face:S.detail.r.face,...S.detail.d.location,status:S.locations.find(l=>l.id===S.detail.d.location_id)?.status||'open',label:S.detail.d.label_vi||S.detail.d.cls}]:markers()},id);}
$('#holdViewer').onload=()=>{sendContext();postViewer({type:'cargo:face',face:S.face,focus:false});};$('#detailViewer').onload=()=>focusDetail();
window.addEventListener('message',e=>{if(!S.user||e.origin!==location.origin)return;if(e.source===$('#holdViewer').contentWindow){if(e.data?.type==='cargo:ready'){sendContext();postViewer({type:'cargo:face',face:S.face,focus:false});}if(e.data?.type==='cargo:select-face')selectFace(e.data.face,false);if(e.data?.type==='cargo:pick-hold'){const hs=vessel()?.holds||[];const found=hs.find(h=>h.model_hold_node===e.data.holdNode)||hs.find(h=>new RegExp('\\b'+e.data.holdNumber+'\\b').test((h.name||'')+' '+(h.position||'')));if(found&&found.id!==S.holdId){S.holdId=found.id;$('#holdSelect').value=found.id;contextChanged();}}if(e.data?.type==='cargo:select-marker'&&typeof e.data.id==='string'&&currentLocations().some(l=>l.id===e.data.id)){const point=currentLocations().find(l=>l.id===e.data.id);if(point)selectFace(point.face,false);guarded(()=>openLocation(e.data.id))();}}else if(e.source===$('#detailViewer').contentWindow&&e.data?.type==='cargo:ready')focusDetail();});
async function loadLocations(){const epoch=S.epoch,id=S.holdId;if(!id)return;const d=await api('/api/locations?hold_id='+encodeURIComponent(id));if(epoch!==S.epoch||id!==S.holdId)return;S.locations=d.locations||[];renderLocations();sendContext();}
function renderLocations(){const root=$('#locationsList');root.replaceChildren();const ls=currentLocations().filter(l=>l.face===S.face);if(!ls.length)root.append(node('p','Chưa có điểm đã định vị trên phiên bản bản đồ này.','small'));for(const l of ls){const b=node('button',null,'finding-item');b.dataset.locationId=l.id;const span=node('span','u '+l.u.toFixed(3)+' · v '+l.v.toFixed(3));span.append(node('small',statuses[l.status]||l.status));b.append(span);b.onclick=guarded(()=>openLocation(l.id));root.append(b);}}
async function loadHealth(){const epoch=S.epoch;const h=await api('/api/health');if(epoch!==S.epoch)return;$('#modelStatus').textContent=h.model_ready?'AI sẵn sàng · '+h.model+(h.unknown_classes?.length?' · Lớp chưa có quy tắc: '+h.unknown_classes.join(', '):''):'Chưa nạp AI ('+h.model+'). Quản trị viên chọn model trước khi quét.';}
$('#openModel').onclick=guarded(async()=>{$('#modelError').textContent='';$('#modelDialog').showModal();const epoch=S.epoch;const d=await api('/api/models');if(epoch!==S.epoch)return;$('#modelSelect').replaceChildren();for(const m of d.models||[])option($('#modelSelect'),m.name,m.label||m.name);$('#modelSelect').value=d.current||$('#modelSelect').options[0]?.value||'';if(S.user?.role&&S.user.role!=='admin'){$('#loadModel').disabled=true;$('#modelError').textContent='Chỉ quản trị viên được đổi mô hình dùng chung.';}else $('#loadModel').disabled=false;});$('#closeModel').onclick=()=>$('#modelDialog').close();
$('#loadModel').onclick=async()=>{$('#loadModel').disabled=true;try{if(!$('#modelSelect').value)throw Error('Không có trọng số trên máy chủ.');const epoch=S.epoch,f=new FormData();f.append('name',$('#modelSelect').value);await api('/api/model',{method:'POST',body:f});if(epoch!==S.epoch)return;$('#modelDialog').close();await loadHealth();}catch(e){$('#modelError').textContent=e.message;}finally{$('#loadModel').disabled=false;}};
function savedFacePreset(){return hold()?.face_presets?.[S.face]||null;}
function renderPresetOptions(preferred=''){const sel=$('#calibrationPreset'),saved=savedFacePreset(),has3D=Boolean(vessel()?.model_id);sel.replaceChildren();if(saved)option(sel,'saved','Mốc cố định đã lưu · '+(saved.label||faces[S.face]));for(const [k,p] of Object.entries(FIXED_PRESETS))option(sel,k,p.label);option(sel,'aruco','Tự nhận 4 thẻ ArUco (ID 0–3)');option(sel,'none','Thủ công / Không dùng mốc tự động');const fallback=saved?'saved':(has3D?'full':'none');const pick=preferred&&[...sel.options].some(o=>o.value===preferred)?preferred:fallback;sel.value=pick;}
async function loadImageNaturalSize(file){const url=URL.createObjectURL(file),im=new Image();try{await new Promise((res,rej)=>{im.onload=res;im.onerror=()=>rej(Error('Không đọc được ảnh.'));im.src=url;});return {im,width:im.naturalWidth,height:im.naturalHeight};}finally{URL.revokeObjectURL(url);}}
function presetSpec(mode){if(mode==='saved')return savedFacePreset();return FIXED_PRESETS[mode]||null;}
async function applyAutoCalibrationIfReady(){const file=$('#scanFile').files[0],mode=$('#calibrationPreset').value;if(!file||!hold()||mode==='none')return;const context=S.context,epoch=S.epoch,calToken=S.calibrationToken;if(mode==='aruco'){$('#calibrationStatus').textContent='Đang tìm 4 thẻ ArUco trong ảnh…';try{const fd=new FormData();fd.append('file',file);const r=await api('/api/detect-markers',{method:'POST',body:fd});if(context!==S.context||epoch!==S.epoch||calToken!==S.calibrationToken||file!==$('#scanFile').files[0])return;if(r.found){S.calibrationFile=file;S.calibration={image_points:r.image_points,map_points:r.map_points};$('#calibrationStatus').textContent='Tự động 4 thẻ ArUco (ID 0–3) · sẵn sàng quét';}else{S.calibration=null;S.calibrationFile=null;$('#calibrationStatus').textContent=r.detail||'Chưa thấy đủ 4 thẻ ArUco';}}catch(e){if(context===S.context&&epoch===S.epoch&&calToken===S.calibrationToken)$('#calibrationStatus').textContent=e.message;}return;}const spec=presetSpec(mode);if(!spec)return;try{const {width,height}=await loadImageNaturalSize(file);if(context!==S.context||epoch!==S.epoch||calToken!==S.calibrationToken||file!==$('#scanFile').files[0])return;if(width*height>25000000)return;S.calibrationFile=file;S.calibration={image_points:spec.norm_image_points.map(([nx,ny])=>[nx*width,ny*height]),map_points:spec.map_points.map(p=>[...p])};$('#calibrationStatus').textContent='Đã tự điền 4 mốc · '+(mode==='saved'?'Mốc cố định đã lưu':spec.label.replace('Tự động 4 mốc — ',''));}catch{}}
function clearCalibration(){S.calibrationToken=(S.calibrationToken||0)+1;S.calibrationFile=null;S.previewFile=null;S.calibration=null;S.points=[];S.preview=null;$('#calibrationStatus').textContent='Chưa định vị';}
$('#calibrationPreset').onchange=()=>{clearCalibration();applyAutoCalibrationIfReady();};
$('#scanFile').onchange=()=>{$('#calibrationDialog').close();clearCalibration();const f=$('#scanFile').files[0];$('#fileDescription').textContent=f?f.name+' · '+(f.size/1048576).toFixed(1)+' MB':'JPG / PNG / WEBP · Tối đa 20 MB';applyAutoCalibrationIfReady();};
$('#openCalibration').onclick=guarded(async()=>{if(!hold())throw Error('Chọn hầm trước khi đối chiếu mốc.');const f=$('#scanFile').files[0];if(!f)throw Error('Chọn ảnh trước.');if(f.size>20*1048576)throw Error('Ảnh vượt quá 20 MB.');const context=S.context,epoch=S.epoch,calToken=S.calibrationToken;const {im,width,height}=await loadImageNaturalSize(f);if(context!==S.context||epoch!==S.epoch||calToken!==S.calibrationToken||f!==$('#scanFile').files[0])return;if(width*height>25000000)throw Error('Ảnh vượt quá 25 triệu điểm ảnh.');S.preview=im;S.previewFile=f;S.points=S.calibration?.image_points?.map(p=>[...p])||[];renderCalibrationFields();drawCalibration();$('#calibrationError').textContent='';$('#calibrationDialog').showModal();});
function renderCalibrationFields(){const root=$('#calibrationFields');root.replaceChildren();for(let i=0;i<4;i++){const box=node('div',null,'calibration-point');box.append(node('strong','Mốc '+(i+1)),node('p',S.points[i]?'Ảnh: '+S.points[i].map(Math.round).join(', '):'Chưa chọn trên ảnh'));for(const [axis,idx] of [['u',0],['v',1]]){const l=node('label',axis+' (0–1)'),input=node('input');input.type='number';input.min='0';input.max='1';input.step='.001';input.id='cal-'+axis+'-'+i;input.value=S.calibration?.map_points?.[i]?.[idx]??'';l.append(input);box.append(l);}root.append(box);}}
function drawCalibration(){if(!S.preview)return;const c=$('#calibrationCanvas'),im=S.preview,scale=Math.min(1,1200/Math.max(im.naturalWidth,im.naturalHeight));c.width=Math.round(im.naturalWidth*scale);c.height=Math.round(im.naturalHeight*scale);const ctx=c.getContext('2d');ctx.drawImage(im,0,0,c.width,c.height);if(S.points.length===4){ctx.strokeStyle='#38bdf8';ctx.lineWidth=Math.max(2,c.width/400);ctx.beginPath();S.points.forEach(([x,y],i)=>i?ctx.lineTo(x*scale,y*scale):ctx.moveTo(x*scale,y*scale));ctx.closePath();ctx.stroke();}S.points.forEach(([x,y],i)=>{ctx.fillStyle='#ffcc31';ctx.beginPath();ctx.arc(x*scale,y*scale,7,0,Math.PI*2);ctx.fill();ctx.font='bold 20px sans-serif';ctx.fillStyle='#101e2a';ctx.fillText(String(i+1),x*scale+9,y*scale+5);});}
$('#calibrationCanvas').onclick=e=>{if(!S.preview||S.points.length>=4)return;const c=e.currentTarget,b=c.getBoundingClientRect();S.points.push([(e.clientX-b.left)/b.width*S.preview.naturalWidth,(e.clientY-b.top)/b.height*S.preview.naturalHeight]);const values=all('#calibrationFields input').map(i=>i.value);renderCalibrationFields();all('#calibrationFields input').forEach((i,n)=>i.value=values[n]||'');drawCalibration();};
$('#autoFillCorners').onclick=()=>{if(!S.preview)return;const spec=presetSpec($('#calibrationPreset').value)||FIXED_PRESETS.full;S.points=spec.norm_image_points.map(([nx,ny])=>[nx*S.preview.naturalWidth,ny*S.preview.naturalHeight]);S.calibration={image_points:S.points.map(p=>[...p]),map_points:spec.map_points.map(p=>[...p])};renderCalibrationFields();drawCalibration();$('#calibrationError').textContent='';};
$('#detectArucoBtn').onclick=async()=>{if(!S.previewFile)return;$('#calibrationError').textContent='Đang tìm 4 thẻ ArUco…';try{const fd=new FormData();fd.append('file',S.previewFile);const r=await api('/api/detect-markers',{method:'POST',body:fd});if(!r.found)throw Error(r.detail||'Không tìm thấy đủ 4 thẻ ArUco ID 0–3.');S.points=r.image_points.map(p=>[...p]);S.calibration={image_points:r.image_points,map_points:r.map_points};renderCalibrationFields();drawCalibration();$('#calibrationError').textContent='';}catch(e){$('#calibrationError').textContent=e.message;}};
$('#resetCalibration').onclick=()=>{S.points=[];S.calibration=null;renderCalibrationFields();drawCalibration();};$('#clearCalibration').onclick=()=>{$('#calibrationPreset').value='none';clearCalibration();$('#calibrationDialog').close();};$('#closeCalibration').onclick=()=>$('#calibrationDialog').close();
function readDialogCalibration(){if(!S.previewFile||S.previewFile!==$('#scanFile').files[0])throw Error('Ảnh đã thay đổi. Mở lại đối chiếu mốc.');if(S.points.length!==4)throw Error('Chọn đủ 4 mốc trên ảnh.');const map_points=[];for(let i=0;i<4;i++){const pair=['u','v'].map(a=>{const v=$('#cal-'+a+'-'+i).value;if(v==='')throw Error('Nhập đủ u,v của 4 mốc đã biết.');const n=Number(v);if(!Number.isFinite(n)||n<0||n>1)throw Error('Tọa độ u,v phải từ 0 đến 1.');return n;});map_points.push(pair);}return {image_points:S.points.map(p=>[...p]),map_points};}
$('#saveCalibration').onclick=()=>{try{const cal=readDialogCalibration();S.calibrationFile=S.previewFile;S.calibration=cal;$('#calibrationStatus').textContent='4 mốc — máy chủ sẽ kiểm tra khi quét';$('#calibrationDialog').close();}catch(e){$('#calibrationError').textContent=e.message;}};
$('#saveFacePreset').onclick=async()=>{try{if(!hold()||!S.preview)throw Error('Cần chọn hầm và ảnh trước.');const cal=readDialogCalibration();const norm_image_points=cal.image_points.map(([x,y])=>[x/S.preview.naturalWidth,y/S.preview.naturalHeight]);$('#saveFacePreset').disabled=true;await api('/api/holds/'+encodeURIComponent(S.holdId)+'/face-preset',json('PUT',{face:S.face,label:'Vị trí chụp cố định · '+faces[S.face],norm_image_points,map_points:cal.map_points}));await loadFleet(S.vesselId,S.holdId);S.calibrationToken=(S.calibrationToken||0)+1;renderPresetOptions('saved');S.calibrationFile=S.previewFile;S.calibration=cal;$('#calibrationStatus').textContent='Đã lưu & tự điền 4 mốc cố định cho '+faces[S.face];$('#calibrationDialog').close();}catch(e){$('#calibrationError').textContent=e.message;}finally{$('#saveFacePreset').disabled=false;}};
$('#scanButton').onclick=async()=>{if(S.busy)return;try{if(!hold())throw Error('Chọn tàu và hầm trước khi quét.');const file=$('#scanFile').files[0],conf=Number($('#confidence').value);if(!file)throw Error('Chọn ảnh cần kiểm tra.');if(file.size>20*1048576)throw Error('Ảnh vượt quá 20 MB.');if(!Number.isFinite(conf)||conf<.05||conf>.95)throw Error('Ngưỡng tin cậy từ 0.05 đến 0.95.');if(!S.calibration&&$('#calibrationPreset').value!=='none')await applyAutoCalibrationIfReady();const epoch=S.epoch,context=S.context,fd=new FormData();fd.append('file',file);fd.append('face',S.face);fd.append('conf',conf);fd.append('hold_id',S.holdId);if(S.calibration){if(S.calibrationFile!==file)throw Error('Ảnh đã thay đổi. Đối chiếu lại mốc trước khi quét.');fd.append('calibration',JSON.stringify(S.calibration));}if($('#baselineSelect').value)fd.append('baseline_id',$('#baselineSelect').value);S.busy=true;$('#scanButton').disabled=true;$('#scanStatus').textContent='Đang phân tích và lưu…';const record=await api('/api/inspections',{method:'POST',body:fd});if(epoch!==S.epoch)return;await loadHistory();if(context!==S.context)return;S.record=record;renderFindings();await loadLocations();$('#scanStatus').textContent='Đã lưu hồ sơ · '+record.count+' phát hiện.'+(record.rescan?' Đã đối chiếu; chờ xác nhận thủ công.':'');}catch(e){$('#scanStatus').textContent=e.message;}finally{S.busy=false;$('#scanButton').disabled=false;}};
function imageSummary(r){const a=assessImage(r),root=node('section',null,'image-summary verdict-'+(a.verdict||'legacy')),div=node('div');root.append(node('strong',a.coveragePct==null?'—':a.coveragePct.toFixed(1)+'%'));div.append(node('b',a.decision),node('p',a.note));if(!a.groups){div.append(node('p','% hợp khung bao / ảnh, không phải diện tích bẩn thực.'));root.append(div);return root;}const ul=node('ul',null,'group-list');for(const k of groupOrder){const g=a.groups[k];if(!g?.count)continue;ul.append(node('li',g.label_vi+': '+g.count+' vùng'+(g.counted!==g.count?' ('+g.counted+' tính vào kết luận)':'')+' · '+Number(g.coverage_pct||0).toFixed(2)+'% ảnh'+(a.areaM2?.groups?.[k]?' · ≈ '+a.areaM2.groups[k].toFixed(2)+' m²':'')));}if(ul.childElementCount)div.append(ul);div.append(node('p','Số lớn: % ảnh có chất bẩn, ẩm ướt, gỉ vảy hoặc sơn bong rời (theo mặt nạ phân đoạn). Mục tiêu: '+a.target+'. Cấp gỉ ước lượng (ISO 4628-3): '+(a.rustGrade||'—')+'. Lớp phủ ước lượng (IACS): '+(a.coatingCondition||'—')+'.'));if(a.areaM2)div.append(node('p','Vùng đã định vị ≈ '+a.areaM2.inspected_area_m2.toFixed(1)+' m²; cần xử lý ≈ '+a.areaM2.dirty_area_m2.toFixed(2)+' m²'+(a.areaM2.dirty_share_of_inspected_pct!=null?' ('+a.areaM2.dirty_share_of_inspected_pct+'% vùng đã định vị).':'.')));div.append(node('p',a.basis,'small'));root.append(div);return root;}
function findingButton(r,d){const b=node('button',null,'finding-item'+(d.counted===false?' minor':'')),text=node('span',d.label_vi||d.cls);text.append(node('small',(d.group_label?d.group_label+' · ':'')+(d.conf*100).toFixed(1)+'% tin cậy'+(typeof d.areaPct==='number'?' · '+d.areaPct.toFixed(2)+'% ảnh':'')+' · '+(d.location?'u '+d.location.u.toFixed(3)+' · v '+d.location.v.toFixed(3):'Chưa định vị')));b.append(text);b.onclick=guarded(()=>openFinding(r,d));return b;}
function renderFindings(){const root=$('#findingsList');root.replaceChildren();const r=S.record?.face===S.face&&(!S.record.hold_id||S.record.hold_id===S.holdId)?S.record:null;$('#findingCount').textContent=r?.count||0;$('#findingContext').textContent=r?r.filename+' · '+date(r.created_at):'Quét ảnh hoặc mở một hồ sơ từ Lịch sử.';if(r){root.append(imageSummary(r));if(r.rescan){const box=node('div',null,'notice');box.append(node('strong','Đối chiếu lần quét trước'),node('p','Trùng vị trí: '+(r.rescan.matched_location_ids?.length||0)+' · Chưa quan sát lại: '+(r.rescan.not_observed_location_ids?.length||0)),node('p','Không thấy lại chưa chứng minh sạch. Mở vị trí gốc để kiểm tra và xác nhận.'));for(const id of r.rescan.not_observed_location_ids||[]){const b=node('button','Xem vị trí chưa quan sát lại');b.dataset.locationId=id;b.onclick=guarded(()=>openLocation(id));box.append(b);}root.append(box);}for(const d of r.detections||[])root.append(findingButton(r,d));if(!r.count)root.append(node('p','Không có phát hiện vượt ngưỡng. Cần người kiểm tra xác nhận.','small'));}}
function filteredRecords(){return S.records.filter(r=>!S.holdId||!r.hold_id||r.hold_id===S.holdId);}
async function loadHistory(){const epoch=S.epoch,d=await api('/api/inspections');if(epoch!==S.epoch)return;S.records=d.inspections||[];renderHistory();renderReportOptions();renderBaseline();}
function renderBaseline(){const select=$('#baselineSelect'),old=select.value;select.replaceChildren();option(select,'','Lần kiểm tra mới');for(const r of filteredRecords().filter(r=>r.face===S.face&&r.map_revision===hold()?.map_revision))option(select,r.id,date(r.created_at)+' · '+r.filename);if([...select.options].some(o=>o.value===old))select.value=old;}
function renderHistory(){const root=$('#historyRows');root.replaceChildren();const legacyCount=S.records.filter(r=>!r.hold_id).length;$('#clearLegacyHistory').disabled=!legacyCount;$('#clearLegacyHistory').textContent=legacyCount?'Xóa '+legacyCount+' hồ sơ cũ chưa gắn hầm':'Xóa hồ sơ cũ chưa gắn hầm';const rs=filteredRecords();$('#historyEmpty').hidden=rs.length>0;for(const r of rs){const card=node('article',null,'history-card'),im=node('img',null,'thumbnail');im.src='/api/inspections/'+encodeURIComponent(r.id)+'/image';im.alt=r.filename;im.loading='lazy';const body=node('div');body.append(node('strong',r.filename),node('p',date(r.created_at)),node('p',(faces[r.face]||'—')+' · '+r.count+' phát hiện'+(!r.hold_id?' · Hồ sơ cũ chưa gắn hầm':'')));const actions=node('div',null,'row');const b=node('button','Mở kết quả');b.type='button';b.onclick=guarded(async()=>{const epoch=S.epoch,ctx=S.context,token=++S.detailToken,r2=await getRecord(r.id);if(!S.user||epoch!==S.epoch||ctx!==S.context||token!==S.detailToken)return;if(r2.hold_id&&r2.hold_id!==S.holdId)chooseHold(r2.hold_id);S.record=r2;selectFace(r2.face);setTab('home');renderFindings();});const bDel=node('button','Xóa','danger');bDel.type='button';bDel.onclick=guarded(async()=>{if(!window.confirm('Xóa bản ghi quét "'+r.filename+'"?'))return;await api('/api/inspections/'+encodeURIComponent(r.id),{method:'DELETE'});if(S.record?.id===r.id){S.record=null;renderFindings();}await Promise.all([loadHistory(),loadLocations()]);notice('Đã xóa bản ghi "'+r.filename+'".');});actions.append(b,bDel);body.append(actions);card.append(im,body);root.append(card);}renderBaseline();}
async function getRecord(id){return api('/api/inspections/'+encodeURIComponent(id));}
function chooseHold(id){const v=S.vessels.find(v=>v.holds?.some(h=>h.id===id));if(v){S.vesselId=v.id;$('#vesselSelect').value=v.id;populateHolds(id);}}
$('#refreshHistory').onclick=guarded(loadHistory);
$('#clearLegacyHistory').onclick=guarded(async()=>{const legacyCount=S.records.filter(r=>!r.hold_id).length;if(!legacyCount)return;if(!window.confirm('Xóa toàn bộ '+legacyCount+' hồ sơ cũ chưa gắn hầm? Thao tác này không thể hoàn tác.'))return;const res=await api('/api/inspections/legacy',{method:'DELETE'});if(S.record&&!S.record.hold_id){S.record=null;renderFindings();}await loadHistory();notice('Đã xóa '+res.deleted_count+' hồ sơ cũ chưa gắn hầm.');});
function renderReportOptions(){const s=$('#reportSelect'),old=s.value;s.replaceChildren();option(s,'','Chọn hồ sơ');for(const r of filteredRecords())option(s,r.id,date(r.created_at)+' · '+r.filename);if([...s.options].some(o=>o.value===old))s.value=old;S.report=null;$('#reportBody').replaceChildren();reportButtons(false);}
function reportButtons(enabled){for(const id of ['#downloadCSV','#downloadJSON','#printReport'])$(id).disabled=!enabled;}
$('#reportSelect').onchange=guarded(async()=>{const id=$('#reportSelect').value;if(!id){S.report=null;$('#reportBody').replaceChildren();reportButtons(false);return;}const epoch=S.epoch,r=await getRecord(id);if(epoch!==S.epoch||$('#reportSelect').value!==id)return;S.report=r;const root=$('#reportBody');root.replaceChildren(node('h2',r.filename),node('p',date(r.created_at)+' · '+faces[r.face]),imageSummary(r));for(const d of r.detections||[])root.append(findingButton(r,d));reportButtons(true);});
function exportFile(name,body,type){const url=URL.createObjectURL(new Blob([body],{type})),a=node('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
const BLOCKING_GROUPS=new Set(['contamination','moisture','loose_coating']);
const GROUP_ACTIONS={contamination:'Quét, rửa nước ngọt, tẩy dầu/cặn hàng cũ.',moisture:'Làm khô hầm, kiểm tra rò rỉ nắp hầm/ống/két.',loose_coating:'Cạo bỏ gỉ vảy và sơn bong rời, quét sạch.',rust:'Kiểm tra trực tiếp độ bám chắc; cạo nếu bong rời.',coating_defect:'Ghi nhận theo dõi; xử lý nếu bong rời.',cosmetic:'Chỉ ghi nhận thẩm mỹ, không chặn nhận hàng.',unknown:'Giám định viên xác minh trực tiếp tại hiện trường.'};
const CLASS_GROUP={oil_marks:'contamination',water_marks:'contamination',cargo_residue:'contamination',debris:'contamination',dust_dirt:'contamination',stain:'contamination',wet_area_water:'moisture',paint_peeling:'loose_coating',paint_flaking:'loose_coating',loose_rust_scale:'loose_coating',peel_off:'loose_coating',flaking:'loose_coating',surface_rust:'rust',rust:'rust',paint_blistering:'coating_defect',paint_crack:'coating_defect',paint_damage:'coating_defect',paint_scratches:'coating_defect',paint_sagging:'cosmetic',paint_orange_peel:'cosmetic',paint_pinholes:'cosmetic',paint_solvent_pop:'cosmetic',paint_dust_nibs:'cosmetic',paint_fisheye:'cosmetic'};
const REPORT_DISCLAIMER='Báo cáo được AI tổng hợp từ kết quả nhận diện ảnh nhằm hỗ trợ công tác giám định; người kiểm tra phải xác minh trực tiếp tại hiện trường. Tài liệu này không phải chứng nhận vệ sinh hầm hàng.';
function slugVi(s,fallback='KhongRo'){const clean=String(s||'').normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d').replace(/Đ/g,'D').replace(/[^a-zA-Z0-9]+/g,'-').replace(/^-+|-+$/g,'');return clean.slice(0,40)||fallback;}
function stampNow(){const d=new Date(),p=n=>String(n).padStart(2,'0');return d.getFullYear()+'-'+p(d.getMonth()+1)+'-'+p(d.getDate())+'_'+p(d.getHours())+p(d.getMinutes());}
function statsVerdictSummary(d,activeFace=$('#filterFace')?.value||''){
  if(!d||!d.inspection_count)return {code:'CHUA-CO-DL',tone:'empty',title:'CHƯA CÓ DỮ LIỆU KIỂM TRA TRONG BỘ LỌC HIỆN TẠI',detail:'Hãy chụp/quét ảnh bề mặt hầm hoặc mở rộng bộ lọc ngày và mặt hầm.'};
  const blocking=(d.by_group?.contamination||0)+(d.by_group?.moisture||0)+(d.by_group?.loose_coating||0);
  const failImgs=d.verdicts?.fail||0,attImgs=d.verdicts?.attention||0,openLoc=d.status_counts?.open||0,treatedLoc=d.status_counts?.treated||0;
  const unscanned=activeFace?[]:Object.keys(faces).filter(f=>!(d.inspections_by_face?.[f]>0));
  if(failImgs>0)return {code:'CHUA-DAT',tone:'fail',title:'CẢNH BÁO: CHƯA ĐẠT CHUẨN GRAIN CLEAN',detail:'Phát hiện '+failImgs+' ảnh chưa đạt · '+blocking+' vùng thuộc nhóm chặn vệ sinh · '+openLoc+' vị trí còn tồn tại.'};
  if(attImgs>0||openLoc>0||treatedLoc>0||unscanned.length>0)return {code:'CAN-XAC-NHAN',tone:'warn',title:'CẦN XÁC NHẬN HIỆN TRƯỜNG / KIỂM TRA BỔ SUNG',detail:'Có '+attImgs+' ảnh cần giám định viên xác nhận · '+openLoc+' vị trí mở · '+treatedLoc+' vị trí chờ quét lại'+(unscanned.length?' · Chưa quét đủ 5 mặt hầm.':'.')};
  return {code:'SO-BO-DAT',tone:'pass',title:activeFace?('ĐÃ QUÉT '+(faces[activeFace]||activeFace).toUpperCase()+' — CHƯA THẤY YẾU TỐ CHẶN GRAIN CLEAN'):'ĐÃ QUÉT ĐỦ 5 MẶT — CHƯA THẤY YẾU TỐ CHẶN GRAIN CLEAN',detail:'Tất cả ảnh đã quét chưa phát hiện yếu tố chặn vệ sinh. Vẫn cần giám định viên xác minh mùi, khe khuất và độ khô thực tế.'};
}
function smartFileName(prefix,ext,verdictCode='',faceOverride=''){
  const vName=slugVi(vessel()?.name,'TatCaTau'),hName=slugVi(hold()?.name,'TatCaHam');
  const fKey=faceOverride||$('#filterFace').value,fName=fKey?slugVi(faces[fKey]||fKey):'5MatHam';
  const parts=[prefix,vName,hName,fName];if(verdictCode)parts.push(verdictCode);parts.push(stampNow());
  return parts.join('_')+'.'+ext;
}
function escHtml(s){return String(s??'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
$('#downloadJSON').onclick=()=>{if(!S.report)return;const r=S.report,a=assessImage(r),v=vessel(),h=hold();const code=a.verdict==='fail'?'CHUA-DAT':a.verdict==='attention'?'CAN-XAC-NHAN':'SO-BO-DAT';exportFile(smartFileName('HoSoAnh', 'json', code, r.face),JSON.stringify({exported_at:new Date().toISOString(),vessel:v?{id:v.id,name:v.name,type:v.type}:null,hold:h?{id:h.id,name:h.name,position:h.position,length:h.length,width:h.width,height:h.height}:null,inspection:r,image_assessment:a,disclaimer:REPORT_DISCLAIMER},null,2),'application/json');};
const csv=v=>'"'+String(v??'').replace(/^[=+@\-\t\r]/,"'$&").replaceAll('"','""')+'"';
function toCsvText(rows){return '\uFEFF'+rows.map(row=>row.map(csv).join(',')).join('\r\n');}
$('#downloadCSV').onclick=()=>{const r=S.report;if(!r)return;const a=assessImage(r),v=vessel(),h=hold();const code=a.verdict==='fail'?'CHUA-DAT':a.verdict==='attention'?'CAN-XAC-NHAN':'SO-BO-DAT';const rows=[['HỒ SƠ KIỂM TRA ẢNH ĐƠN LẺ — CHUẨN GRAIN CLEAN'],['Tàu',v?.name||'—','Hầm',h?.name||r.hold_id||'—','Bề mặt',faces[r.face]||r.face],['Tệp ảnh',r.filename,'Thời gian chụp/quét',date(r.created_at),'Kết luận ảnh',a.decision],['% Diện tích lỗi chặn',a.coveragePct!=null?a.coveragePct.toFixed(2)+'%':'—','Cấp gỉ (ISO 4628-3)',a.rustGrade||'—','Tình trạng sơn (IACS)',a.coatingCondition||'—'],[],['STT','Loại khuyết tật','Nhóm vệ sinh','Chặn Grain clean','Độ tin cậy (%)','% Diện tích ảnh','Diện tích (m²)','Nguồn đo','Mức độ','Tính vào kết luận','Tọa độ u','Tọa độ v','Mã vị trí'],...(r.detections||[]).map((d,i)=>[i+1,d.label_vi||classLabelsVi[d.cls]||d.cls,d.group_label||groupLabels[d.group]||'',BLOCKING_GROUPS.has(d.group||CLASS_GROUP[d.cls])?'CÓ (Chặn)':'Không',d.conf!=null?(d.conf*100).toFixed(1):'',d.areaPct!=null?Number(d.areaPct).toFixed(3):'',d.area_m2!=null?Number(d.area_m2).toFixed(3):'',d.area_source==='mask'?'Mặt nạ phân đoạn':'Khung bao',d.severity??'',d.counted===false?'Không (<0.02%)':'Có',d.location?.u!=null?d.location.u.toFixed(4):'',d.location?.v!=null?d.location.v.toFixed(4):'',d.location_id||'']),[],['Lưu ý pháp lý',REPORT_DISCLAIMER]];exportFile(smartFileName('HoSoAnh','csv',code,r.face),toCsvText(rows),'text/csv;charset=utf-8');};
$('#printReport').onclick=()=>window.print();
$('#printStatsAll').onclick=()=>window.print();
function metric(label,value,sub='',tone=''){const n=node('div',null,'kpi'+(tone?' tone-'+tone:''));n.append(node('strong',String(value??0)),node('span',label));if(sub)n.append(node('small',sub));return n;}
function toneForKey(kind,key){
  if(kind==='verdict')return key==='fail'?'fail':key==='attention'?'warn':key==='pass'?'pass':'muted';
  if(kind==='group')return BLOCKING_GROUPS.has(key)?'fail':(key==='rust'||key==='coating_defect')?'warn':'muted';
  if(kind==='class'){const g=CLASS_GROUP[key];return BLOCKING_GROUPS.has(g)?'fail':(g==='rust'||g==='coating_defect')?'warn':g==='cosmetic'?'muted':'';}
  return '';
}
function bars(title,values,labels={},opts={}){
  const root=node('section',null,'card');root.append(node('h3',title));
  const entries=Object.entries(values||{});
  if(!entries.length){root.append(node('p','Chưa có dữ liệu.','small'));return root;}
  const sorted=opts.sort?entries.sort((a,b)=>b[1]-a[1]):entries;
  const total=sorted.reduce((s,[,v])=>s+Number(v||0),0);
  const max=Math.max(1,...sorted.map(([,v])=>Number(v||0)));
  const active=opts.collapseZero&&total>0?sorted.filter(([,v])=>v>0):sorted;
  const zeros=opts.collapseZero&&total>0?sorted.filter(([,v])=>!v):[];
  for(const [key,value] of active){
    const row=node('div',null,'bar-row'),track=node('div',null,'bar-track'),tone=toneForKey(opts.kind,key),fill=node('div',null,'bar-fill'+(tone?' tone-'+tone:''));
    fill.style.width=(100*value/max)+'%';track.append(fill);
    const pct=total>0&&value>0?' ('+Math.round(100*value/total)+'%)':'';
    const extra=opts.subValue?opts.subValue(key,value):'';
    const lbl=(labels[key]||key)+(opts.kind==='group'&&BLOCKING_GROUPS.has(key)?' [Chặn]':'')+(extra||pct);
    row.append(node('span',lbl),track,node('strong',String(value)));
    root.append(row);
  }
  if(zeros.length){
    const det=node('details',null,'zero-details');
    det.append(node('summary','Ẩn '+zeros.length+' mục không phát hiện (0)'),node('p',zeros.map(([k])=>labels[k]||k).join(' · '),'small'));
    root.append(det);
  }
  return root;
}
function buildHoldMapCard(d){
  const card=node('section',null,'card');
  const head=node('div',null,'heading');
  head.append(node('h3','Sơ đồ 5 mặt hầm (chạm để lọc)'));
  const curFilter=$('#filterFace').value;
  if(curFilter){const rst=node('button','Xem cả 5 mặt');rst.type='button';rst.onclick=()=>{$('#filterFace').value='';guarded(loadStats)();};head.append(rst);}
  card.append(head);
  const grid=node('div',null,'hold-cross');
  for(const f of ['fore','port','floor','starboard','aft']){
    const scans=d.inspections_by_face?.[f]||0,defs=d.by_face?.[f]||0,outside=Boolean(curFilter&&curFilter!==f);
    const cls=outside?'face-outside':scans===0?'face-unscanned':defs===0?'face-clean':defs>=3?'face-danger':'face-warn';
    const btn=node('button',null,'face-tile pos-'+f+' '+cls+(curFilter===f?' active-filter':''));
    btn.type='button';
    btn.append(node('strong',faces[f]),node('small',outside?'Ngoài bộ lọc':scans===0?'Chưa quét':defs+' lỗi · '+scans+' ảnh'));
    btn.onclick=()=>{$('#filterFace').value=$('#filterFace').value===f?'':f;guarded(loadStats)();};
    grid.append(btn);
  }
  const unscanned=curFilter?[]:Object.keys(faces).filter(f=>!(d.inspections_by_face?.[f]>0));
  card.append(grid,node('p',curFilter?'Đang lọc riêng bề mặt: '+faces[curFilter]+' (bấm "Xem cả 5 mặt" để kiểm tra độ phủ toàn hầm).':unscanned.length?'Điểm mù chưa có ảnh quét: '+unscanned.map(f=>faces[f]).join(', ')+'.':'Đã có ảnh kiểm tra trên cả 5 mặt hầm.','small'));
  return card;
}
function buildProgressAndActionsCard(d){
  const card=node('section',null,'card');
  card.append(node('h3','Tiến độ xử lý & Khuyến nghị ưu tiên'));
  const open=d.status_counts?.open||0,treated=d.status_counts?.treated||0,clean=d.status_counts?.confirmed_clean||0,tot=open+treated+clean;
  const track=node('div',null,'progress-track');
  if(tot>0){
    for(const [cnt,cls] of [[open,'seg-open'],[treated,'seg-treated'],[clean,'seg-clean']]){
      if(!cnt)continue;const seg=node('div',null,'progress-seg '+cls);seg.style.width=(100*cnt/tot)+'%';track.append(seg);
    }
  }
  const leg=node('div',null,'progress-legend');
  for(const [lbl,cnt,col] of [['Còn tồn tại',open,'#d92d20'],['Chờ kiểm tra lại',treated,'#dc6803'],['Đã xác nhận sạch',clean,'#079455']]){
    const item=node('span'),dot=node('i',null,'legend-dot');dot.style.background=col;item.append(dot,document.createTextNode(lbl+': '+cnt));leg.append(item);
  }
  card.append(track,leg);
  const actions=[];
  for(const g of ['contamination','moisture','loose_coating','rust','coating_defect']){
    const c=d.by_group?.[g]||0;if(c>0)actions.push((groupLabels[g]||g)+' ('+c+'): '+GROUP_ACTIONS[g]);
  }
  const unscanned=Object.keys(faces).filter(f=>!(d.inspections_by_face?.[f]>0));
  if(!$('#filterFace').value&&unscanned.length)actions.push('Kiểm tra bổ sung mặt chưa chụp: '+unscanned.map(f=>faces[f]).join(', ')+'.');
  if(actions.length){const ul=node('ul',null,'small');for(const a of actions)ul.append(node('li',a));card.append(ul);}
  else card.append(node('p','Chưa có hạng mục tồn đọng cần xử lý khẩn cấp trong bộ lọc này.','small'));
  return card;
}
async function loadStats(){
  if(!S.user)return;
  const epoch=S.epoch,ctx=S.context,queryToken=S.statsToken=(S.statsToken||0)+1,q=new URLSearchParams();
  if(S.holdId)q.set('hold_id',S.holdId);
  if($('#filterFace').value)q.set('face',$('#filterFace').value);
  for(const [id,key,end] of [['#filterStart','start',false],['#filterEnd','end',true]]){const v=$(id).value;if(v)q.set(key,new Date(v+(end?'T23:59:59.999':'T00:00:00')).toISOString());}
  if(q.has('start')&&q.has('end')&&q.get('start')>q.get('end'))throw Error('Ngày bắt đầu phải trước ngày kết thúc.');
  const d=await api('/api/statistics?'+q);
  if(epoch!==S.epoch||ctx!==S.context||queryToken!==S.statsToken)return;
  S.lastStats=d;
  clearAiReport();
  const activeFace=$('#filterFace').value,root=$('#statsBody'),verdict=statsVerdictSummary(d,activeFace);
  const banner=node('section',null,'stats-banner tone-'+verdict.tone);
  banner.append(node('strong',verdict.title),node('p',verdict.detail));
  const scannedFaceCount=Object.keys(faces).filter(f=>d.inspections_by_face?.[f]>0).length;
  const blocking=(d.by_group?.contamination||0)+(d.by_group?.moisture||0)+(d.by_group?.loose_coating||0);
  const openLoc=d.status_counts?.open||0,treatedLoc=d.status_counts?.treated||0,cleanLoc=d.status_counts?.confirmed_clean||0;
  const cleanPct=d.location_count>0?Math.round(100*cleanLoc/d.location_count):0;
  const k=node('div',null,'kpis');
  k.append(
    metric('Lượt kiểm tra',d.inspection_count,(activeFace?'Đang lọc: '+faces[activeFace]:'Đã phủ '+scannedFaceCount+'/5 mặt')+' · '+(d.verdicts?.fail||0)+' ảnh chưa đạt',(d.verdicts?.fail||0)>0?'fail':''),
    metric('Lượt phát hiện (có thể lặp)',d.detection_count,blocking+' vùng thuộc nhóm chặn Grain clean',blocking>0?'fail':d.detection_count>0?'warn':'pass'),
    metric('Vị trí đã định vị',d.location_count,'Còn mở: '+openLoc+' · Chờ quét lại: '+treatedLoc,openLoc>0?'fail':treatedLoc>0?'warn':''),
    metric('Đã xác nhận sạch',cleanLoc,d.location_count?('Hoàn thành '+cleanPct+'% ('+cleanLoc+'/'+d.location_count+')'):'Chưa có vị trí định vị','pass')
  );
  const overview=node('div',null,'stats-overview-grid');
  overview.append(buildHoldMapCard(d),buildProgressAndActionsCard(d));
  const charts=node('div',null,'charts');
  charts.append(
    bars('Kết luận vệ sinh theo ảnh',d.verdicts,verdictLabels,{kind:'verdict'}),
    bars('Theo nhóm vệ sinh',d.by_group,groupLabels,{kind:'group',sort:true,collapseZero:true}),
    bars('Theo loại',d.by_class,classLabelsVi,{kind:'class',sort:true,collapseZero:true}),
    bars('Theo bề mặt',d.by_face,faces,{sort:true,subValue:(f)=>(' ('+(d.inspections_by_face?.[f]||0)+' ảnh)')})
  );
  root.replaceChildren(banner,k,overview,charts,node('h2','Vị trí xuất hiện lặp lại ('+(d.recurring_locations?.length||0)+')'));
  if(d.recurring_locations?.length){
    const recGrid=node('div',null,'recurring-grid');
    for(const l of d.recurring_locations){
      const g=CLASS_GROUP[l.cls]||'',isBlock=BLOCKING_GROUPS.has(g);
      const b=node('button',null,'recurring-card'+(isBlock?' tone-fail':''));b.type='button';
      const head=node('div',null,'recurring-head');
      head.append(node('strong',classLabelsVi[l.cls]||l.cls||'Phát hiện lặp lại'),node('span',l.occurrence_count+' lượt','pill '+(isBlock?'pill-fail':'pill-warn')));
      b.append(head,node('span',faces[l.face]+' · Tọa độ u '+l.u.toFixed(3)+' / v '+l.v.toFixed(3),'small'),node('span',isBlock?'Nhóm chặn Grain clean — ưu tiên xử lý & quét lại':'Cần kiểm tra xác nhận tại hiện trường','pill '+(isBlock?'pill-fail':'pill-info')));
      b.onclick=guarded(()=>openLocation(l.id));
      recGrid.append(b);
    }
    root.append(recGrid);
  }else root.append(node('p','Chưa có vị trí nào tái phát hiện từ 2 lượt kiểm tra trở lên.','small'));
  root.append(node('p','Số lượt phát hiện không phải số vết bẩn duy nhất. Ghép vị trí phụ thuộc hiệu chuẩn. Xác nhận sạch do người kiểm tra; AI tái phát hiện có thể mở lại để đối chiếu.','small'));
}
$('#applyFilters').onclick=guarded(loadStats);
function setQuickRange(days,btnId){
  all('.quick-range-bar button').forEach(b=>b.classList.toggle('active',b.id===btnId));
  if(days==null){$('#filterStart').value='';$('#filterEnd').value='';}
  else{
    const now=new Date(),start=new Date(now);start.setDate(now.getDate()-days);
    const fmt=dt=>dt.getFullYear()+'-'+String(dt.getMonth()+1).padStart(2,'0')+'-'+String(dt.getDate()).padStart(2,'0');
    $('#filterStart').value=fmt(start);$('#filterEnd').value=fmt(now);
  }
  guarded(loadStats)();
}
$('#rangeToday').onclick=()=>setQuickRange(0,'rangeToday');
$('#range7d').onclick=()=>setQuickRange(7,'range7d');
$('#range30d').onclick=()=>setQuickRange(30,'range30d');
$('#rangeAll').onclick=()=>setQuickRange(null,'rangeAll');

async function ensureStatsLoaded(){if(!S.lastStats)await loadStats();return S.lastStats;}
function scopeMetaStrings(){
  const v=vessel(),h=hold(),f=$('#filterFace').value;
  const dims=h&&[h.length,h.width,h.height].some(x=>typeof x==='number')?[h.length??'—',h.width??'—',h.height??'—'].join(' × ')+' m':'Chưa khai báo';
  const range=($('#filterStart').value||$('#filterEnd').value)?(($('#filterStart').value||'Từ đầu')+' → '+($('#filterEnd').value||'Hiện tại')):'Toàn bộ thời gian';
  return {vesselName:v?.name||'Chưa chọn tàu',vesselType:v?.type||'—',holdName:h?.name||'Tất cả hầm',holdPos:h?.position||'—',dims,area:h?.area?h.area+' m²':'—',volume:h?.volume?h.volume+' m³':'—',faceLabel:f?(faces[f]||f):'Tất cả 5 bề mặt',range,inspector:S.user?.username||'—',exportedAt:new Date().toLocaleString('vi-VN')};
}
$('#exportStatsCsv').onclick=guarded(async()=>{
  const d=await ensureStatsLoaded();if(!d)return;
  const m=scopeMetaStrings(),vd=statsVerdictSummary(d),aiTxt=$('#aiReportText').value.trim();
  const rows=[
    ['BÁO CÁO THỐNG KÊ KIỂM TRA VỆ SINH HẦM HÀNG (CHUẨN GRAIN CLEAN)'],
    ['Tàu',m.vesselName,'Loại tàu',m.vesselType,'Hầm hàng',m.holdName,'Vị trí hầm',m.holdPos],
    ['Kích thước (D×R×C)',m.dims,'Diện tích',m.area,'Dung tích',m.volume,'Bề mặt lọc',m.faceLabel],
    ['Khoảng thời gian',m.range,'Người xuất',m.inspector,'Thời điểm xuất',m.exportedAt],
    ['KẾT LUẬN TỔNG HỢP',vd.title,vd.detail],
    [],
    ['I. CHỈ SỐ TỔNG HỢP (KPI)','Số lượng','Ghi chú'],
    ['Tổng lượt quét ảnh',d.inspection_count,''],
    ['Ảnh CHƯA ĐẠT (Fail)',d.verdicts?.fail||0,'Phát hiện yếu tố chặn Grain clean'],
    ['Ảnh CẦN XÁC NHẬN (Attention)',d.verdicts?.attention||0,'Có gỉ bề mặt hoặc hư hỏng sơn cần kiểm tra trực tiếp'],
    ['Ảnh Chưa thấy lỗi (Pass)',d.verdicts?.pass||0,'Chưa phát hiện yếu tố chặn trên ảnh'],
    ['Tổng lượt phát hiện khuyết tật',d.detection_count,'Có thể lặp qua nhiều lần chụp'],
    ['Tổng vị trí đã định vị trên hầm',d.location_count,''],
    ['Vị trí CÒN TỒN TẠI (Open)',d.status_counts?.open||0,'Cần vệ sinh / khắc phục'],
    ['Vị trí ĐÃ XỬ LÝ — CHỜ KIỂM TRA LẠI',d.status_counts?.treated||0,'Cần chụp/kiểm tra đối chiếu'],
    ['Vị trí ĐÃ XÁC NHẬN SẠCH',d.status_counts?.confirmed_clean||0,'Đã được người kiểm tra xác nhận'],
    [],
    ['II. ĐỘ PHỦ & MẬT ĐỘ LỖI THEO 5 MẶT HẦM','Số ảnh đã quét','Số phát hiện','Trạng thái bề mặt'],
    ...Object.keys(faces).map(f=>{const af=$('#filterFace').value,sc=d.inspections_by_face?.[f]||0,df=d.by_face?.[f]||0;return [faces[f],sc,df,(af&&af!==f)?'Ngoài bộ lọc hiện tại':sc===0?'CHƯA QUÉT (Điểm mù)':df===0?'Đã quét — 0 phát hiện':'Có '+df+' phát hiện'];}) ,
    [],
    ['III. PHÂN TÍCH THEO NHÓM VỆ SINH','Số phát hiện','Chặn Grain clean','Khuyến nghị xử lý'],
    ...groupOrder.map(g=>[groupLabels[g]||g,d.by_group?.[g]||0,BLOCKING_GROUPS.has(g)?'CÓ (Chặn)':'Không',GROUP_ACTIONS[g]||'']),
    [],
    ['IV. CHI TIẾT THEO LOẠI KHUYẾT TẬT','Mã lớp','Số phát hiện','Nhóm vệ sinh'],
    ...Object.entries(d.by_class||{}).sort((a,b)=>b[1]-a[1]).map(([cls,cnt])=>[classLabelsVi[cls]||cls,cls,cnt,groupLabels[CLASS_GROUP[cls]]||'']),
    [],
    ['V. DANH SÁCH VỊ TRÍ TÁI DIỄN / ĐÃ ĐỊNH VỊ'],
    ['Mặt hầm','Loại phát hiện','Tọa độ u','Tọa độ v','Số lượt xuất hiện','Trạng thái hiện tại','Mã vị trí'],
    ...(d.recurring_locations||[]).map(l=>{const locObj=S.locations.find(x=>x.id===l.id);return [faces[l.face]||l.face,classLabelsVi[l.cls]||l.cls,l.u.toFixed(4),l.v.toFixed(4),l.occurrence_count,statuses[locObj?.status]||locObj?.status||'Đang theo dõi',l.id];}),
  ];
  if(aiTxt)rows.push([],['VI. BÁO CÁO NHẬN ĐỊNH TỔNG HỢP (AI / GIÁM ĐỊNH VIÊN)'],[aiTxt]);
  rows.push([],['MIỄN TRỪ TRÁCH NHIỆM',REPORT_DISCLAIMER]);
  exportFile(smartFileName('ThongKe-Excel','csv',vd.code),toCsvText(rows),'text/csv;charset=utf-8');
});

async function exportFullDossierHtml(){
  const d=await ensureStatsLoaded();if(!d)return;
  const m=scopeMetaStrings(),vd=statsVerdictSummary(d),aiTxt=$('#aiReportText').value.trim(),aiMeta=$('#aiReportMeta').textContent.trim();
  const toneColor=vd.tone==='fail'?['#fef3f2','#d92d20','#b42318']:vd.tone==='warn'?['#fffaeb','#dc6803','#b54708']:vd.tone==='pass'?['#ecfdf3','#079455','#067647']:['#f8fafc','#64748b','#334155'];
  const activeFace=$('#filterFace').value;
  const faceRows=Object.keys(faces).map(f=>{const sc=d.inspections_by_face?.[f]||0,df=d.by_face?.[f]||0;const st=(activeFace&&activeFace!==f)?'<span style="color:#64748b">Ngoài bộ lọc hiện tại</span>':sc===0?'<b style="color:#b54708">Chưa quét (Điểm mù)</b>':df===0?'<span style="color:#067647">Đã quét · 0 phát hiện</span>':'<b style="color:#b42318">'+df+' phát hiện</b>';return '<tr><td>'+escHtml(faces[f])+'</td><td style="text-align:center">'+sc+'</td><td style="text-align:center">'+df+'</td><td>'+st+'</td></tr>';}).join('');
  const groupRows=groupOrder.filter(g=>(d.by_group?.[g]||0)>0||BLOCKING_GROUPS.has(g)).map(g=>{const cnt=d.by_group?.[g]||0,blk=BLOCKING_GROUPS.has(g);return '<tr><td><b>'+escHtml(groupLabels[g]||g)+'</b></td><td style="text-align:center;font-weight:700;color:'+(cnt>0&&blk?'#b42318':'#1e293b')+'">'+cnt+'</td><td style="text-align:center">'+(blk?'<span class="tag tag-red">CÓ (Chặn)</span>':'Không')+'</td><td>'+escHtml(GROUP_ACTIONS[g]||'')+'</td></tr>';}).join('');
  const classEntries=Object.entries(d.by_class||{}).sort((a,b)=>b[1]-a[1]);
  const classRows=classEntries.length?classEntries.map(([cls,cnt])=>'<tr><td>'+escHtml(classLabelsVi[cls]||cls)+'</td><td>'+escHtml(groupLabels[CLASS_GROUP[cls]]||'—')+'</td><td style="text-align:center"><b>'+cnt+'</b></td></tr>').join(''):'<tr><td colspan="3" style="text-align:center;color:#64748b">Chưa có phát hiện nào.</td></tr>';
  const recRows=(d.recurring_locations||[]).length?d.recurring_locations.map((l,i)=>'<tr><td style="text-align:center">'+(i+1)+'</td><td>'+escHtml(faces[l.face]||l.face)+'</td><td><b>'+escHtml(classLabelsVi[l.cls]||l.cls)+'</b></td><td style="text-align:center">u='+l.u.toFixed(3)+', v='+l.v.toFixed(3)+'</td><td style="text-align:center"><b>'+l.occurrence_count+' lượt</b></td></tr>').join(''):'<tr><td colspan="5" style="text-align:center;color:#64748b">Không có vị trí tái diễn (>= 2 lượt).</td></tr>';
  const aiSection=aiTxt?'<section class="sec"><h2>5. Báo cáo tổng hợp & Nhận định chi tiết</h2>'+(aiMeta?'<p class="muted">'+escHtml(aiMeta)+'</p>':'')+'<div class="ai-prose">'+escHtml(aiTxt)+'</div></section>':'';
  const doc='<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Biên bản hỗ trợ kiểm tra vệ sinh hầm hàng — '+escHtml(m.vesselName)+' - '+escHtml(m.holdName)+'</title><style>'
    +'@page{size:A4;margin:14mm}body{font-family:"Segoe UI",Roboto,Arial,sans-serif;color:#102a43;background:#f1f5f9;margin:0;padding:20px;line-height:1.5}'
    +'.sheet{max-width:900px;margin:0 auto;background:#fff;padding:28px 34px;border-radius:8px;box-shadow:0 2px 12px rgba(0,0,0,.08)}'
    +'.top-bar{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:2px solid #163447;padding-bottom:12px;margin-bottom:16px;gap:12px;flex-wrap:wrap}'
    +'h1{font-size:20px;margin:0 0 4px;color:#163447;text-transform:uppercase}h2{font-size:15px;color:#163447;border-left:4px solid #1b8390;padding-left:8px;margin:20px 0 8px}'
    +'.muted{font-size:12px;color:#486581;margin:2px 0}.btn-print{background:#163447;color:#fff;border:0;padding:8px 14px;border-radius:6px;cursor:pointer;font-weight:600}'
    +'.verdict-box{background:'+toneColor[0]+';border:1px solid '+toneColor[1]+';border-left:6px solid '+toneColor[1]+';padding:12px 16px;border-radius:6px;margin:14px 0}'
    +'.verdict-box strong{color:'+toneColor[2]+';font-size:15px;display:block}'
    +'table{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0}th,td{border:1px solid #cbd5e1;padding:7px 9px;text-align:left;vertical-align:top}th{background:#f1f5f9;color:#163447}'
    +'.kpi-row{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}.kpi-box{border:1px solid #cbd5e1;border-top:3px solid #1b8390;border-radius:6px;padding:10px;text-align:center}.kpi-box b{font-size:22px;display:block;color:#163447}.kpi-box span{font-size:12px;color:#486581}'
    +'.tag{display:inline-block;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:700}.tag-red{background:#fee4e2;color:#b42318}'
    +'.ai-prose{white-space:pre-wrap;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;padding:14px;font-size:13px}'
    +'.sigs{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:26px;text-align:center;font-size:13px}.sig-space{height:65px}'
    +'.disclaimer{margin-top:22px;padding:10px 12px;background:#fff8eb;border:1px solid #f59e0b;border-radius:6px;font-size:12px;color:#78350f}'
    +'@media print{body{background:#fff;padding:0}.sheet{box-shadow:none;padding:0;max-width:none}.no-print{display:none!important}tr,.kpi-box,.sigs{break-inside:avoid}}'
    +'@media(max-width:640px){.kpi-row,.sigs{grid-template-columns:1fr 1fr}.sheet{padding:16px}}'
    +'</style></head><body><div class="sheet">'
    +'<div class="top-bar"><div><h1>Biên bản tổng hợp kiểm tra vệ sinh hầm hàng</h1><p class="muted">Tiêu chuẩn tham chiếu: <b>Grain Clean</b> · Mã hồ sơ xuất: '+escHtml(stampNow())+'</p></div><button class="btn-print no-print" onclick="window.print()">In / Lưu thành PDF</button></div>'
    +'<table><tr><th style="width:18%">Tên tàu</th><td style="width:32%"><b>'+escHtml(m.vesselName)+'</b> ('+escHtml(m.vesselType)+')</td><th style="width:18%">Hầm kiểm tra</th><td style="width:32%"><b>'+escHtml(m.holdName)+'</b> ('+escHtml(m.holdPos)+')</td></tr>'
    +'<tr><th>Kích thước hầm</th><td>'+escHtml(m.dims)+' · DT: '+escHtml(m.area)+' · TT: '+escHtml(m.volume)+'</td><th>Phạm vi bề mặt</th><td>'+escHtml(m.faceLabel)+'</td></tr>'
    +'<tr><th>Giai đoạn lọc</th><td>'+escHtml(m.range)+'</td><th>Người xuất / Ngày lập</th><td>'+escHtml(m.inspector)+' · '+escHtml(m.exportedAt)+'</td></tr></table>'
    +'<div class="verdict-box"><strong>'+escHtml(vd.title)+'</strong><span>'+escHtml(vd.detail)+'</span></div>'
    +'<h2>1. Chỉ số thống kê tổng hợp (KPI)</h2>'
    +'<div class="kpi-row">'
    +'<div class="kpi-box"><b>'+d.inspection_count+'</b><span>Lượt quét ảnh ('+(d.verdicts?.fail||0)+' chưa đạt)</span></div>'
    +'<div class="kpi-box"><b>'+d.detection_count+'</b><span>Lượt phát hiện lỗi</span></div>'
    +'<div class="kpi-box"><b>'+d.location_count+'</b><span>Vị trí định vị ('+(d.status_counts?.open||0)+' đang mở)</span></div>'
    +'<div class="kpi-box"><b>'+(d.status_counts?.confirmed_clean||0)+'</b><span>Vị trí đã xác nhận sạch</span></div>'
    +'</div>'
    +'<h2>2. Độ phủ kiểm tra & Mật độ lỗi trên 5 mặt hầm</h2><table><thead><tr><th>Bề mặt hầm</th><th style="text-align:center">Số ảnh đã quét</th><th style="text-align:center">Số phát hiện</th><th>Đánh giá độ phủ / Trạng thái</th></tr></thead><tbody>'+faceRows+'</tbody></table>'
    +'<h2>3. Phân tích theo nhóm vệ sinh & Khuyến nghị khắc phục</h2><table><thead><tr><th>Nhóm vấn đề vệ sinh</th><th style="text-align:center">Số phát hiện</th><th style="text-align:center">Chặn Grain Clean</th><th>Hành động xử lý khuyến nghị</th></tr></thead><tbody>'+groupRows+'</tbody></table>'
    +'<h2>4. Chi tiết loại khuyết tật & Vị trí tái diễn cần lưu ý</h2><table><thead><tr><th>Loại khuyết tật</th><th>Nhóm</th><th style="text-align:center">Số lượt</th></tr></thead><tbody>'+classRows+'</tbody></table>'
    +'<table><thead><tr><th style="width:45px;text-align:center">STT</th><th>Mặt hầm</th><th>Loại phát hiện lặp lại</th><th style="text-align:center">Tọa độ bản đồ (u, v)</th><th style="text-align:center">Số lần tái diễn</th></tr></thead><tbody>'+recRows+'</tbody></table>'
    +aiSection
    +'<div class="sigs"><div><b>Người kiểm tra / Giám định viên</b><div class="muted">(Ký, ghi rõ họ tên sau khi xác minh hiện trường)</div><div class="sig-space"></div><b>'+escHtml(m.inspector)+'</b></div><div><b>Đại diện tàu / Sĩ quan phụ trách</b><div class="muted">(Ký xác nhận tiếp nhận hạng mục cần xử lý)</div><div class="sig-space"></div><span>................................................</span></div></div>'
    +'<div class="disclaimer"><b>Lưu ý bắt buộc:</b> '+escHtml(REPORT_DISCLAIMER)+'</div>'
    +'</div></body></html>';
  exportFile(smartFileName('BienBan-VeSinhHam','html',vd.code),doc,'text/html;charset=utf-8');
}
$('#exportStatsHtml').onclick=guarded(exportFullDossierHtml);
$('#downloadAiDossier').onclick=guarded(exportFullDossierHtml);

function aiReportButtons(enabled){for(const id of ['#copyAiReport','#downloadAiDossier','#downloadAiReportMd','#downloadAiReportTxt','#printAiReport'])$(id).disabled=!enabled;}
function clearAiReport(){S.aiReportToken=(S.aiReportToken||0)+1;if(!$('#aiReportBox'))return;$('#aiReportBox').hidden=true;$('#aiReportText').value='';$('#aiReportPrint').textContent='';$('#aiReportMeta').textContent='';$('#aiReportStatus').textContent='';$('#aiReportStatus').classList.remove('error');$('#generateAiReport').disabled=false;aiReportButtons(false);}
new MutationObserver(()=>{if($('#workspace').hidden)clearAiReport();}).observe($('#workspace'),{attributes:true,attributeFilter:['hidden']});
function formatAiExportBody(asMarkdown){
  const txt=$('#aiReportText').value.trim();if(!txt)return '';
  const m=scopeMetaStrings(),meta=$('#aiReportMeta').textContent.trim();
  if(asMarkdown)return '# BÁO CÁO TỔNG HỢP KIỂM TRA VỆ SINH HẦM HÀNG\n\n- **Tàu:** '+m.vesselName+' ('+m.vesselType+')\n- **Hầm:** '+m.holdName+' ('+m.dims+')\n- **Phạm vi bề mặt:** '+m.faceLabel+'\n- **Giai đoạn:** '+m.range+'\n- **Thời điểm xuất:** '+m.exportedAt+(meta?'\n- **Nguồn tổng hợp:** '+meta:'')+'\n\n---\n\n'+txt+'\n';
  return 'BÁO CÁO TỔNG HỢP KIỂM TRA VỆ SINH HẦM HÀNG\r\n================================================\r\nTàu: '+m.vesselName+' ('+m.vesselType+')\r\nHầm: '+m.holdName+' ('+m.dims+')\r\nBề mặt: '+m.faceLabel+' | Giai đoạn: '+m.range+'\r\nThời điểm xuất: '+m.exportedAt+(meta?'\r\n'+meta:'')+'\r\n------------------------------------------------\r\n\r\n'+txt+'\r\n';
}
$('#aiReportText').oninput=()=>{$('#aiReportPrint').textContent=$('#aiReportText').value;aiReportButtons(Boolean($('#aiReportText').value.trim()));};
$('#copyAiReport').onclick=guarded(async()=>{const txt=$('#aiReportText').value;if(!txt)return;if(navigator.clipboard?.writeText)await navigator.clipboard.writeText(txt);else{$('#aiReportText').select();document.execCommand('copy');}$('#aiReportStatus').classList.remove('error');$('#aiReportStatus').textContent='Đã sao chép nội dung báo cáo vào bộ nhớ tạm.';});
$('#downloadAiReportMd').onclick=()=>{const body=formatAiExportBody(true);if(body)exportFile(smartFileName('BaoCaoAI','md',statsVerdictSummary(S.lastStats).code),body,'text/markdown;charset=utf-8');};
$('#downloadAiReportTxt').onclick=()=>{const body=formatAiExportBody(false);if(body)exportFile(smartFileName('BaoCaoAI','txt',statsVerdictSummary(S.lastStats).code),body,'text/plain;charset=utf-8');};
$('#printAiReport').onclick=()=>window.print();
$('#generateAiReport').onclick=async()=>{
  if(!S.user)return;
  const epoch=S.epoch,ctx=S.context,token=S.aiReportToken=(S.aiReportToken||0)+1;
  const box=$('#aiReportBox'),st=$('#aiReportStatus'),btn=$('#generateAiReport');
  box.hidden=false;st.classList.remove('error');
  const startVal=$('#filterStart').value?new Date($('#filterStart').value+'T00:00:00').toISOString():null;
  const endVal=$('#filterEnd').value?new Date($('#filterEnd').value+'T23:59:59.999').toISOString():null;
  if(startVal&&endVal&&startVal>endVal){st.classList.add('error');st.textContent='Ngày bắt đầu phải trước ngày kết thúc.';return;}
  const payload={hold_id:S.holdId||null,face:$('#filterFace').value||null,start:startVal,end:endVal,style:$('#aiReportStyle').value||'detailed'};
  if($('#aiIncludeSelectedReport').checked){
    if(!S.report?.id){st.classList.add('error');st.textContent='Hãy chọn một hồ sơ ảnh ở mục "Báo cáo từng ảnh" trước khi bật tùy chọn này.';return;}
    payload.inspection_id=S.report.id;
  }
  btn.disabled=true;aiReportButtons(false);st.textContent='Đang tổng hợp báo cáo bằng AI…';
  try{
    const res=await api('/api/statistics/ai-report',json('POST',payload));
    if(epoch!==S.epoch||ctx!==S.context||token!==S.aiReportToken)return;
    $('#aiReportText').value=res.report_text||'';
    $('#aiReportPrint').textContent=res.report_text||'';
    $('#aiReportMeta').textContent='Sinh bởi '+res.provider+' ('+res.model+') lúc '+date(res.generated_at);
    st.textContent='Đã tạo báo cáo AI. Bạn có thể đọc, chỉnh sửa hoặc bấm "Biên bản kèm AI (.html)" để xuất hồ sơ hoàn chỉnh.';
    aiReportButtons(Boolean(res.report_text));
  }catch(e){
    if(epoch!==S.epoch||ctx!==S.context||token!==S.aiReportToken)return;
    st.classList.add('error');st.textContent=e.message;
    aiReportButtons(Boolean($('#aiReportText').value.trim()));
  }finally{
    if(epoch===S.epoch)btn.disabled=false;
  }
};
async function openLocation(id){const epoch=S.epoch,ctx=S.context,token=++S.detailToken,stale=()=>!S.user||epoch!==S.epoch||ctx!==S.context||token!==S.detailToken;const detail=await api('/api/locations/'+encodeURIComponent(id));if(stale())return;const f=detail.findings?.at(-1);if(!f)throw Error('Vị trí chưa có ảnh liên kết.');const r=await getRecord(f.inspection_id);if(stale())return;const d=r.detections.find(d=>d.id===f.detection_id);if(!d)throw Error('Không tìm thấy phát hiện liên kết.');if(r.hold_id!==S.holdId)chooseHold(r.hold_id);await openFinding(r,d,detail);}
async function openFinding(r,d,locationDetail=null){if(!S.user||!r||!d)return;const token=++S.detailToken;S.detail={r,d,pending:d.location?{u:d.location.u,v:d.location.v}:null,locationDetail};$('#detailTitle').textContent=d.label_vi||d.cls;$('#detailDescription').textContent='AI nhận diện '+(d.label_vi||d.cls)+(d.group_label?' (nhóm: '+d.group_label+')':'')+' · '+(d.conf*100).toFixed(1)+'% tin cậy'+(typeof d.areaPct==='number'?' · '+d.areaPct.toFixed(2)+'% ảnh theo '+(d.area_source==='mask'?'mặt nạ':'khung bao'):'')+'. Kiểm tra trực tiếp trước khi chọn cách vệ sinh hoặc sửa chữa.';$('#detailStatus').textContent='';$('#treatmentNote').value='';reviewEvidence(r,d);$('#evidenceError').hidden=true;$('#locationHistory').replaceChildren();$('#treatmentStatus').value=locationDetail?.status||'open';selectFace(r.face);if(!$('#findingDialog').open)$('#findingDialog').showModal();$('#detailViewer').src='/hold3d/?v=20261209-cutawayfix&embedded=1&readonly=1';drawLocationMap();renderCoordinates();const c=$('#evidenceCanvas'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);const im=new Image();im.onload=()=>{if(token!==S.detailToken||!S.user)return;const scale=Math.min(1,1600/Math.max(im.naturalWidth,im.naturalHeight));c.width=Math.round(im.naturalWidth*scale);c.height=Math.round(im.naturalHeight*scale);ctx.drawImage(im,0,0,c.width,c.height);if(d.box?.length===4){const [x1,y1,x2,y2]=d.box;ctx.strokeStyle='#ffce31';ctx.lineWidth=Math.max(2,c.width/250);ctx.strokeRect(x1*scale,y1*scale,(x2-x1)*scale,(y2-y1)*scale);}if(Array.isArray(d.polygon)&&d.polygon.length>2){ctx.beginPath();d.polygon.forEach(([x,y],i)=>i?ctx.lineTo(x*scale,y*scale):ctx.moveTo(x*scale,y*scale));ctx.closePath();ctx.fillStyle='rgba(255,206,49,.35)';ctx.fill();ctx.strokeStyle='#ff8a00';ctx.stroke();}};im.onerror=()=>{if(token===S.detailToken)$('#evidenceError').hidden=false;};im.src='/api/inspections/'+encodeURIComponent(r.id)+'/image';postViewer({type:'cargo:focus-marker',id:d.location_id});if(d.location_id&&!locationDetail){locationDetail=await api('/api/locations/'+encodeURIComponent(d.location_id));if(token!==S.detailToken)return;S.detail.locationDetail=locationDetail;$('#treatmentStatus').value=locationDetail.status;}renderLocationHistory(locationDetail);}
function reviewEvidence(r,d){const root=$('#reviewEvidence');root.replaceChildren();if(!S.record?.rescan?.baseline_location_ids?.includes(d.location_id)||S.record.hold_id!==r.hold_id||S.record.id===r.id)return;const a=node('a','Mở ảnh quét lại để đối chiếu'),im=node('img',null,'thumbnail');a.href='/api/inspections/'+encodeURIComponent(S.record.id)+'/image';a.target='_blank';a.rel='noopener';im.src=a.href;im.alt='Ảnh sau xử lý';root.append(node('p','Ảnh lớn: lần có phát hiện. Bằng chứng cho xác nhận này: lần quét lại '+date(S.record.created_at)+'.','small'),im,a);}
function focusDetail(){if(!S.detail||!$('#findingDialog').open)return;sendContext('#detailViewer',S.detail.r);postViewer({type:'cargo:face',face:S.detail.r.face,focus:true},'#detailViewer');if(S.detail.d.location)postViewer({type:'cargo:focus-marker',id:S.detail.d.location_id||'selected'},'#detailViewer');}
function renderCoordinates(){const x=S.detail;if(!x)return;const p=x.pending,root=$('#detailCoordinates'),map=faceSize(x.r.hold_snapshot||(x.r.map_revision===hold()?.map_revision?hold():null),x.r.face);root.replaceChildren(node('strong',faces[x.r.face]+' · Bản đồ '+(x.r.map_revision??'chưa có')));root.append(node('p',p?'u '+p.u.toFixed(4)+' · v '+p.v.toFixed(4)+(map?.width&&map?.height?' · '+(p.u*map.width).toFixed(2)+' m ngang / '+(p.v*map.height).toFixed(2)+' m dọc':' · Chưa có kích thước mét'):'Chưa định vị. Chọn điểm trên bản đồ theo mốc thực tế.'));$('#locationU').value=p?.u??'';$('#locationV').value=p?.v??'';$('#saveLocation').disabled=!x.r.hold_id||!p;$('#saveTreatment').disabled=!x.d.location_id;}
function drawLocationMap(){const c=$('#locationMap'),ctx=c.getContext('2d'),p=S.detail?.pending;ctx.clearRect(0,0,c.width,c.height);ctx.fillStyle='#eef5f7';ctx.fillRect(0,0,c.width,c.height);ctx.strokeStyle='#b8cbd4';ctx.font='12px sans-serif';for(let i=0;i<=10;i++){const x=35+i*(c.width-60)/10,y=20+i*(c.height-50)/10;ctx.beginPath();ctx.moveTo(x,20);ctx.lineTo(x,c.height-30);ctx.moveTo(35,y);ctx.lineTo(c.width-25,y);ctx.stroke();}ctx.fillStyle='#183546';ctx.fillText('v=1',2,22);ctx.fillText('0',18,c.height-28);ctx.fillText('u=0',35,c.height-10);ctx.fillText('u=1',c.width-50,c.height-10);if(p){ctx.beginPath();ctx.arc(35+p.u*(c.width-60),20+(1-p.v)*(c.height-50),9,0,2*Math.PI);ctx.fillStyle='#df7414';ctx.fill();}}
$('#locationMap').onclick=e=>{if(!S.detail?.r.hold_id)return;const c=e.currentTarget,b=c.getBoundingClientRect(),x=(e.clientX-b.left)/b.width*c.width,y=(e.clientY-b.top)/b.height*c.height;S.detail.pending={u:Math.max(0,Math.min(1,(x-35)/(c.width-60))),v:Math.max(0,Math.min(1,1-(y-20)/(c.height-50)))};drawLocationMap();renderCoordinates();};
for(const id of ['#locationU','#locationV'])$(id).addEventListener('change',()=>{if(!S.detail)return;const values=[$('#locationU').value,$('#locationV').value],numbers=values.map(Number);if(values.some(v=>v==='')||numbers.some(v=>!Number.isFinite(v)||v<0||v>1)){$('#detailStatus').textContent='Nhập u,v trong khoảng 0–1.';$('#saveLocation').disabled=true;return;}S.detail.pending={u:numbers[0],v:numbers[1]};$('#detailStatus').textContent='';drawLocationMap();renderCoordinates();});
$('#saveLocation').onclick=async()=>{try{const x=S.detail,token=S.detailToken;if(!x?.pending)throw Error('Chọn tọa độ trước.');$('#saveLocation').disabled=true;const r=await api('/api/inspections/'+encodeURIComponent(x.r.id)+'/detections/'+encodeURIComponent(x.d.id)+'/location',json('POST',x.pending));if(token!==S.detailToken)return;const d=r.detections.find(d=>d.id===x.d.id);S.record=r;renderFindings();await loadLocations();if(token!==S.detailToken)return;await openFinding(r,d);$('#detailStatus').textContent='Đã lưu tọa độ được xác nhận thủ công.';}catch(e){$('#detailStatus').textContent=e.message;}finally{renderCoordinates();}};
function renderLocationHistory(detail){const root=$('#locationHistory');root.replaceChildren();if(!detail){root.append(node('p','Chưa có vị trí được lưu. Lưu tọa độ để theo dõi lịch sử.','small'));return;}root.append(node('p','Trạng thái: '+(statuses[detail.status]||detail.status),'badge'));for(const f of detail.findings||[]){const row=node('div',null,'event-item'),im=node('img',null,'thumbnail');im.src='/api/inspections/'+encodeURIComponent(f.inspection_id)+'/image';im.loading='lazy';im.alt='Ảnh tại vị trí';row.append(im,node('p',date(f.created_at)+' · '+f.cls));const b=node('button','Xem ảnh lần này');b.onclick=guarded(async()=>{const epoch=S.epoch,ctx=S.context,token=++S.detailToken,r=await getRecord(f.inspection_id);if(!S.user||epoch!==S.epoch||ctx!==S.context||token!==S.detailToken)return;await openFinding(r,r.detections.find(d=>d.id===f.detection_id));});row.append(b);root.append(row);}for(const e of detail.events||[]){const row=node('div',null,'event-item');row.append(node('strong',statuses[e.status]||e.status),node('p',date(e.created_at)+' · '+(e.note||'')));if(e.inspection_id){const im=node('img',null,'thumbnail'),a=node('a','Ảnh bằng chứng');a.href='/api/inspections/'+encodeURIComponent(e.inspection_id)+'/image';a.target='_blank';a.rel='noopener';im.src=a.href;im.alt='Ảnh xác nhận xử lý';im.loading='lazy';row.append(im,a);}root.append(row);}}
$('#saveTreatment').onclick=async()=>{try{const x=S.detail,token=S.detailToken;if(!x?.d.location_id)throw Error('Lưu vị trí trước khi ghi nhận xử lý.');const note=$('#treatmentNote').value.trim();if(!note)throw Error('Nhập ghi chú/căn cứ trước khi lưu xác nhận.');$('#saveTreatment').disabled=true;const evidence=S.record?.hold_id===x.r.hold_id&&S.record.rescan?.baseline_location_ids?.includes(x.d.location_id)?S.record:x.r;const detail=await api('/api/locations/'+encodeURIComponent(x.d.location_id)+'/events',json('POST',{status:$('#treatmentStatus').value,note,inspection_id:evidence.id}));if(token!==S.detailToken)return;S.detail.locationDetail=detail;renderLocationHistory(detail);await loadLocations();$('#detailStatus').textContent='Đã lưu ghi nhận của người kiểm tra.';}catch(e){$('#detailStatus').textContent=e.message;}finally{renderCoordinates();}};
$('#closeFinding').onclick=()=>$('#findingDialog').close();$('#findingDialog').addEventListener('close',()=>{if($('#findingDialog').open)return;S.detailToken++;S.detail=null;$('#detailViewer').removeAttribute('src');});
(async()=>{try{const r=await api('/api/session');await signIn(r.user);}catch(e){if(S.user){$('#boot').hidden=true;notice('Không tải được dữ liệu: '+e.message);}else signOut();}})();
