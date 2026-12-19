// Per-image decision support, not a physical damage or safety measurement.
// Records saved by the current server carry a cleanliness assessment computed from
// segmentation masks (server-side, cleanliness.py). Older records fall back to box rules.
const VERDICTS={pass:'Chưa thấy yếu tố không đạt',attention:'Cần xác nhận',fail:'Chưa đạt'};
export function fromServer(a){
  const groups=a.groups&&typeof a.groups==='object'?a.groups:{};
  const counted=k=>Number(groups[k]?.counted)||0;
  const cleaning=counted('contamination')+counted('moisture')+counted('loose_coating');
  return {version:a.version,verdict:a.verdict,coveragePct:Number.isFinite(a.dirty_coverage_pct)?a.dirty_coverage_pct:null,
    needsCleaning:a.verdict==='fail'?true:a.verdict==='pass'?false:null,needsSurfaceTreatment:counted('loose_coating')+counted('rust')+counted('coating_defect')>0,
    cleaningCount:cleaning,treatmentCount:counted('rust')+counted('coating_defect'),unknownCount:counted('unknown'),
    decision:a.verdict_label||VERDICTS[a.verdict]||'Chưa đánh giá',note:(a.actions||[]).join(' ')||'Không có việc cần làm theo phát hiện của AI.',
    groups,target:a.target||'Grain clean',rustGrade:a.rust_grade_estimate,coatingCondition:a.coating_condition_estimate,
    rustPct:a.rust_pct,breakdownPct:a.coating_breakdown_pct,areaM2:a.area_m2||null,basis:a.basis||''};
}
export function assessImage(record){
  if(record?.assessment&&typeof record.assessment==='object'&&record.assessment.verdict)return fromServer(record.assessment);
  const ds=Array.isArray(record.detections)?record.detections:[];
  const cleaningTypes=new Set(['oil_marks','water_marks','wet_area_water','cargo_residue','stain','dirt','oil','dust']);
  const treatmentTypes=new Set(['surface_rust','rust','paint_peeling','paint_flaking','paint_blistering','paint_crack','paint_sagging','paint_orange_peel','paint_scratches','paint_damage','paint_pinholes','paint_solvent_pop','paint_dust_nibs','paint_fisheye','orange_peel','wrinkle','bittiness','running','bubble','crack','peeling','blistering']);
  let cleaning=0,treatment=0,unknown=0;
  for(const d of ds){const cls=String(d.cls??'').toLowerCase();if(cleaningTypes.has(cls))cleaning++;else if(treatmentTypes.has(cls))treatment++;else unknown++;}
  const w=Number(record.width),h=Number(record.height),rects=[];
  let valid=Number.isFinite(w)&&w>0&&Number.isFinite(h)&&h>0;
  for(const d of ds){
    const b=d.box;
    if(!Array.isArray(b)||b.length!==4||!b.every(v=>typeof v==='number'&&Number.isFinite(v))||b[2]<=b[0]||b[3]<=b[1]){valid=false;continue;}
    const r=[Math.max(0,Math.min(w,b[0])),Math.max(0,Math.min(h,b[1])),Math.max(0,Math.min(w,b[2])),Math.max(0,Math.min(h,b[3]))];
    if(r[2]<=r[0]||r[3]<=r[1]){valid=false;continue;}rects.push(r);
  }
  let area=0;
  if(valid){
    const xs=[...new Set(rects.flatMap(r=>[r[0],r[2]]))].sort((a,b)=>a-b);
    for(let i=1;i<xs.length;i++){
      const intervals=rects.filter(r=>r[0]<xs[i]&&r[2]>xs[i-1]).map(r=>[r[1],r[3]]).sort((a,b)=>a[0]-b[0]);
      let length=0,start=null,end=0;
      for(const [lo,hi] of intervals){if(start===null){start=lo;end=hi;}else if(lo<=end)end=Math.max(end,hi);else{length+=end-start;start=lo;end=hi;}}
      if(start!==null)length+=end-start;
      area+=(xs[i]-xs[i-1])*length;
    }
  }
  const coveragePct=valid?Math.min(100,Math.max(0,area/(w*h)*100)):null;
  const needsCleaning=cleaning>0?true:unknown>0?null:false;
  return {version:'image-union-v1',coveragePct,needsCleaning,needsSurfaceTreatment:treatment>0,cleaningCount:cleaning,treatmentCount:treatment,unknownCount:unknown,
    decision:needsCleaning===true?'CÓ — Đề xuất vệ sinh':needsCleaning===false?'KHÔNG — Chưa đề xuất vệ sinh':'CHƯA RÕ — Cần kiểm tra loại vết',
    note:treatment>0?'Cần xử lý gỉ / lớp phủ; vệ sinh đơn thuần chưa đủ.':unknown>0?'Có loại phát hiện chưa có quy tắc xử lý.':cleaning>0?'Có dấu hiệu chất bám / ẩm trong ảnh.':'Không có phát hiện cần vệ sinh vượt ngưỡng.',
    basis:'Diện tích hợp các khung bao / diện tích ảnh; không phải tỷ lệ hư hại thực. Khuyến nghị theo loại phát hiện, chưa xác nhận hiện trường.'};
}
