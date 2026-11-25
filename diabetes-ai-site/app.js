'use strict';
const $ = selector => document.querySelector(selector);
let latestReport = null;
const agentNames = {PatientDataAgent:'Chuẩn hóa dữ liệu',DLPredictionAgent:'Suy luận mô hình',RuleBasedAgent:'Kiểm tra chất lượng',KGRAGAgent:'Truy xuất tri thức',ExplanationAgent:'Tổng hợp giải thích',MonitoringAgent:'Ghi nhận tiến trình'};
const sample = {gender:'Female',age:50,hypertension:0,heart_disease:0,smoking_history:'never',bmi:25.5,HbA1c_level:5.7,blood_glucose_level:140};
function element(tag, className, text) { const node=document.createElement(tag); if(className)node.className=className;if(text!==undefined)node.textContent=text;return node; }
async function request(path, body) {
  const controller = new AbortController(); const timer=setTimeout(()=>controller.abort(),90000);
  try {const response=await fetch(path,{signal:controller.signal,...(body ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)} : {})});
    if(!response.ok){let message='';try{const data=await response.json();message=typeof data.detail==='string'?data.detail:JSON.stringify(data.detail||data);}catch{}throw new Error(`Yêu cầu thất bại (${response.status}). ${message}`);}
    return await response.json();
  } catch(error){if(error.name==='AbortError')throw new Error('Hệ thống phản hồi quá lâu. Vui lòng thử lại.');if(error instanceof TypeError)throw new Error('Không kết nối được backend. Kiểm tra máy chủ rồi thử lại.');throw error;} finally{clearTimeout(timer);}
}
function showError(target,error){target.textContent=error.message;target.hidden=false;}
function renderKnowledge(data) {
  const target=$('#knowledge-results');target.replaceChildren();const report=data.report;
  target.append(element('div','knowledge-answer',report.knowledge_answer||'Chưa có câu trả lời.'));
  const list=element('div','source-list');
  for(const source of report.sources||[]){let url;try{url=new URL(source.source);if(!['https:','http:'].includes(url.protocol))continue;}catch{continue;}
    const link=element('a','source-item',`[${source.id}] ${source.text}`);link.href=url.href;link.target='_blank';link.rel='noopener noreferrer';link.append(element('span','',`${url.hostname} · Xem nguồn ↗`));list.append(link);
  }target.append(list);
  const note=report.generation_mode==='local_llm'?'Bản nháp từ LLM local; cần kiểm tra lại nguồn.':'Trả lời bằng các đoạn trích trong kho tri thức mẫu; chưa sử dụng LLM sinh văn bản.';
  target.append(element('p','retrieval-note',`${note} ${report.graph?.graph_status==='ok'?'Đã kết nối đồ thị Neo4j.':'Đồ thị Neo4j chưa cung cấp bằng chứng cho truy vấn này.'}`));
}
function renderTrace(trace){const target=$('#trace');target.replaceChildren();for(const [index,item] of trace.entries()){const row=element('div');row.append(element('span','agent-icon',String(index+1).padStart(2,'0')));const name=element('span','',agentNames[item.agent]||item.agent);name.append(element('small','',item.agent));row.append(name,element('span','trace-state',`${item.status==='ok'?'Hoàn tất':item.status==='partial'?'Một phần':'Có lỗi'} · ${item.duration_ms} ms`));target.append(row);}}
function renderAnalysis(data){const prediction=data.report.prediction;if(!data.report.prediction_available||!Number.isFinite(prediction.score))throw new Error('Backend chưa trả kết quả mô hình hợp lệ.');latestReport=data;
  $('#result-empty').hidden=true;$('#result-content').hidden=false;$('#result-status').textContent=data.status==='partial'?'Hoàn tất một phần':'Hoàn tất';
  const score=Math.max(0,Math.min(1,prediction.score));$('#score').textContent=score.toFixed(4);$('#classification').textContent=`Nhãn phân loại: ${prediction.prediction} · ${prediction.prediction===1?'Trên hoặc bằng':'Dưới'} ngưỡng kỹ thuật`;
  $('#score-gauge').style.setProperty('--score',`${score*100}%`);$('#score-label').textContent=`Nhãn ${prediction.prediction}`;$('#score-bar-fill').style.width=`${score*100}%`;
  $('#threshold-marker').style.left=`${prediction.threshold*100}%`;$('#threshold-label').textContent=`Ngưỡng kỹ thuật ${prediction.threshold.toFixed(2)}`;
  const flags=$('#rule-flags');flags.replaceChildren();for(const flag of data.report.rule_results?.flags||[])flags.append(element('p','rule-flag',`${flag.id}: ${flag.reason}${flag.field?' · '+flag.field:''}`));
  if(data.status==='partial')flags.append(element('p','retrieval-note','Phần mô hình đã chạy. Một số thành phần tri thức hoạt động ở chế độ giới hạn; xem giải thích bên dưới.'));
  $('#latency').textContent=`${data.latency_ms} ms · ${data.trace.length} tác tử`;renderTrace(data.trace);renderKnowledge(data);
}
$('#sample').addEventListener('click',()=>{for(const [key,value] of Object.entries(sample))$('#analysis-form').elements.namedItem(key).value=value;$('#analysis-question').value='Tiểu đường type 2 có những yếu tố nguy cơ nào?';});
$('#analysis-form').addEventListener('submit',async event=>{event.preventDefault();const button=$('#analyze-button');button.disabled=true;button.firstElementChild.textContent='Đang phân tích…';$('#sample').disabled=true;$('#analysis-error').hidden=true;$('#result-content').hidden=true;$('#result-empty').hidden=false;latestReport=null;$('#result-status').textContent='Đang xử lý';$('#result-panel').setAttribute('aria-busy','true');
  try{const features=Object.fromEntries(new FormData(event.currentTarget));for(const key of ['age','hypertension','heart_disease','bmi','HbA1c_level','blood_glucose_level'])features[key]=Number(features[key]);renderAnalysis(await request('/analyze',{features,question:$('#analysis-question').value.trim()}));}
  catch(error){$('#result-status').textContent='Chưa thành công';showError($('#analysis-error'),error);}finally{button.disabled=false;button.firstElementChild.textContent='Phân tích cùng AI';$('#sample').disabled=false;$('#result-panel').setAttribute('aria-busy','false');}
});
$('#knowledge-form').addEventListener('submit',async event=>{event.preventDefault();const question=$('#knowledge-question').value.trim();if(!question)return;const button=$('#knowledge-button');button.disabled=true;button.textContent='Đang tra cứu…';$('#knowledge-error').hidden=true;$('#knowledge-results').replaceChildren();try{renderKnowledge(await request('/analyze',{features:null,question}));}catch(error){showError($('#knowledge-error'),error);}finally{button.disabled=false;button.textContent='Tra cứu ↗';}});
document.querySelectorAll('[data-question]').forEach(button=>button.addEventListener('click',()=>{$('#knowledge-question').value=button.dataset.question;$('#knowledge-form').requestSubmit();}));
$('#download').addEventListener('click',()=>{if(!latestReport)return;const url=URL.createObjectURL(new Blob([JSON.stringify(latestReport,null,2)],{type:'application/json'}));const link=element('a');link.href=url;link.download=`duong-an-${latestReport.request_id}.json`;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);});
document.querySelectorAll('.nav-link').forEach(link=>link.addEventListener('click',()=>{document.querySelectorAll('.nav-link').forEach(item=>item.classList.remove('active'));link.classList.add('active');}));
Promise.allSettled([request('/health'),request('/model-info')]).then(([health,info])=>{$('#connection').textContent=health.status==='fulfilled'?'Backend đã kết nối':'Backend chưa sẵn sàng';if(info.status==='fulfilled'){const data=info.value;$('#model-version').textContent=data.model_version;const cards=$('#metrics').children;for(const [i,key]of ['accuracy','recall','f1'].entries())cards[i].querySelector('strong').textContent=`${(data.metrics[key]*100).toFixed(2)}%`;cards[3].querySelector('strong').textContent=data.architecture.join(' → ');}else $('#model-version').textContent='Chưa tải được metadata';});
