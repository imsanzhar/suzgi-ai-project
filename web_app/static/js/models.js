"use strict";
const $=s=>document.querySelector(s);
const $$=s=>[...document.querySelectorAll(s)];
const escapeHTML=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let metadata=null, readiness=null, activeModel='screening', profile='basic', generation=0, busy=false, result=null;
const values={screening:{},progression:{}};
const format=(v,n=1)=>Number(v).toLocaleString(language==='kk'?'kk-KZ':language==='ru'?'ru-RU':'en-US',{minimumFractionDigits:n,maximumFractionDigits:n});
async function requestAPI(url,body){
  let r;try{r=await fetch(url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}catch(_){throw {error:'network'};}
  const data=await r.json().catch(()=>({error:'default'}));if(!r.ok)throw data;return data;
}
function showError(error){
  const key='error_'+error.error;
  $('#manual-error').textContent=t(I18N[language][key]?key:'error_default',{fields:(error.fields||[]).map(k=>t(k)).join(', ')});
  $('#manual-error').hidden=false;
}
function remember(){
  $$('#manual-fields [name]').forEach(el=>values[activeModel][el.name]=el.value);
}
function clearResult(){
  generation++;busy=false;result=null;$('#manual-error').hidden=true;$('#calculate').disabled=!metadata;
  $('#manual-result').innerHTML='<div class="models-placeholder">—</div>';
}
function renderFields(){
  if(!metadata)return;
  const profiles=activeModel==='screening'?['basic','cbc','extended']:['full','lite'];
  $('#profile').innerHTML=profiles.map(s=>`<option value="${s}" ${s===profile?'selected':''}>${escapeHTML(t(s))}</option>`).join('');
  $('#manual-fields').innerHTML=metadata.columns[profile].map(name=>{
    const spec=metadata.fields[name];if(!spec)return '';
    const current=values[activeModel][name]??'';
    const field=spec.choices?`<select name="${escapeHTML(name)}" required><option value="" ${current===''?'selected':''}>${escapeHTML(t('models_select'))}</option>${Object.entries(spec.choices).map(([v,label])=>`<option value="${escapeHTML(v)}" ${String(current)===v?'selected':''}>${escapeHTML(t(label))}</option>`).join('')}</select>`:`<input name="${escapeHTML(name)}" type="number" inputmode="decimal" required min="${spec.min}" max="${spec.max}" step="${spec.step}" value="${escapeHTML(current)}">`;
    const hint=['etiology of CKD','urinary occult blood','dip-stick proteinuria'].includes(name)?` title="${escapeHTML(t('coding_note'))}"`:'';
    return `<label${hint}><span>${escapeHTML(t(name))}${spec.unit?` <small>${escapeHTML(t(spec.unit))}</small>`:''}</span>${field}</label>`;
  }).join('');
  $$('[data-model]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.model===activeModel)));
  $('#model-workspace').setAttribute('aria-labelledby','model-tab-'+activeModel);
  const available=readiness?.[activeModel]?.[profile];
  $('#ready').textContent=t(available?'models_ready':'models_missing');$('#ready').classList.toggle('unavailable',!available);
  $('#calculate').disabled=busy;
}
function probabilityBlock(title,p,definition,thresholds=[]){
  return `<div class="models-probability"><h3>${escapeHTML(title)}</h3><strong>${format(p*100)}<small>%</small></strong><p>${escapeHTML(definition)}</p>${thresholds.filter(r=>['se85','youden','top20'].includes(r.mode)).map(r=>`<div class="models-threshold"><span title="${escapeHTML(r.threshold)}">${escapeHTML(t(r.mode))} · ${format(r.threshold*100)}%</span><b class="${r.positive?'positive':''}">${escapeHTML(t(r.positive?'above_threshold':'below_threshold'))}</b></div>`).join('')}</div>`;
}
function renderResult(){
  if(!result){$('#manual-result').innerHTML='<div class="models-placeholder">—</div>';return;}
  $('#manual-result').innerHTML=result.module==='screening'?result.results.map(r=>probabilityBlock(t(r.target),r.probability,t(r.target==='target_a_signal'?'target_a_definition':'target_b_definition'),r.thresholds)).join(''):probabilityBlock(t('progression_probability'),result.probability,t('progression_endpoint'));
}
$$('[data-model]').forEach(b=>b.addEventListener('click',()=>{
  if(activeModel===b.dataset.model)return;
  remember();clearResult();activeModel=b.dataset.model;profile=activeModel==='screening'?'basic':'full';renderFields();
}));
$('#profile').addEventListener('change',e=>{remember();profile=e.target.value;clearResult();renderFields();});
$('#manual-fields').addEventListener('input',()=>{remember();clearResult();});
$('#manual-fields').addEventListener('change',()=>{remember();clearResult();});
$('#clear-values').addEventListener('click',()=>{values[activeModel]={};clearResult();renderFields();});
$$('[data-lang]').forEach(b=>b.addEventListener('click',()=>{
  remember();language=b.dataset.lang;localStorage.setItem('suzgi-language',language);translatePage();renderFields();
  if(busy)$('#manual-result').innerHTML=`<div class="models-loading">${escapeHTML(t('loading'))}</div>`;else renderResult();
}));
$('#manual-form').addEventListener('submit',async event=>{
  event.preventDefault();if(!metadata||busy)return;
  remember();const features={};
  for(const name of metadata.columns[profile]){
    const value=values[activeModel][name];
    if(value===undefined||value===''||!Number.isFinite(Number(value))){showError({error:'invalid_fields',fields:[name]});return;}
    features[name]=Number(value);
  }
  const token=++generation;busy=true;result=null;$('#calculate').disabled=true;$('#manual-error').hidden=true;
  $('#manual-result').innerHTML=`<div class="models-loading">${escapeHTML(t('loading'))}</div>`;
  try{const response=await requestAPI('/api/predict/'+activeModel,{feature_set:profile,features});if(token!==generation)return;result=response;renderResult();}
  catch(error){if(token!==generation)return;renderResult();showError(error);}
  finally{if(token===generation){busy=false;$('#calculate').disabled=false;}}
});
async function initialize(){
  translatePage();
  const requests=await Promise.allSettled([requestAPI('/api/schema'),requestAPI('/api/health')]);
  if(requests[0].status==='fulfilled')metadata=requests[0].value;else showError(requests[0].reason);
  if(requests[1].status==='fulfilled')readiness=requests[1].value;
  renderFields();
}
initialize();
