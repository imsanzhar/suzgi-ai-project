"use strict";
const $ = (selector, root=document) => root.querySelector(selector);
const $$ = (selector, root=document) => [...root.querySelectorAll(selector)];
const esc = value => String(value ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let schema=null, health=null, metrics=null, portfolio=null, moduleName='screening', contour='extended', preset=0;
let currentResult=null, explanation=null, currentTarget='target_a_signal', metricChart=null, requestToken=0, tableToken=0, requestBody=null;
let formValues={screening:{},progression:{}}, explanationPending=false;
const emptyMarkup=$('#results-panel').innerHTML;
const number=(value,digits=3)=>value===null||value===undefined||!Number.isFinite(Number(value))?'—':Number(value).toLocaleString(language==='kk'?'kk-KZ':language==='ru'?'ru-RU':'en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits});
const pct=(value,digits=1)=>value===null||value===undefined?'—':number(100*value,digits)+'%';
function errorText(code,fields=[]) {const key='error_'+code;return t(I18N[language][key]?key:'error_default',{fields:fields.map(f=>t(f)).join(', ')});}
async function api(path,body) {
  let response;
  try {response=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});} catch(_){throw {error:'network'};}
  const data=await response.json().catch(()=>({error:'default'}));
  if(!response.ok)throw data;
  return data;
}
function selectedValues(){const values={};$$('#fields [name]').forEach(el=>values[el.name]=el.value===''?null:Number(el.value));return values;}
function saveValues(){if(schema)formValues[moduleName]={...formValues[moduleName],...selectedValues()};}
function renderLab() {
  if(!schema)return;
  const sets=moduleName==='screening'?['basic','cbc','extended']:['full','lite'];
  $('#presets').innerHTML=schema.presets[moduleName].map((p,i)=>`<button type="button" data-preset="${i}" class="${preset===i?'selected':''}"><strong>${esc(t('case_label',{n:i+1}))}</strong>${esc(t('preset_'+moduleName+'_'+i))}<br>${esc(t('age_label',{age:p.age_years??p.age}))}</button>`).join('');
  $('#contours').innerHTML=sets.map(s=>`<button type="button" data-contour="${s}" class="${s===contour?'selected':''}" aria-pressed="${s===contour}">${esc(t(s))}</button>`).join('');
  $('#contour-description').textContent=t(contour+'_description');
  $('#coding-note').hidden=moduleName!=='progression';
  const values=formValues[moduleName];
  $('#fields').innerHTML=schema.columns[contour].map(name=>{
    const s=schema.fields[name];if(!s)return '';
    const label=esc(t(name)),unit=s.unit?`<span class="input-unit">${esc(t(s.unit))}</span>`:'';
    const input=s.choices?`<select name="${esc(name)}" required aria-label="${label}">${Object.entries(s.choices).map(([v,k])=>`<option value="${esc(v)}" ${Number(v)===Number(values[name])?'selected':''}>${esc(t(k))}</option>`).join('')}</select>`:`<input type="number" inputmode="decimal" name="${esc(name)}" value="${values[name]??''}" min="${s.min}" max="${s.max}" step="${s.step}" required aria-label="${label}">`;
    return `<label><span>${label} ${unit}</span>${input}</label>`;
  }).join('');
  $$('[data-module]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.module===moduleName)));
  $('#lab-content').setAttribute('aria-labelledby','tab-'+moduleName);
  updateIndices();updateReady();renderPrediction();
}
function updateReady(){
  if(!health)return;
  const ready=health[moduleName]?.[contour];const el=$('#model-status');el.classList.toggle('off',!ready);
  el.innerHTML=`<span class="live-dot"></span><span>${esc(t(ready?'models_ready':'models_missing'))}</span>`;
  $('#connection-info').textContent=JSON.stringify(health,null,2);
}
function updateIndices(){
  const v=selectedValues(),indices=[];
  if(moduleName==='screening'){
    if(v.sbp_mean_mmhg!=null&&v.dbp_mean_mmhg!=null)indices.push(['PP',v.sbp_mean_mmhg-v.dbp_mean_mmhg]);
    if(contour!=='basic'&&['LBDLYMNO','LBDNENO','plt_10e9_l'].every(c=>v[c]!==null&&v[c]!==undefined)){
      const den=v.LBDLYMNO+1e-6;indices.push(['NLR',v.LBDNENO/den],['PLR',v.plt_10e9_l/den],['SII',v.plt_10e9_l*v.LBDNENO/den]);
    }
    if(contour==='extended'&&v.triglycerides_mmol_l>0&&v.glucose_mmol_l>0)indices.push(['TyG',Math.log((v.triglycerides_mmol_l/.01129)*(v.glucose_mmol_l/.05551)/2)]);
  } else if(contour==='full'&&v.UPCR!==null)indices.push(['log1p_UPCR',Math.log1p(v.UPCR)]);
  $('#indices').innerHTML=indices.map(([key,val])=>`<div class="index-chip" title="${esc(t(key+'_info'))}"><span>${esc(key==='log1p_UPCR'?'log1p(UPCR)':key)}</span><strong>${number(val,key==='SII'?0:2)}</strong></div>`).join('');
  $('#indices-guide').hidden=!indices.length;$('#index-definitions').innerHTML=indices.map(([key])=>`<p>${esc(t(key+'_info'))}</p>`).join('');
  $('#indices').hidden=!indices.length;$('.indices-label').hidden=!indices.length;
}
function invalidate() {
  requestToken++;explanationPending=false;currentResult=null;explanation=null;requestBody=null;
  $('#predict-button').disabled=false;$('#form-error').hidden=true;
  $('#results-panel').innerHTML=`<div class="empty-result"><div class="empty-orbit"><img src="/static/assets/logo.svg" alt="" width="64" height="64"></div><h3>${esc(t('result_empty_title'))}</h3><p>${esc(t('result_stale'))}</p></div>`;
}
function renderPrediction(){
  const panel=$('#results-panel');
  if(!currentResult){panel.innerHTML=emptyMarkup;$$('[data-i18n]',panel).forEach(el=>el.textContent=t(el.dataset.i18n));return;}
  let content='';
  if(currentResult.module==='screening'){
    content=currentResult.results.map(r=>{
      const high=r.thresholds.find(x=>x.mode==='se85')?.positive;
      return `<article class="result-card"><div class="result-header"><span>${esc(t(r.target))}</span><span class="mono">${currentResult.feature_set.toUpperCase()}</span></div><div class="risk-percent">${number(100*r.probability,1)}<small>%</small></div><div class="risk-track" style="--risk:${Math.min(99,100*r.probability)}%"><i></i></div><p>${esc(t(r.target==='target_a_signal'?'target_a_definition':'target_b_definition'))}</p><div class="thresholds">${r.thresholds.filter(x=>['se85','youden','top20'].includes(x.mode)).map(x=>`<div class="threshold-row"><span title="${esc(String(x.threshold))}">${esc(t(x.mode))} · ${pct(x.threshold)}</span><strong class="${x.positive?'flag':''}">${esc(t(x.positive?'above_threshold':'below_threshold'))}</strong></div>`).join('')}</div><div class="routing-note">${esc(t(high?'routing_positive':'routing_negative'))}</div></article>`;
    }).join('');
  }else{
    const r=currentResult;
    content=`<article class="result-card"><div class="result-header"><span>${esc(t('progression_probability'))}</span><span class="mono">24M</span></div><div class="risk-percent">${number(100*r.probability,1)}<small>%</small></div><div class="risk-track" style="--risk:${Math.min(99,100*r.probability)}%"><i></i></div><span class="risk-group risk-${r.group}">${esc(t('risk_'+r.group))}</span><p>${esc(t('progression_endpoint'))}</p><div class="routing-note">${esc(t('risk_clinical_note'))}</div><p class="small">${esc(t('risk_vote_note'))}</p></article>`;
  }
  panel.innerHTML=`<div class="prediction-result reveal">${content}<button class="explain-button" id="explain-button" type="button" ${explanationPending?'disabled':''}>${esc(t(explanationPending?'loading':'explain'))}</button><div id="explanation"></div><p class="inference-note">${esc(t('mean_badge'))} · ${number(currentResult.elapsed_ms,0)} ms${currentResult.cache_hit?' · '+esc(t('cache_badge')):''}</p></div>`;
  renderExplanation();
}
function renderExplanation(){
  if(!explanation||!$('#explanation'))return;
  const max=Math.max(.00001,...explanation.effects.map(x=>Math.abs(x.effect)));
  $('#explanation').innerHTML=`<div class="explanation"><h3>${esc(t('explain_title'))}</h3>${explanation.effects.map(e=>`<div class="explain-row"><span title="${esc(String(e.value)+' → '+String(e.reference))}">${esc(t(e.feature))}</span><span class="effect-track"><i class="${e.effect>0?'positive':''}" style="--effect:${Math.abs(e.effect)/max*100}%"></i></span><strong>${e.effect>0?'+':''}${number(e.effect*100,1)}</strong></div>`).join('')}<p class="small">${esc(t('explain_note'))} ${explanation.target==='target_b_acr30'?esc(t('explain_target')):''}</p></div>`;
}
function metricValue(r,scope,name){return r?.[scope]?.[name]?.point??null;}
function externalRecords(){return metrics?.external?.metrics||[];}
function metricEstimate(v){return v?`${number(v.point,4)}${Array.isArray(v.ci)?` [${number(v.ci[0],4)}; ${number(v.ci[1],4)}]`:''}`:'—';}
const kkNames={basic:'Негізгі',cbc:'ЖҚА',extended:'Кеңейтілген'};
async function renderMetrics(){
  if(!metrics)return;
  const all=externalRecords();const extended=all.find(r=>r.target==='target_a_signal'&&r.feature_set==='extended');
  $('#hero-external').textContent=number(metricValue(extended,'external','auc'));
  $('#hero-external-sub').textContent=extended?`PR-AUC = ${number(metricValue(extended,'external','ap'))} · Target A / ${t('extended')}`:t('artifact_metrics');
  const full=metrics.progression.find(r=>r.feature_set==='full'&&r.metric==='auc');
  const ap=metrics.progression.find(r=>r.feature_set==='full'&&r.metric==='ap');
  $('#hero-route').textContent=number(full?.point);
  $('#hero-route-sub').textContent=full?`PR-AUC = ${number(ap?.point)} · n = 1 138 · IPCW`:t('artifact_metrics');
  $('#progression-metrics').innerHTML=['full','lite'].map(s=>{
    const r=metrics.progression.find(x=>x.feature_set===s&&x.metric==='auc');
    return `<div class="route-metric"><span>${esc(t(s))} · ROC-AUC</span><strong>${number(r?.point)}<small>${r?.ci?`[${number(r.ci[0])}; ${number(r.ci[1])}]`:'—'}</small></strong></div>`;
  }).join('');
  if($('#identity-audit')&&Array.isArray(metrics.identity_audit)&&metrics.identity_audit.length){const delta=Math.max(...metrics.identity_audit.map(r=>r.max_probability_delta));$('#identity-audit').hidden=false;$('#identity-audit').textContent=t('identity_verified',{delta:delta.toExponential(2)});}
  $('#metrics-state').textContent=metrics.missing_external_metrics?t('metrics_missing'):metrics.sources.external;
  $('#chart-empty').hidden=all.length>0;
  if(metricChart)metricChart.destroy();
  const rows=['basic','cbc','extended'].map(s=>all.find(r=>r.target===currentTarget&&r.feature_set===s));
  if(window.Chart){
    Chart.defaults.font.family="Suzgi, 'Segoe UI', sans-serif";Chart.defaults.color='#7e93a2';
    metricChart=new Chart($('#metrics-chart'),{
      type:'bar',
      data:{labels:['basic','cbc','extended'].map(s=>t(s)),datasets:[
        {label:t('internal_oof'),data:rows.map(r=>metricValue(r,'internal','auc')),backgroundColor:'#b8d2e8',borderRadius:5,barPercentage:.65,categoryPercentage:.6},
        {label:t('external_test'),data:rows.map(r=>metricValue(r,'external','auc')),backgroundColor:'#0d9488',borderRadius:5,barPercentage:.65,categoryPercentage:.6}
      ]},
      options:{responsive:true,maintainAspectRatio:false,
        plugins:{legend:{display:false},tooltip:{callbacks:{label:ctx=>`${ctx.dataset.label}: ${number(ctx.raw,4)}`}}},
        scales:{y:{min:0,max:1,grid:{color:'#edf2f6'},border:{display:false},ticks:{font:{size:12},stepSize:.2}},x:{grid:{display:false},border:{display:false},ticks:{font:{size:13}}}}
      }
    });
  }
  const headings=[t('profile'),t('metric'),t('internal_oof')+' · 95% CI',t('external_test')+' · 95% CI','Δ'];
  const body=rows.flatMap((r,i)=>r?['ap','auc','brier','logloss','ece'].map(m=>[t(['basic','cbc','extended'][i]),t(m),metricEstimate(r.internal[m]),metricEstimate(r.external[m]),number(metricValue(r,'external',m)-metricValue(r,'internal',m),4)]):[]);
  $('#metric-table').innerHTML=body.length?makeTable(headings,body):`<p class="empty-message">${esc(t('metrics_missing'))}</p>`;
  $$('[data-target]').forEach(b=>b.classList.toggle('active',b.dataset.target===currentTarget));
}
function makeTable(headers,rows){return `<table><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td title="${esc(x)}">${esc(typeof x==='number'?number(x,4):x)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;}
function tableTitle(name){
  const key=name.replace(/^table_(?:0[345]_)?/,'').replace(/_kk$/,'');
  const titles={ablation:['FE әсері','Эффект FE','Feature-engineering ablation'],clinical_thresholds:['Клиникалық шектер','Клинические пороги','Clinical thresholds'],time_sensitivity:['Уақыт көкжиегінің талдауы','Анализ временного горизонта','Time-horizon sensitivity'],catalog:['Нәтижелер каталогы','Каталог результатов','Results catalog'],frozen_choices:['Мұздатылған шешімдер','Замороженные решения','Frozen model choices'],missingness_nhanes:['Деректердің толықтығы','Полнота данных','Data completeness'],acr_bands:['ACR деңгейлері','Уровни ACR','ACR bands'],external_cohort_shift:['Когорталар айырмашылығы','Сдвиг когорт','Cohort shift'],external_metrics:['Сыртқы метрикалар','Внешние метрики','External metrics'],sensitivity_harmonization_weights:['Үйлестіру және салмақтар','Гармонизация и веса','Harmonization and weights'],frozen_thresholds_transfer:['Мұздатылған шектер','Замороженные пороги','Frozen threshold transfer'],external_subgroups:['Сыртқы топшалар','Внешние подгруппы','External subgroups'],master_project_summary:['Жобаның бес кезеңі','Все пять этапов','Five-stage project summary'],model_comparison:['Модельдерді салыстыру','Сравнение моделей','Model comparison'],risk_groups:['Тәуекел топтары','Группы риска','Risk groups'],subgroups:['Клиникалық топшалар','Клинические подгруппы','Clinical subgroups'],shap:['SHAP маңыздылығы','Важность SHAP','SHAP importance'],matched_fe_ablation:['FE әсері','Эффект FE','Feature-engineering ablation'],bootstrap_ci:['Сенімділік аралықтары','Доверительные интервалы','Confidence intervals'],comparison:['Модельдерді салыстыру','Сравнение моделей','Model comparison'],thresholds:['Клиникалық шектер','Клинические пороги','Clinical thresholds'],cohort_summary:['Когорта сипаттамасы','Характеристика когорты','Cohort summary'],features:['Белгілер тізімі','Список признаков','Feature list']};
  return titles[key]?.[['kk','ru','en'].indexOf(language)]||name;
}
function figureTitle(name){
  const names={model_comparison_fe:'table_model_comparison',internal_vs_external:'temporal_validation',external_pr_roc:'external_detail',external_calibration:'calibrated_risk',decision_curve_external:'clinical_utility',external_subgroups:'table_external_subgroups',suzgi_ai_full_architecture:'method_title',risk_stratification:'table_risk_groups',calibration:'calibrated_risk',shap_progression:'table_shap',subgroup_robustness:'table_subgroups',shap_summary_extended_fe:'table_shap',ablation_fe_comparison:'table_matched_fe_ablation',pr_roc_ensembles:'external_detail',calibration_reliability:'calibrated_risk',pr_roc_curves:'external_detail'};
  const part=name.replace(/^fig_0[345]_/,'').replace(/_kk\.png$/,'');const key=names[part];
  if(key?.startsWith('table_'))return tableTitle(key+'_kk');
  return key?t(key):name;
}
function renderResearch(){
  if(!metrics)return;
  const stage=Number($('#research-stage').value),old=$('#research-table').value;
  const tables=metrics.tables.filter(r=>r.stage===stage);
  $('#research-table').innerHTML=tables.length?tables.map(x=>`<option value="${esc(x.url)}" ${old===x.url?'selected':''}>${esc(tableTitle(x.name))}</option>`).join(''):`<option value="">${esc(t('no_artifacts'))}</option>`;
  loadTable();
  $('#figure-gallery').innerHTML=metrics.figures.filter(f=>f.stage===stage).map(f=>`<button class="figure-card" type="button" data-figure="${esc(f.url)}" data-caption="${esc(figureTitle(f.name))}"><img loading="lazy" src="${esc(f.url)}" alt="${esc(figureTitle(f.name))}"><span>${esc(figureTitle(f.name))} ↗</span></button>`).join('');
}
async function loadTable(){
  const token=++tableToken,url=$('#research-table').value;
  if(!url){$('#research-data').innerHTML=`<p class="empty-message">${esc(t('no_artifacts'))}</p>`;return;}
  $('#research-data').innerHTML=`<p class="empty-message">${esc(t('loading'))}</p>`;
  try{
    const data=await api(url);if(token!==tableToken)return;
    $('#research-data').innerHTML=makeTable(data.columns,data.rows.map(row=>data.columns.map(c=>row[c])));
    // Keep research source cells and headers exactly as the authoritative Kazakh tables.
  }catch(e){if(token===tableToken)$('#research-data').innerHTML=`<p class="empty-message">${esc(errorText(e.error))}</p>`;}
}
function slot(path,title,kind='photo',symbol='◇'){
  const safe=/^\/(static\/assets\/(photos|media)\/[a-zA-Z0-9_.-]+)$/.test(path)?path:'';
  return `<div class="photo-slot ${kind}"><div class="slot-inner"><span class="slot-icon" aria-hidden="true">${symbol}</span><strong>${esc(title)}</strong><small>${esc(kind==='portrait'?'web_app'+safe:safe.split('/').at(-1)||'')}</small></div>${safe?`<img src="${esc(safe)}" alt="${esc(title)}" class="optional-image" loading="lazy">`:''}</div>`;
}
function externalUrl(value) {
  // Accept plain URLs and repair accidental Markdown wrappers in editable JSON.
  const raw=String(value??'').trim(),match=raw.match(/^\[[^\]]*\]\((https:\/\/[^\s]+)\)$/);
  try {const url=new URL(match?match[1]:raw);return url.protocol==='https:'?url.href:'';} catch(_){return '';}
}
function attachPhotoFallbacks(root=document) {
  $$('.optional-image',root).forEach(img=>{
    if(img.complete&&!img.naturalWidth){img.remove();return;}
    img.addEventListener('error',()=>img.remove(),{once:true});
  });
}
function allAchievements(){
  return [...(portfolio.achievements||[]),...(portfolio.extra_achievements||[]).filter(r=>r.enabled&&localized(r.title))];
}
function renderAchievements(){
  const awards=allAchievements();
  $('#achievements').innerHTML=awards.map(r=>`<li><p>${esc(localized(r.title))}</p></li>`).join('');
}
function renderMedia(){
  const media=portfolio.media||[];
  $('#media-grid').innerHTML=`<div class="media-track">${[...media,...media].map((r,i)=>{
    const duplicate=i>=media.length,url=externalUrl(r.url);
    return `<article class="media-card"${duplicate?' aria-hidden="true"':''}>${slot(r.image,r.source,'media','↗')}<div class="media-body"><div class="media-meta"><span>${esc(localized(r.type))}</span><span>${esc(r.date||'2026')}</span></div><h4>${esc(localized(r.title))}</h4><p>${esc(localized(r.description))}</p>${url?`<a class="media-link" href="${esc(url)}" target="_blank" rel="noopener noreferrer"${duplicate?' tabindex="-1"':''}><span>${esc(t('read_publication'))}</span><span aria-hidden="true">↗</span></a>`:''}</div></article>`;
  }).join('')}</div>`;
  attachPhotoFallbacks($('#media-grid'));
}
const CONTACT_ICONS={
  email:'<rect x="3" y="5" width="18" height="14" rx="3"/><path d="m4 7 8 6 8-6"/>',
  phone:'<path d="M8.5 3.5 6 3a2 2 0 0 0-2.3 1.5C2.2 12 12 21.8 19.5 20.3A2 2 0 0 0 21 18l-.5-2.5-4-1-1.5 2a13 13 0 0 1-7.5-7.5l2-1.5-1-4Z"/>',
  instagram:'<rect x="3" y="3" width="18" height="18" rx="5"/><circle cx="12" cy="12" r="4"/><circle cx="17.5" cy="6.5" r=".8" fill="currentColor" stroke="none"/>',
  telegram:'<path d="m21 4-3.2 16-5.6-4.2-3 3 .7-5L21 4ZM21 4 3 11l6.9 2.8"/>'
};
function contactIcon(key){return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${CONTACT_ICONS[key]}</svg>`;}
function renderContacts(){
  const c=portfolio.contacts||{},contacts=[];
  if(c.email&&/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(c.email))contacts.push({key:'email',href:'mailto:'+c.email,value:c.email});
  const phone=String(c.phone||'').replace(/[^\d+]/g,'');
  if(/^\+?\d{7,15}$/.test(phone))contacts.push({key:'phone',href:'tel:'+phone,value:c.phone});
  for(const key of ['instagram','telegram']){
    const url=externalUrl(c[key]);
    if(url)contacts.push({key,href:url,value:c[key+'_label']||new URL(url).pathname.replace(/^\//,'@'),external:true});
  }
  $('#contacts').innerHTML=contacts.length?contacts.map(r=>`<a class="contact-card" href="${esc(r.href)}"${r.external?' target="_blank" rel="noopener noreferrer"':''}><span class="contact-icon">${contactIcon(r.key)}</span><span class="contact-text"><span class="contact-channel">${esc(t('contact_'+r.key))}</span><strong>${esc(r.value)}</strong></span></a>`).join(''):`<p class="small muted">${esc(t('contact_not_set'))}</p>`;
}
function renderPortfolio(){
  if(!portfolio)return;
  const a=portfolio.author;
  $('#author-card').innerHTML=`<article class="author-card"><div class="author-photo">${slot(a.photo,t('photo_author'),'portrait','◉')}</div><div class="author-bio"><span class="badge">${esc(localized(a.role))}</span><h3>${esc(localized(a.name))}</h3><p>${esc(localized(a.school))}</p><p>${esc(localized(a.bio))}</p><div class="author-tags">${a.tags.map(tag=>`<span>${esc(localized(tag))}</span>`).join('')}</div><div class="supervisor"><span>${esc(t('supervisor'))}</span><strong>${esc(localized(a.supervisor))}</strong></div></div></article>`;
  renderAchievements();renderMedia();renderContacts();attachPhotoFallbacks($('#author-card'));
}
async function utilityCard(){
  const item=metrics?.tables.find(x=>x.name==='table_05_frozen_thresholds_transfer_kk');if(!item)return;
  try{
    const data=await api(item.url);
    const row=data.rows.find(r=>String(r['Мақсат']).includes('A')&&r['Жиын']==='Кеңейтілген'&&String(r['Режим']).includes('сезімтал')&&String(r['Бағалау']).startsWith('Сыртқы'));
    if(row){const v=row['Белгісі жоқтардағы қысқару, %'] ?? row['Белгісі жоқтардағы қысқару %'];if(v!=null){$('#hero-utility').textContent=number(v,1)+'%';$('#hero-utility-sub').textContent=t('stat_utility_note',{se:pct(row['Сезімталдық'])});}}
  }catch(_){}
}
function rerender(){saveValues();translatePage();renderLab();renderMetrics();renderPortfolio();renderResearch();utilityCard();}
$$('[data-lang]').forEach(b=>b.addEventListener('click',()=>{language=b.dataset.lang;localStorage.setItem('suzgi-language',language);rerender();}));
$('#menu').addEventListener('click',()=>{const open=$('#navlinks').classList.toggle('open');$('#menu').setAttribute('aria-expanded',String(open));});
$$('#navlinks a').forEach(a=>a.addEventListener('click',()=>{$('#navlinks').classList.remove('open');$('#menu').setAttribute('aria-expanded','false');}));
$$('[data-module]').forEach(b=>b.addEventListener('click',()=>{if(moduleName===b.dataset.module)return;saveValues();invalidate();moduleName=b.dataset.module;contour=moduleName==='screening'?'extended':'full';preset=-1;renderLab();}));
$('#contours').addEventListener('click',e=>{const b=e.target.closest('[data-contour]');if(!b)return;saveValues();invalidate();contour=b.dataset.contour;renderLab();});
$('#presets').addEventListener('click',e=>{const b=e.target.closest('[data-preset]');if(!b)return;preset=Number(b.dataset.preset);formValues[moduleName]={...schema.presets[moduleName][preset]};invalidate();renderLab();});
$('#fields').addEventListener('input',()=>{saveValues();preset=-1;invalidate();$$('[data-preset]').forEach(b=>b.classList.remove('selected'));updateIndices();});
$('#prediction-form').addEventListener('submit',async e=>{
  e.preventDefault();const token=++requestToken;$('#form-error').hidden=true;$('#predict-button').disabled=true;explanation=null;
  const body={feature_set:contour,features:selectedValues()};
  $('#results-panel').innerHTML=`<div class="loading"><span class="spinner"></span>${esc(t('loading'))}</div>`;
  try{
    const data=await api('/api/predict/'+moduleName,body);if(token!==requestToken)return;
    currentResult=data;requestBody=body;renderPrediction();
  }catch(err){if(token!==requestToken)return;currentResult=null;renderPrediction();$('#form-error').textContent=errorText(err.error,err.fields);$('#form-error').hidden=false;}
  finally{if(token===requestToken)$('#predict-button').disabled=false;}
});
$('#results-panel').addEventListener('click',async e=>{
  if(!e.target.closest('#explain-button')||!requestBody||explanationPending)return;
  const token=requestToken;explanationPending=true;renderPrediction();
  try{const data=await api('/api/explain/'+moduleName,requestBody);if(token===requestToken)explanation=data;}
  catch(err){if(token===requestToken){$('#form-error').textContent=errorText(err.error);$('#form-error').hidden=false;}}
  finally{if(token===requestToken){explanationPending=false;renderPrediction();}}
});
$$('[data-target]').forEach(b=>b.addEventListener('click',()=>{currentTarget=b.dataset.target;renderMetrics();}));
$('#research-stage').addEventListener('change',renderResearch);$('#research-table').addEventListener('change',loadTable);
$('#figure-gallery').addEventListener('click',e=>{const b=e.target.closest('[data-figure]');if(!b)return;$('#figure-large').src=b.dataset.figure;$('#figure-large').alt=b.dataset.caption;$('#figure-caption').textContent=b.dataset.caption;$('#figure-dialog').showModal();});
$('#close-figure').addEventListener('click',()=>$('#figure-dialog').close());
$('#figure-dialog').addEventListener('click',e=>{if(e.target===$('#figure-dialog'))$('#figure-dialog').close();});
$('#feedback-form').addEventListener('submit',async e=>{
  e.preventDefault();const form=e.currentTarget,button=$('button',form);button.disabled=true;
  const body=Object.fromEntries(new FormData(form));body.consent=form.elements.consent.checked;body.language=language;
  try{const r=await api('/api/feedback',body);$('#feedback-status').textContent=t('feedback_success',{id:r.id});form.reset();}
  catch(err){$('#feedback-status').textContent=errorText(err.error);}
  finally{button.disabled=false;}
});
async function init(){
  translatePage();
  const results=await Promise.allSettled([api('/api/schema'),api('/api/health'),api('/api/metrics'),api('/api/portfolio')]);
  if(results[0].status==='fulfilled'){schema=results[0].value;for(const m of ['screening','progression'])formValues[m]={...schema.presets[m][0]};}else{$('#form-error').textContent=t('error_network');$('#form-error').hidden=false;$('#predict-button').disabled=true;}
  if(results[1].status==='fulfilled')health=results[1].value;
  if(results[2].status==='fulfilled')metrics=results[2].value;
  if(results[3].status==='fulfilled')portfolio=results[3].value;
  renderLab();renderMetrics();renderPortfolio();renderResearch();utilityCard();
}
init();
