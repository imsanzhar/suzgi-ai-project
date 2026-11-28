"""Read-only inference. No fitting, cohort loading, or external-test access."""
from __future__ import annotations
import copy
import csv
import numbers
import os
import subprocess
import hashlib
import json
import math
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path, PureWindowsPath

TARGETS = ('target_a_signal', 'target_b_acr30')
SETS = ('basic', 'cbc', 'extended')
BASIC = ['age_years','sex_female','bmi_kg_m2','sbp_mean_mmhg','dbp_mean_mmhg']
CBC = BASIC + ['hgb_g_l','rbc_10e12_l','wbc_10e9_l','plt_10e9_l','hct_pct','mcv_fl','mch_pg','rdw_pct']
EXTENDED = CBC + ['hba1c_pct','glucose_mmol_l','total_chol_mmol_l','triglycerides_mmol_l','serum_albumin_g_l']
FULL = ['age','gender','SBP','BMI','Hb','Alb','eGFR','UPCR','urinary occult blood','hypertension','prevalence of CVD','diabetes','use of RAASi','use of CCB','use of diuretics','etiology of CKD']
LITE = [c for c in FULL if c not in ('eGFR','UPCR')] + ['dip-stick proteinuria']
# Exact Stage-3 units: glucose/TG mmol/L, Hb/albumin g/L; ROUTE Hb/Alb g/dL.
SPECS = {}
def field(name, lo, hi, step=1, unit='', choices=None):
    SPECS[name] = dict(name=name, min=lo, max=hi, step=step, unit=unit, choices=choices)
field('age_years',18,80,1,'years'); field('sex_female',0,1,1,'',{'0':'male','1':'female'})
field('bmi_kg_m2',10,80,.1,'bmi');field('sbp_mean_mmhg',60,260,1,'pressure');field('dbp_mean_mmhg',30,160,1,'pressure')
for name,lo,hi,step,unit in [('hgb_g_l',40,240,1,'g_l'),('rbc_10e12_l',1,9,.01,'rbc'),('wbc_10e9_l',.1,100,.1,'cells'),('plt_10e9_l',1,1500,1,'cells'),('hct_pct',10,70,.1,'percent'),('mcv_fl',40,150,.1,'fl'),('mch_pg',10,50,.1,'pg'),('rdw_pct',8,35,.1,'percent'),('LBDNENO',0,80,.1,'cells'),('LBDLYMNO',0,50,.1,'cells'),('hba1c_pct',3,20,.1,'percent'),('glucose_mmol_l',1,40,.1,'mmol'),('total_chol_mmol_l',1,20,.1,'mmol'),('triglycerides_mmol_l',.1,30,.1,'mmol'),('serum_albumin_g_l',10,60,1,'g_l'),('LBDHDD',5,200,1,'mg_dl')]:field(name,lo,hi,step,unit)
field('age',18,100,1,'years');field('gender',1,2,1,'',{'1':'male','2':'female'})
for name,lo,hi,step,unit in [('SBP',60,260,1,'pressure'),('BMI',10,80,.1,'bmi'),('Hb',4,24,.1,'g_dl'),('Alb',1,6,.1,'g_dl'),('eGFR',1,160,.1,'egfr'),('UPCR',0,30,.01,'upcr')]:field(name,lo,hi,step,unit)
for name in ['hypertension','prevalence of CVD','diabetes','use of RAASi','use of CCB','use of diuretics']:field(name,0,1,1,'',{'0':'no','1':'yes'})
# Preserve original dataset codes; etiology mapping is not guessed.
field('etiology of CKD',1,4,1,'',{str(i):'code_'+str(i) for i in range(1,5)})
field('urinary occult blood',-1,3,1,'',{str(i):'code_'+str(i) for i in [-1,0,1,2,3]})
field('dip-stick proteinuria',-1,4,1,'',{str(i):'code_'+str(i) for i in [-1,0,1,2,3,4]})

SCREEN_PRESETS = [dict(zip(EXTENDED+['LBDNENO','LBDLYMNO'],v)) for v in [
[34,0,23,116,74,146,4.8,5.8,240,43,89,30,12.5,5.2,4.8,4.4,1.0,45,3.2,2.0],
[58,1,29,138,82,128,4.4,7.1,275,39,89,29,14.0,6.2,6.3,5.4,2.1,41,4.5,1.6],
[70,0,33,164,86,119,4.1,8.6,310,37,90,29,15.2,8.0,9.1,6.2,3.1,38,6.0,1.3]]]
ROUTE_PRESETS = [dict(zip(FULL+['dip-stick proteinuria'],v)) for v in [
[48,2,122,23,13.4,4.2,57,.12,-1,1,0,0,1,0,0,4,-1],
[67,1,142,26,11.8,3.7,35,1.1,0,1,0,1,1,1,0,2,1],
[74,1,164,28,9.8,3.1,18,4.0,1,1,1,1,1,1,1,2,3]]]

class APIError(Exception):
    def __init__(self, code, status=400, fields=None):
        super().__init__(code);self.code=code;self.status=status;self.fields=fields or []

def read_json(path, default=None):
    try:return json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:return default

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def scalar_json(value):
    if isinstance(value,dict):return {str(k):scalar_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [scalar_json(v) for v in value]
    if isinstance(value,numbers.Integral):return int(value) if not isinstance(value,bool) else value
    if isinstance(value,numbers.Real):return float(value) if math.isfinite(value) else None
    return value

def csv_records(path,limit=None):
    def cell(value):
        if value is None or value.strip().lower() in ('','nan','na','null'):return None
        if re.fullmatch(r'[-+]?\d+',value):return int(value)
        if re.fullmatch(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?',value):
            v=float(value);return v if math.isfinite(v) else None
        return value
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        columns=list(reader.fieldnames or []);rows=[];count=0
        for record in reader:
            count+=1
            if limit is None or len(rows)<limit:
                rows.append({k:cell(v) for k,v in record.items() if k is not None})
    return columns,rows,count

class ModelService:
    def __init__(self,root):
        self.root=Path(root).resolve();self.models={};self.errors={};self.origins={};self.lock=threading.RLock();self.cache=OrderedDict()
        self.config3=read_json(self.root/'configs/stage_03_locked.json',{})
        self.config4=read_json(self.root/'configs/stage_04_locked.json',{})
        self.manifest3=read_json(self.root/'outputs/stage_03/model_manifest.json',[]) or []
        self.manifest4=read_json(self.root/'outputs/stage_04/model_manifest.json',[]) or []
        if isinstance(self.manifest3,dict):self.manifest3=self.manifest3.get('models',[])
        if isinstance(self.manifest4,dict):self.manifest4=self.manifest4.get('models',[])
        self.columns={**{s:self.config3.get('plans',{}).get(s,{}).get('inputs',v) for s,v in [('basic',BASIC),('cbc',CBC+['LBDNENO','LBDLYMNO']),('extended',EXTENDED+['LBDNENO','LBDLYMNO'])]},**{s:self.config4.get('features',{}).get(s,v) for s,v in [('full',FULL),('lite',LITE)]}}
        self.verified_predictions={};self.worker_stats={}
        self._load()

    def _safe(self,relative):
        parts=PureWindowsPath(str(relative)).parts
        if PureWindowsPath(str(relative)).is_absolute():raise ValueError('absolute_manifest_path')
        path=self.root.joinpath(*parts).resolve()
        if not path.is_relative_to(self.root):raise ValueError('unsafe_manifest_path')
        return path

    def _one(self,key,candidates,record,stage):
        try:
            path=next((p for p in candidates if p.is_file()),None)
            if path is None:raise FileNotFoundError('model_missing')
            expected=record.get('sha256')
            if stage==3 and path.parent==self.root/'outputs/stage_05/cache/models':
                replay=read_json(path.with_suffix('.replay.json'),{})
                if replay:expected=replay.get('sha256')
            if not expected:raise ValueError('model_checksum_missing')
            if sha(path)!=expected:raise ValueError('model_checksum_mismatch')
            filename=str(path.relative_to(self.root)).replace('\\','/')
            self.models[key]={'file':filename,'sha256':expected,'stage':stage,
                              'thresholds':record.get('thresholds',{})}
            self.origins[key]={'file':filename,'sha256':expected}
        except Exception as exc:self.errors[key]=str(exc)[:240]

    def _load(self):
        # Verify files without unpickling or importing scientific libraries.
        worker=Path(__file__).with_name('inference_worker.py')
        for stage,module in [(3,'stage_03_ensembles_fe'),(4,'stage_04_ckd_route')]:
            keys=[t+'__'+s for t in TARGETS for s in SETS] if stage==3 else ['full','lite']
            if not worker.is_file() or not any(p.is_file() for p in
                    [self.root/'src'/f'{module}.py',self.root/f'{module}.py']):
                for key in keys:self.errors[key]='inference_worker_or_source_missing'
                continue
            if stage==3:
                for t in TARGETS:
                    for s in SETS:
                        key=t+'__'+s
                        rec=next((r for r in self.manifest3 if r.get('target')==t and r.get('feature_set')==s),{})
                        try:
                            candidates=[self._safe(rec['path'])] if rec.get('path') else []
                            candidates += [self.root/f'models/stage_03/frozen_{key}.joblib',self.root/f'outputs/stage_03/frozen_{key}.joblib',self.root/f'outputs/stage_05/cache/models/{key}.joblib']
                            self._one(key,candidates,rec,3)
                        except Exception as exc:self.errors[key]=str(exc)[:240]
            else:
                for s in ['full','lite']:
                    rec=next((r for r in self.manifest4 if r.get('feature_set')==s),{})
                    try:self._one(s,[self._safe(rec.get('file',f'outputs/stage_04/frozen_{s}.joblib'))],rec,4)
                    except Exception as exc:self.errors[s]=str(exc)[:240]

    def _run(self,key,s,rows):
        descriptor=self._get(key)
        request={**descriptor,'root':str(self.root),'feature_set':s,
                 'columns':self.columns[s],'rows':rows}
        if descriptor['stage']==3:request['target']=key.rsplit('__',1)[0]
        env=os.environ.copy()
        for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                  'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):env[k]='1'
        try:
            timeout=float(os.environ.get('SUZGI_INFERENCE_TIMEOUT','150'))
            process=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('inference_worker.py'))],
                input=json.dumps(request,ensure_ascii=False),text=True,encoding='utf-8',
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=timeout)
            if not process.stdout.strip():
                raise RuntimeError('worker_exit_'+str(process.returncode)+': '+process.stderr[-180:])
            result=json.loads(process.stdout)
            if process.returncode or result.get('error'):
                detail=result.get('detail') or 'inference_worker_failed'
                raise RuntimeError(str(detail))
            values=result.get('probabilities')
            if not isinstance(values,list) or len(values)!=len(rows) or any(
                not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in values):
                raise ValueError('invalid_model_output')
            self.verified_predictions[key]=True
            self.worker_stats[key]={'peak_rss_mb':result.get('worker_peak_rss_mb'),'source':result.get('source')}
            self.errors.pop(key,None)
            return result
        except subprocess.TimeoutExpired:
            self.errors[key]='inference_timeout';raise APIError('inference_failed',503)
        except Exception as exc:
            # Keep actionable details in /api/health, never fabricate a probability.
            self.errors[key]=('inference_worker_error: '+str(exc))[:240]
            raise APIError('inference_failed',503) from exc

    def schema(self):
        return {'fields':SPECS,'columns':self.columns,'presets':{'screening':SCREEN_PRESETS,'progression':ROUTE_PRESETS}}

    def health(self):
        ready={s:all(t+'__'+s in self.models for t in TARGETS) for s in SETS}
        return {'status':'ready_on_demand' if len(self.models)==8 else 'partial' if self.models else 'artifacts_required',
                'screening':ready,'progression':{s:s in self.models for s in ['full','lite']},
                'models_loaded':0,'models_available':len(self.models),'models_expected':8,
                'loading_mode':'isolated_on_demand','training_enabled':False,
                'external_cohort_access':False,'diagnostics':dict(self.errors),'provenance':self.origins,
                'inference_verified':dict(self.verified_predictions),'last_worker_memory':dict(self.worker_stats)}

    def validate(self,module,body):
        if not isinstance(body,dict):raise APIError('invalid_request')
        s=body.get('feature_set','extended' if module=='screening' else 'full')
        if s not in (SETS if module=='screening' else ('full','lite')):raise APIError('invalid_contour')
        supplied=body.get('features')
        if not isinstance(supplied,dict):raise APIError('invalid_request')
        allowed=self.columns[s]
        if any(c not in SPECS for c in allowed):raise APIError('unsupported_schema',503)
        extra=set(supplied)-set(allowed)
        if extra:raise APIError('unexpected_features',400,sorted(extra))
        vals={};bad=[]
        for c in allowed:
            spec=SPECS[c];value=supplied.get(c)
            if value is None or isinstance(value,bool):bad.append(c);continue
            try:value=float(value)
            except (ValueError,TypeError):bad.append(c);continue
            if not math.isfinite(value) or not spec['min']<=value<=spec['max'] or (spec['choices'] and str(int(value)) not in spec['choices']) or (spec['choices'] and value!=int(value)):bad.append(c);continue
            vals[c]=value
        if bad:raise APIError('invalid_fields',400,bad)
        if module=='screening' and vals['sbp_mean_mmhg']<=vals['dbp_mean_mmhg']:raise APIError('blood_pressure_order')
        return s,vals

    def _get(self,key):
        if key not in self.models:raise APIError('model_unavailable',503)
        return self.models[key]

    def _compute(self,module,s,vals):
        start=time.perf_counter()
        if module=='screening':
            results=[]
            for target in TARGETS:
                result=self._run(target+'__'+s,s,[vals]);p=result['probabilities'][0]
                results.append({'target':target,'probability':p,'thresholds':[
                    {'mode':k,'threshold':float(v),'positive':p>=v} for k,v in result['thresholds'].items()]})
            return {'module':module,'feature_set':s,'results':results,
                    'elapsed_ms':round((time.perf_counter()-start)*1000,2),'method':'mean_of_five_calibrated_folds'}
        result=self._run(s,s,[vals]);rows=[]
        for fold in result['folds']:
            rows.append({'probability':fold['probabilities'][0],'cuts':fold['cuts'],
                         'group':fold['groups'][0],'thresholds':fold['thresholds']})
        counts=[sum(row['group']==g for row in rows) for g in range(3)]
        group=max(range(3),key=lambda g:(counts[g],g))
        return {'module':module,'feature_set':s,'probability':result['probabilities'][0],
                'group':group,'folds':rows,'category_method':'frozen_fold_tertiles_majority_ties_higher',
                'category_validation':'interface_summary_not_new_validated_global_cutoff',
                'elapsed_ms':round((time.perf_counter()-start)*1000,2),'method':'mean_of_five_calibrated_folds'}

    def predict(self,module,body):
        started=time.perf_counter()
        s,vals=self.validate(module,body)
        key=json.dumps([module,s,vals],sort_keys=True)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key);r=copy.deepcopy(self.cache[key]);r['cache_hit']=True
                r['model_compute_ms']=r['elapsed_ms'];r['elapsed_ms']=round((time.perf_counter()-started)*1000,2)
                return r
            r=self._compute(module,s,vals);r['cache_hit']=False
            self.cache[key]=copy.deepcopy(r)
            while len(self.cache)>16:self.cache.popitem(last=False)
            return r

    def explain(self,module,body):
        """Actual model response to one-field substitutions. NOT SHAP or causal effects."""
        s,vals=self.validate(module,body)
        ref=(SCREEN_PRESETS if module=='screening' else ROUTE_PRESETS)[0]
        cols=self.columns[s]
        rows=[vals]+[{**vals,c:ref[c]} for c in cols]
        with self.lock:
            key=('target_b_acr30__'+s) if module=='screening' else s
            probabilities=self._run(key,s,rows)['probabilities']
        effects=[{'feature':c,'effect':float(probabilities[0]-probabilities[i+1]),'value':vals[c],'reference':ref[c]} for i,c in enumerate(cols)]
        effects.sort(key=lambda r:abs(r['effect']),reverse=True)
        return {'method':'one_feature_reference_substitution','additive':False,'reference':'illustrative_profile_1_not_cohort_average','target':'target_b_acr30' if module=='screening' else '24_month_progression','probability':float(probabilities[0]),'effects':effects[:10]}

    def metrics(self):
        path=self.root/'outputs/stage_05/external_metrics.json'
        ext=read_json(path,{}) or {}
        # Source tables, not hardcoded performance claims, are the public record.
        progression=[];p=self.root/'tables_kk/table_04_model_comparison_kk.csv';progression_source=p
        if p.is_file():
            columns,records,_=csv_records(p)
            need={'Контур','Модель','Өлшем','Баға'}
            if need.issubset(columns):
                for r in records:
                    if r.get('Модель')!='Таңдалған және калибрленген рәсім':continue
                    metric=str(r['Өлшем']);key='auc' if metric.startswith('ROC-AUC') else 'ap' if metric.startswith('PR-AUC') else 'brier' if 'Брайер' in metric else None
                    if key:progression.append({'feature_set':'lite' if 'Жеңіл' in str(r['Контур']) else 'full','metric':key,'point':r['Баға'],'ci':[r.get('95% ДИ төмен'),r.get('95% ДИ жоғары')]})
        figures=[]
        for stage in (3,4,5):
            for f in sorted((self.root/'figures_kk').glob(f'fig_0{stage}_*.png')):
                figures.append({'stage':stage,'name':f.name,'url':'/research/figures/'+f.name})
        tables=[]
        for stage in (3,4,5):
            for p in sorted((self.root/'tables_kk').glob(f'table_0{stage}_*.csv')):
                if not re.search(r'(catalog|cohort|comparison|metrics|subgroup|threshold|master|shap|ablation|sensitivity|risk|bootstrap|features|frozen|missingness|acr)',p.name):continue
                tables.append({'stage':stage,'name':p.stem,'url':'/api/table/'+p.name})
        cohort4=read_json(self.root/'outputs/stage_04/cohort_audit.json',{})
        return scalar_json({'external':ext,'progression':progression,'figures':figures,'tables':tables,'identity_audit':read_json(self.root/'outputs/stage_05/model_oof_identity_audit.json',None),'cohort_route':cohort4,'sources':{'external':str(path.relative_to(self.root)) if path.is_file() else None,'progression':str(progression_source.relative_to(self.root)) if progression else None},'missing_external_metrics':not bool(ext)})
