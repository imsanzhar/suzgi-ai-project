"""Read-only inference. No fitting, cohort loading, or external-test access."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path, PureWindowsPath
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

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
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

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
        self._load()
        # Warm only published synthetic examples: no training or cohort access.
        # This makes one-click presentation cases immediate after server startup.
        for module,sets,presets in [('screening',SETS,SCREEN_PRESETS),('progression',('full','lite'),ROUTE_PRESETS)]:
            for feature_set in sets:
                ready=all(t+'__'+feature_set in self.models for t in TARGETS) if module=='screening' else feature_set in self.models
                if not ready:continue
                for example in presets:
                    if not all(c in example for c in self.columns[feature_set]):continue
                    try:self.predict(module,{'feature_set':feature_set,'features':{c:example[c] for c in self.columns[feature_set]}})
                    except Exception:pass

    def _module(self,name,candidates):
        if name in sys.modules:return
        for path in candidates:
            if path.is_file():
                spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
                sys.modules[name]=module
                try:spec.loader.exec_module(module)
                except Exception:
                    sys.modules.pop(name,None);raise
                return
        raise FileNotFoundError('source_module_missing: '+name)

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
            # Only trusted project artifacts may be deserialized; no file upload endpoint.
            model=joblib.load(path)
            if not callable(getattr(model,'predict_proba',None)):raise ValueError('invalid_model_interface')
            if len(getattr(model,'folds',[]))!=5:raise ValueError('five_folds_required')
            if stage==3:
                thresholds=getattr(model,'thresholds',None)
                if not thresholds or not {'se85','youden','top20'}.issubset(thresholds):raise ValueError('frozen_thresholds_missing')
                if record.get('thresholds') and any(abs(float(v)-float(thresholds.get(k,-1)))>1e-12 for k,v in record['thresholds'].items()):raise ValueError('threshold_manifest_mismatch')
            else:
                for fold in model.folds:
                    cuts=fold.cuts[fold.selected]
                    if len(cuts)!=2 or not 0<=cuts[0]<=cuts[1]<=1:raise ValueError('frozen_risk_cuts_missing')
            self.models[key]=model;self.origins[key]={'file':str(path.relative_to(self.root)).replace('\\','/'),'sha256':expected}
        except Exception as exc:self.errors[key]=str(exc)[:240]

    def _load(self):
        for stage,module in [(3,'stage_03_ensembles_fe'),(4,'stage_04_ckd_route')]:
            try:
                self._module(module,[self.root/'src'/f'{module}.py',self.root/f'{module}.py',self.root/f'outputs/stage_05/cache/source/{module}.py'])
            except Exception as exc:
                for key in ([t+'__'+s for t in TARGETS for s in SETS] if stage==3 else ['full','lite']):self.errors[key]=str(exc)[:240]
                continue
            if stage==3:
                replay_paths=[self.root/'src/stage_05_external_validation.py',self.root/'stage_05_external_validation.py']
                if any(p.is_file() for p in replay_paths):
                    try:self._module('stage_05_external_validation',replay_paths)
                    except Exception:pass
                for t in TARGETS:
                    for s in SETS:
                        key=t+'__'+s;rec=next((r for r in self.manifest3 if r.get('target')==t and r.get('feature_set')==s),{})
                        candidates=[self._safe(rec['path'])] if rec.get('path') else []
                        candidates += [self.root/f'models/stage_03/frozen_{key}.joblib',self.root/f'outputs/stage_03/frozen_{key}.joblib',self.root/f'outputs/stage_05/cache/models/{key}.joblib']
                        self._one(key,candidates,rec,3)
            else:
                for s in ['full','lite']:
                    rec=next((r for r in self.manifest4 if r.get('feature_set')==s),{})
                    candidates=[self._safe(rec.get('file',f'outputs/stage_04/frozen_{s}.joblib'))]
                    self._one(s,candidates,rec,4)

    def schema(self):
        return {'fields':SPECS,'columns':self.columns,'presets':{'screening':SCREEN_PRESETS,'progression':ROUTE_PRESETS}}

    def health(self):
        ready={s:all(t+'__'+s in self.models for t in TARGETS) for s in SETS}
        return {'status':'ready' if len(self.models)==8 else 'partial' if self.models else 'artifacts_required','screening':ready,'progression':{s:s in self.models for s in ['full','lite']},'models_loaded':len(self.models),'models_expected':8,'training_enabled':False,'external_cohort_access':False,'diagnostics':self.errors,'provenance':self.origins}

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
        frame=pd.DataFrame([vals],columns=self.columns[s]);start=time.perf_counter()
        with threadpool_limits(limits=1):
            if module=='screening':
                results=[]
                for t in TARGETS:
                    model=self._get(t+'__'+s);p=float(model.predict_proba(frame)[0,1])
                    if not math.isfinite(p) or not 0<=p<=1:raise APIError('invalid_model_output',503)
                    results.append({'target':t,'probability':p,'thresholds':[{'mode':k,'threshold':float(v),'positive':p>=v} for k,v in model.thresholds.items()]})
                return {'module':module,'feature_set':s,'results':results,'elapsed_ms':round((time.perf_counter()-start)*1000,2),'method':'mean_of_five_calibrated_folds'}
            model=self._get(s)
            foldp=np.array([float(f.probability(frame)[0]) for f in model.folds])
            if not np.all(np.isfinite(foldp)) or np.any((foldp<0)|(foldp>1)):raise APIError('invalid_model_output',503)
            rows=[]
            for f,p in zip(model.folds,foldp):
                cuts=[float(v) for v in f.cuts[f.selected]]
                rows.append({'probability':float(p),'cuts':cuts,'group':int(np.searchsorted(cuts,p,side='left')),'thresholds':{k:float(v) for k,v in f.thresholds[f.selected].items()}})
            counts=np.bincount([r['group'] for r in rows],minlength=3)
            group=int(np.flatnonzero(counts==counts.max())[-1])
            return {'module':module,'feature_set':s,'probability':float(foldp.mean()),'group':group,'folds':rows,'category_method':'frozen_fold_tertiles_majority_ties_higher','category_validation':'interface_summary_not_new_validated_global_cutoff','elapsed_ms':round((time.perf_counter()-start)*1000,2),'method':'mean_of_five_calibrated_folds'}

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
            while len(self.cache)>128:self.cache.popitem(last=False)
            return r

    def explain(self,module,body):
        """Actual model response to one-field substitutions. NOT SHAP or causal effects."""
        s,vals=self.validate(module,body)
        ref=(SCREEN_PRESETS if module=='screening' else ROUTE_PRESETS)[0]
        cols=self.columns[s]
        rows=[vals]+[{**vals,c:ref[c]} for c in cols]
        frame=pd.DataFrame(rows,columns=cols)
        with self.lock,threadpool_limits(limits=1):
            key=('target_b_acr30__'+s) if module=='screening' else s
            probabilities=np.asarray(self._get(key).predict_proba(frame))[:,1]
        effects=[{'feature':c,'effect':float(probabilities[0]-probabilities[i+1]),'value':vals[c],'reference':ref[c]} for i,c in enumerate(cols)]
        effects.sort(key=lambda r:abs(r['effect']),reverse=True)
        return {'method':'one_feature_reference_substitution','additive':False,'reference':'illustrative_profile_1_not_cohort_average','target':'target_b_acr30' if module=='screening' else '24_month_progression','probability':float(probabilities[0]),'effects':effects[:10]}

    def metrics(self):
        path=self.root/'outputs/stage_05/external_metrics.json'
        ext=read_json(path,{}) or {}
        # Source tables, not hardcoded performance claims, are the public record.
        progression=[];p=self.root/'tables_kk/table_04_model_comparison_kk.csv';progression_source=p
        if p.is_file():
            d=pd.read_csv(p)
            need={'Контур','Модель','Өлшем','Баға'}
            if need.issubset(d.columns):
                for _,r in d[d['Модель'].eq('Таңдалған және калибрленген рәсім')].iterrows():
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
