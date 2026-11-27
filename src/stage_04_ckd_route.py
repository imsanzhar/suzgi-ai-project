"""Suzgi AI Stage 4: baseline-only competing-risk prediction at 24 months.

Seven ML classifiers model monthly multinomial hazards (no event/progression/
death), NOT complete-case binary labels. A ridge cause-specific Cox pair is a
survival reference. Cross-fitted IPCW is used for horizon metrics, calibration,
stacking and blending. NHANES patient files are never opened.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import textwrap
import time
import traceback
import warnings
import zipfile
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
from sklearn.base import ClassifierMixin, BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

sys.modules.setdefault("stage_04_ckd_route", sys.modules[__name__])
VERSION = "4.0.0"
SEED, TAU, EPS = 42, 24, 1e-8
EXPECTED_MD5 = "ebd447258828b54d6c137c81e545f540"
EXPECTED_SHA = "ba139b8300225f454d25f6e060784d05644940439033b9d247355bcf7b29776e"
SCHEMA = ['ID','gender','age','SBP','BMI','etiology of CKD','Hb','Alb','Cr','eGFR','CKD_stage','CKD category',
 'dip-stick proteinuria','proteinuria','urinary occult blood','UPCR','UPCR category','hypertension','prevalence of CVD',
 'diabetes','use of RAASi','use of CCB','use of diuretics','eGFR(0M)','50%eGFR','eGFR(6M)','50%eGFR_reached(6M)',
 'eGFR(12M)','50%eGFR_reached(12M)','eGFR(18M)','50%eGFR1_reached(18M)','eGFR(24M)','50%eGFR_reached(24M)',
 'eGFR(30M)','50%eGFR_reached(30M)','eGFR(36M)','50%eGFR_reached(36M)','eGFR(last visit)',
 'observational duration','50%eGFR_reached','50%eGFR_duration','RRT','RRT_duration','HD or PD','CKD progression',
 'CKD progression_duration','death','death_duration','development of CVD','development of CVD_duration','≥6M followed']
FULL = ['age','gender','SBP','BMI','Hb','Alb','eGFR','UPCR','urinary occult blood','hypertension','prevalence of CVD',
        'diabetes','use of RAASi','use of CCB','use of diuretics','etiology of CKD']
LITE = [c for c in FULL if c not in ('eGFR','UPCR')] + ['dip-stick proteinuria']
FEATURES = {'full': FULL, 'lite': LITE}
SET_KK = {'full':'Толық бастапқы контур','lite':'Жеңілдетілген контур'}
CATEGORICAL = ['gender','etiology of CKD','urinary occult blood','hypertension','prevalence of CVD','diabetes',
               'use of RAASi','use of CCB','use of diuretics','dip-stick proteinuria']
BLOCKED = [c for c in SCHEMA if c not in set(FULL+LITE)]
ALGORITHMS = ('Cox_ridge','CatBoost','XGBoost','LightGBM','GradientBoosting','ExtraTrees','RandomForest','LogisticRegression')
KK = dict(zip(FULL+['dip-stick proteinuria','log1p_UPCR'],
 ['Жасы','Жынысы','Систолалық қысым','Дене салмағының индексі','Гемоглобин','Қан альбумині','Бастапқы eGFR',
  'Зәрдегі ақуыз/креатинин','Зәрдегі жасырын қан','Гипертония','Жүрек-қантамыр ауруы','Қант диабеті','RAAS тежегіші',
  'Кальций өзекшесінің блокаторы','Диуретик','СБА себебі','Тест-жолақтағы ақуыз','Протеинурия логарифмі']))
METRICS = {'ap':'PR-AUC (IPCW)','auc':'ROC-AUC (24 ай, IPCW)','brier':'Брайер бағасы (IPCW)',
           'logloss':'Логарифмдік шығын (IPCW)','ece':'Калибрлеу қатесі (IPCW)','cindex':'C-index (себептік, қосымша)'}
MODE_KK = {'se85':'Жоғары сезімталдық','youden':'Юден шегі','f1':'F1 оңтайлы шегі','top20':'Жоғары тәуекелдің 20%-ы'}
VARIANT_KK = {'raw':'Индекстерге дейін','fe':'Индекстерден кейін','final':'Таңдалған және калибрленген рәсім',
              'winner_raw':'Таңдалған рәсім: калибрлеуге дейін','blend':'Салмақталған ансамбль',
              'stack0.1':'OOF Stacking C=0.1','stack1':'OOF Stacking C=1'}
LOG = logging.getLogger('stage_04')
CHECKS, CATALOG, READS = {}, [], []


def checked(name, condition, detail):
    CHECKS[name] = {'status':'PASS' if condition else 'FAIL','detail':str(detail)}
    if not condition: raise RuntimeError(f'{name}: {detail}')


def digest(p, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def write_json(p, value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8')


def read_metadata(root, relative, archive):
    p = root/relative
    if p.is_file():
        READS.append({'path':str(p),'sha256':digest(p)})
        return json.loads(p.read_text(encoding='utf-8-sig'))
    for zpath in (root/'feedback'/archive, root/archive):
        if zpath.is_file():
            with zipfile.ZipFile(zpath) as z:
                value = z.read(relative)
            READS.append({'path':str(zpath)+'::'+relative,'sha256':hashlib.sha256(value).hexdigest()})
            return json.loads(value.decode('utf-8-sig'))
    raise FileNotFoundError(f'Не найдены {relative} или {archive}')


def outcomes(d, truncate_at_labs=False):
    prog, death = d['CKD progression'].eq(1).to_numpy(), d.death.eq(1).to_numpy()
    tp, td = d['CKD progression_duration'].to_numpy(float), d.death_duration.to_numpy(float)
    event = np.where(prog & (~death | (tp<=td)),1,np.where(death,2,0))
    t = np.where(event==1,tp,np.where(event==2,td,d['observational duration']))
    if truncate_at_labs:
        end = d['observational duration'].to_numpy(float)
        event = np.where(t<=end,event,0)
        t = np.minimum(t,end)
    return np.asarray(t,float),event.astype(int)


def cohort(root, supplied):
    candidates = [supplied] if supplied else [root/'data/raw/ckd_route/ROUTE_proteinuria_dataset.xlsx',root/'ROUTE_proteinuria_dataset.xlsx']
    p = next((p for p in candidates if p and p.is_file()),None)
    if p is None: raise FileNotFoundError('Нужен data/raw/ckd_route/ROUTE_proteinuria_dataset.xlsx или --data PATH')
    checked('no_nhanes_input_path','nhanes' not in str(p).lower(),p)
    checked('xlsx_checksum',digest(p)==EXPECTED_SHA and digest(p,'md5')==EXPECTED_MD5,'Original CKD-ROUTE Excel, SHA-256 + MD5')
    READS.append({'path':str(p),'sha256':digest(p)})
    with pd.ExcelFile(p,engine='openpyxl') as x:
        checked('all_sheets',x.sheet_names==['Sheet 1'],x.sheet_names)
        d = pd.read_excel(x,sheet_name='Sheet 1')
    checked('schema',d.columns.tolist()==SCHEMA and d.shape==(1138,51),d.shape)
    checked('unique_id',d.ID.notna().all() and d.ID.nunique()==len(d),'1138 unique IDs')
    for c in ['CKD progression','50%eGFR_reached','RRT','death']:
        checked('binary_'+c,d[c].isin([0,1]).all(),c)
    checked('composite',d['CKD progression'].eq((d['50%eGFR_reached'].eq(1)|d.RRT.eq(1)).astype(int)).all(),'CKD progression = >50% loss OR RRT')
    checked('baseline_egfr_duplicate',np.allclose(d.eGFR,d['eGFR(0M)']),'Only eGFR retained, eGFR(0M)/Cr/stages excluded from X')
    first = np.minimum(np.where(d['50%eGFR_reached']==1,d['50%eGFR_duration'],np.inf),np.where(d.RRT==1,d.RRT_duration,np.inf))
    checked('composite_time',np.allclose(first[d['CKD progression']==1],d.loc[d['CKD progression']==1,'CKD progression_duration']),'Event date matches first component')
    t,e = outcomes(d)
    checked('times',np.isfinite(t).all() and (t>=1).all() and np.equal(t,np.floor(t)).all(),'Positive integer months')
    checked('stage1_event_counts',[(e==1).sum(),(e==2).sum(),(e==0).sum(),((e==1)&(t<=24)).sum()]==[280,71,787,205], '280 progression; 71 preceding death; 787 censored; 205 by 24m')
    expected = 194*d.Cr**-1.094*d.age**-.287*np.where(d.gender==2,.739,1)
    checked('gender_encoding',np.allclose(expected,d.eGFR),'gender 1=male, 2=female verified against original eGFR formula')
    for name,cols in FEATURES.items():
        checked('baseline_allowlist_'+name,set(cols).issubset(set(SCHEMA[:23])) and not set(cols)&set(BLOCKED),cols)
        LOG.info('%s До FE: %s',name,cols)
        LOG.info('%s После FE: %s',name,cols+(['log1p_UPCR'] if name=='full' else []))
    info = {'n':len(d),'events_all':int((e==1).sum()),'events_24':int(((e==1)&(t<=24)).sum()),
            'deaths_first':int((e==2).sum()),'deaths_24':int(((e==2)&(t<=24)).sum()),
            'early_censored':int(((e==0)&(t<24)).sum()),'prog_after_lab_end':int(((e==1)&(t>d['observational duration'])).sum()),
            'death_after_lab_end':int(((e==2)&(t>d['observational duration'])).sum()),'excluded':0}
    LOG.info('CKD-ROUTE: %s',info)
    return d,t,e,info


def strata(d):
    return np.where(d.eGFR>=45,0,np.where(d.eGFR>=30,1,2)).astype(int)


def stratification(t,e):
    # Unknown status at 24m is its own category, never a negative label.
    return np.where((e==1)&(t<=24),1,np.where((e==2)&(t<=24),2,np.where((e==0)&(t<24),3,0)))


class CensorKM:
    """Reverse KM within three prespecified BASELINE eGFR strata; train only."""
    def fit(self,t,e,s):
        self.curves = {}
        for key in range(3):
            mask = s==key
            if mask.sum()<10: raise RuntimeError('Слишком малая группа для модели цензурирования')
            tt,ee = t[mask],e[mask]
            g = 1.
            curve = [1.]
            for month in range(1,25):
                n = int((tt>=month).sum())
                events = int(((tt==month)&(ee!=0)).sum())
                cens = int(((tt==month)&(ee==0)).sum())
                if n-events>0: g *= 1-cens/(n-events)
                curve.append(g)
            self.curves[key] = np.array(curve)
        return self

    def weights(self,t,e,s):
        y = ((e==1)&(t<=TAU)).astype(int)
        known = (e!=0)|(t>=TAU)
        at = np.minimum(t,TAU).astype(int)-1  # G(u-): event before censor at tied month
        g = np.array([self.curves[int(key)][int(a)] for key,a in zip(s,at)])
        if np.any(g[known]<.05): raise RuntimeError('Нарушена позитивность IPCW: G<0.05; скрытого отсечения весов нет')
        w = np.where(known,1/np.maximum(g,EPS),0.)
        return y,w


def engineered(d,columns,fe):
    x = d[columns].copy().astype(float)
    assert not set(x.columns)&set(BLOCKED), 'A forbidden baseline/future/outcome field reached X'
    if fe and 'UPCR' in x:
        x['log1p_UPCR'] = np.log1p(x.UPCR.where(x.UPCR>=0))
    return x.replace([np.inf,-np.inf],np.nan)


def preprocessing(x):
    cat = [c for c in x if c in CATEGORICAL]
    num = [c for c in x if c not in cat]
    numeric = Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())])
    categorical = Pipeline([('imputer',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),
                            ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
    return ColumnTransformer([('numeric',numeric,num),('categorical',categorical,cat)],sparse_threshold=0)


def factory(name,config,seed,jobs):
    depth = [2,3][config]
    if name=='CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=90,depth=depth,learning_rate=.05,l2_leaf_reg=15,loss_function='MultiClass',
                                  random_seed=seed,thread_count=jobs,verbose=False,allow_writing_files=False)
    if name=='XGBoost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=90,max_depth=depth,learning_rate=.05,min_child_weight=10,reg_lambda=10,
                             objective='multi:softprob',num_class=3,eval_metric='mlogloss',tree_method='hist',
                             n_jobs=jobs,random_state=seed)
    if name=='LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=90,max_depth=depth,num_leaves=2**depth-1,learning_rate=.05,min_child_samples=35,
                              reg_lambda=10,verbosity=-1,n_jobs=jobs,random_state=seed)
    if name=='GradientBoosting':
        return GradientBoostingClassifier(n_estimators=70,max_depth=[1,2][config],min_samples_leaf=35,
                                           learning_rate=.05,subsample=.85,random_state=seed)
    if name in ('ExtraTrees','RandomForest'):
        cls = ExtraTreesClassifier if name=='ExtraTrees' else RandomForestClassifier
        return cls(n_estimators=100,max_depth=[5,8][config],min_samples_leaf=[15,10][config],max_features=.8,
                   n_jobs=jobs,random_state=seed)
    if name=='LogisticRegression':
        return LogisticRegression(C=[.1,1.][config],max_iter=700,random_state=seed)
    raise ValueError(name)


def parameter_manifest(jobs):
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [clean(v) for v in value]
        if isinstance(value,(float,np.floating)) and not np.isfinite(value):return str(value)
        if isinstance(value,np.generic):return value.item()
        return value
    result = {n:[clean(factory(n,c,SEED,jobs).get_params()) for c in (0,1)] for n in ALGORITHMS if n!='Cox_ridge'}
    result['Cox_ridge'] = [{'ridge':r,'ties':'Breslow','max_iter':150,'causes':[1,2]} for r in (.1,1.)]
    return result


def cox_objective(beta,x,t,event,ridge):
    order = np.argsort(-t,kind='stable')
    z,tt,ev = x[order],t[order],event[order]
    eta = z@beta
    r = np.exp(np.clip(eta,-30,30))
    risk = np.cumsum(r)
    rx = np.cumsum(r[:,None]*z,axis=0)
    ends = np.r_[np.flatnonzero(tt[1:]!=tt[:-1]),len(t)-1]
    starts = np.r_[0,ends[:-1]+1]
    counts = np.add.reduceat(ev.astype(float),starts)
    event_x = (z[ev]).sum(axis=0)
    n = max(1,int(ev.sum()))
    loss = (np.dot(counts,np.log(risk[ends]))-eta[ev].sum())/n + .5*ridge*np.dot(beta,beta)
    gradient = (np.sum(counts[:,None]*rx[ends]/risk[ends,None],axis=0)-event_x)/n+ridge*beta
    return float(loss),gradient


class PatientModel:
    def __init__(self,name,config,columns,fe,seed,jobs):
        self.name,self.config,self.columns,self.fe,self.seed,self.jobs=name,config,columns,fe,seed,jobs

    def fit(self,d,t,e):
        x = engineered(d,self.columns,self.fe)
        self.pre = preprocessing(x)
        z = np.asarray(self.pre.fit_transform(x),float)
        tt = np.minimum(t,TAU)
        ee = np.where(t<=TAU,e,0)
        if self.name=='Cox_ridge':
            self.betas,self.base = [],[]
            for cause in (1,2):
                ev = ee==cause
                fit = minimize(cox_objective,np.zeros(z.shape[1]),args=(z,tt,ev,[.1,1.][self.config]),jac=True,
                               method='L-BFGS-B',options={'maxiter':150,'ftol':1e-10,'gtol':1e-6})
                if not fit.success and np.linalg.norm(fit.jac,np.inf)>1e-4: raise RuntimeError('Cox optimizer: '+str(fit.message))
                r = np.exp(np.clip(z@fit.x,-30,30))
                baseline = np.zeros(TAU)
                for m in range(1,TAU+1):
                    baseline[m-1] = np.sum((tt==m)&ev)/max(EPS,r[tt>=m].sum())
                self.betas.append(fit.x);self.base.append(baseline)
        else:
            # One record per observed person-month. No record after censoring.
            lengths = np.minimum(t,TAU).astype(int)
            patient = np.repeat(np.arange(len(t)),lengths)
            month = np.concatenate([np.arange(1,m+1) for m in lengths])
            outcome = np.where((month==t[patient])&(t[patient]<=TAU),e[patient],0)
            axis = month/TAU
            design = np.column_stack([z[patient],axis,axis**2])
            self.model = factory(self.name,self.config,self.seed,self.jobs)
            self.model.fit(design,outcome)
            if self.name in ('ExtraTrees','RandomForest'):
                # Parallel forest summation can perturb ties and finite-difference
                # optimization. Fixed-order inference preserves reproducibility.
                self.model.set_params(n_jobs=1)
        return self

    def risk(self,d,derived=False):
        x = d if derived else engineered(d,self.columns,self.fe)
        z = np.asarray(self.pre.transform(x),float)
        if self.name=='Cox_ridge':
            h = [np.exp(np.clip(z@b,-30,30))[:,None]*a[None,:] for b,a in zip(self.betas,self.base)]
            total = h[0]+h[1]
            stay = np.exp(-total)
            primary = -np.expm1(-total)*np.divide(h[0],total,out=np.zeros_like(total),where=total>0)
        else:
            n = len(z)
            month = np.tile(np.arange(1,TAU+1),n)/TAU
            design = np.column_stack([np.repeat(z,TAU,axis=0),month,month**2])
            p = np.zeros((n*TAU,3))
            q = self.model.predict_proba(design)
            for j,code in enumerate(self.model.classes_): p[:,int(code)] = q[:,j]
            stay = p[:,0].reshape(n,TAU)
            primary = p[:,1].reshape(n,TAU)
        before = np.column_stack([np.ones(len(z)),np.cumprod(stay,axis=1)[:,:-1]])
        risk = np.sum(before*primary,axis=1)
        return np.clip(risk,EPS,1-EPS)


class MetricsCache:
    """IPCW horizon metrics + cause-specific Harrell C using monthly risk sets."""
    def __init__(self,y,p,ipcw,t,e):
        self.y,self.p,self.w = np.asarray(y,int),np.clip(p,EPS,1-EPS),np.asarray(ipcw,float)
        self.order = np.argsort(-self.p,kind='stable')
        v = self.p[self.order]
        self.starts = np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]
        self.bin = np.minimum((self.p*10).astype(int),9)
        _,rank = np.unique(self.p,return_inverse=True)
        self.nr = int(rank.max())+1
        self.cells = (np.minimum(t,25).astype(int)-1)*self.nr+rank
        self.event = (e==1)&(t<=TAU)
        self.loss = -self.y*np.log(self.p)-(1-self.y)*np.log1p(-self.p)

    def evaluate(self,frequency=None):
        f = np.ones(len(self.y)) if frequency is None else np.asarray(frequency,float)
        w = f*self.w
        positive = np.add.reduceat((w*self.y)[self.order],self.starts)
        negative = np.add.reduceat((w*(1-self.y))[self.order],self.starts)
        tp,fp = positive.cumsum(),negative.cumsum()
        if tp[-1]==0 or fp[-1]==0: return {k:np.nan for k in METRICS}
        ap = np.sum(positive*tp/np.maximum(tp+fp,EPS))/tp[-1]
        auc = np.sum(negative*(tp-.5*positive))/(tp[-1]*fp[-1])
        brier = np.dot(w,(self.p-self.y)**2)/f.sum()  # Horvitz-Thompson, NOT complete-case score
        ll = np.dot(w,self.loss)/f.sum()
        ece = np.abs(np.bincount(self.bin,weights=w*(self.y-self.p),minlength=10)).sum()/f.sum()
        at = np.bincount(self.cells,weights=f,minlength=25*self.nr).reshape(25,self.nr)
        events = np.bincount(self.cells,weights=f*self.event,minlength=25*self.nr).reshape(25,self.nr)
        future = np.cumsum(at[::-1],axis=0)[::-1]-at
        numerator = np.sum(events*(np.cumsum(future,axis=1)-.5*future))
        denominator = np.sum(events*future.sum(axis=1)[:,None])
        cindex = numerator/denominator if denominator else np.nan
        return dict(zip(METRICS,map(float,(ap,auc,brier,ll,ece,cindex))))


def score(y,p,w,t,e):
    return MetricsCache(y,p,w,t,e).evaluate()


def bootstrap_caches(caches,seed=42,n_boot=1000):
    rng = np.random.default_rng(seed)
    n = len(next(iter(caches.values())).y)
    samples = {k:[] for k in caches}
    for _ in range(n_boot):
        f = np.bincount(rng.integers(0,n,size=n),minlength=n)
        for key,c in caches.items(): samples[key].append(list(c.evaluate(f).values()))
    return {key:np.asarray(v) for key,v in samples.items()}


def choose(pred,y,w,t,e,calibration=False):
    rows = {k:score(y,p,w,t,e) for k,p in pred.items()}
    if calibration:
        low = min(r['brier'] for r in rows.values())
        keys = [k for k in rows if rows[k]['brier']<=low+1e-4]
        key = min(keys,key=lambda k:(rows[k]['ece'],rows[k]['brier'],k))
    else:
        top = max(r['ap'] for r in rows.values())
        keys = [k for k in rows if rows[k]['ap']>=top-.005]
        auc = max(rows[k]['auc'] for k in keys)
        key = min((k for k in keys if rows[k]['auc']>=auc-.005),key=lambda k:(rows[k]['brier'],-rows[k]['ap'],k))
    return key,rows


class ProbabilityOnly(ClassifierMixin,BaseEstimator):
    def fit(self,x,y,sample_weight=None):
        self.classes_ = np.array([0,1]); self.n_features_in_ = 1
        return self
    def predict_proba(self,x):
        p = np.clip(np.asarray(x).reshape(-1),EPS,1-EPS)
        return np.column_stack([1-p,p])


def calibration(p,y,w,t,e,seed):
    known = w>0
    pp,yy,ww = p[known],y[known],w[known]
    if min(np.bincount(yy,minlength=2))<8: raise RuntimeError('Недостаточно событий для вложенной калибровки')
    options,fitted = {},{}
    cv = list(StratifiedKFold(2,shuffle=True,random_state=seed).split(pp,yy))
    for method in ('sigmoid','isotonic'):
        q = np.zeros(len(yy))
        for j,(a,b) in enumerate(cv):
            c = CalibratedClassifierCV(ProbabilityOnly(),method=method,
                cv=StratifiedKFold(2,shuffle=True,random_state=seed+j+1),ensemble=True,n_jobs=1)
            c.fit(pp[a,None],yy[a],sample_weight=ww[a])
            q[b] = np.clip(c.predict_proba(pp[b,None])[:,1],EPS,1-EPS)
        out = np.zeros(len(y));out[known] = q
        options[method] = out
        c = CalibratedClassifierCV(ProbabilityOnly(),method=method,
            cv=StratifiedKFold(2,shuffle=True,random_state=seed+4),ensemble=True,n_jobs=1)
        c.fit(pp[:,None],yy,sample_weight=ww)
        fitted[method] = c
    method,metrics = choose(options,y,w,t,e,calibration=True)
    return fitted[method],options[method],method,metrics


def working_thresholds(y,p,w,reference):
    mask = w>0
    yy,pp,ww = y[mask],p[mask],w[mask]
    fpr,tpr,thr = roc_curve(yy,pp,sample_weight=ww)
    valid = np.flatnonzero(np.isfinite(thr))
    youden = float(thr[valid[np.argmax((tpr-fpr)[valid])]])
    candidates = valid[tpr[valid]>=.85]
    se85 = float(thr[candidates[0]])
    precision,recall,th = precision_recall_curve(yy,pp,sample_weight=ww)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],EPS)
    return {'se85':se85,'youden':youden,'f1':float(th[np.argmax(f1)]),'top20':float(np.quantile(reference,.8))}


def clinical(y,dec,w,n_total):
    positive = y==1
    tp,fp = float(w[positive&dec].sum()),float(w[~positive&dec].sum())
    fn,tn = float(w[positive&~dec].sum()),float(w[~positive&~dec].sum())
    def div(a,b): return a/b if b else np.nan
    return {'Сезімталдық':div(tp,tp+fn),'Ерекшелік':div(tn,tn+fp),'Оң болжам құндылығы':div(tp,tp+fp),
            'Теріс болжам құндылығы':div(tn,tn+fn),'F1':div(2*tp,2*tp+fp+fn),
            'Жоғары тәуекел үлесі':float(dec.mean()),'TP (IPCW)':tp,'FP (IPCW)':fp,'TN (IPCW)':tn,'FN (IPCW)':fn}


def recipe_prediction(key,b,recipes):
    if key in ALGORITHMS: return b[:,ALGORITHMS.index(key)]
    if key=='blend': return b@recipes['weights']
    return recipes[key].predict_proba(b)[:,1]


class FoldRecipe:
    def __init__(self,columns,pools,recipes,winners,calibrators,selected,thresholds,cuts):
        self.columns,self.pools,self.recipes,self.winners = columns,pools,recipes,winners
        self.calibrators,self.selected,self.thresholds,self.cuts = calibrators,selected,thresholds,cuts
        self.classes_ = np.array([0,1])

    def probability(self,d,variant=None,calibrated=True,derived=False):
        v = variant or self.selected
        key = self.winners[v]
        names = [key] if key in ALGORITHMS else list(ALGORITHMS)
        probabilities = {n:np.mean([m.risk(d,derived=derived) for m in self.pools[v][n]],axis=0) for n in names}
        if key in ALGORITHMS: p = probabilities[key]
        else: p = recipe_prediction(key,np.column_stack([probabilities[n] for n in ALGORITHMS]),self.recipes[v])
        if calibrated: p = self.calibrators[v].predict_proba(p[:,None])[:,1]
        return np.clip(p,EPS,1-EPS)

    def predict_proba(self,d):
        p = self.probability(d)
        return np.column_stack([1-p,p])


class FrozenModel:
    def __init__(self,folds,name):
        self.folds,self.feature_set = folds,name
        self.classes_ = np.array([0,1])
    def predict_proba(self,d):
        p = np.mean([f.probability(d) for f in self.folds],axis=0)
        return np.column_stack([1-p,p])


for cls in (CensorKM,PatientModel,ProbabilityOnly,FoldRecipe,FrozenModel): cls.__module__ = 'stage_04_ckd_route'


def fit_outer(d,t,e,train,val,name,jobs,workers,seed):
    s,labels = strata(d),stratification(t,e)
    build,rest = train_test_split(train,test_size=.25,stratify=labels[train],random_state=seed)
    select,cal = train_test_split(rest,test_size=.5,stratify=labels[rest],random_state=seed+1)
    groups = [set(a.tolist()) for a in (build,select,cal,val)]
    checked('nested_disjoint_'+str(seed),all(not groups[i]&groups[j] for i in range(4) for j in range(i)), 'build/selector/calibration/validation')
    inner = list(StratifiedKFold(2,shuffle=True,random_state=seed+2).split(build,labels[build]))
    yinner,winner_weights = np.zeros(len(build),int),np.zeros(len(build))
    for a,b in inner:
        g = CensorKM().fit(t[build[a]],e[build[a]],s[build[a]])
        yy,ww = g.weights(t[build[b]],e[build[b]],s[build[b]])
        yinner[b],winner_weights[b] = yy,ww
    gbuild = CensorKM().fit(t[build],e[build],s[build])
    ys,ws = gbuild.weights(t[select],e[select],s[select])
    yc,wc = gbuild.weights(t[cal],e[cal],s[cal])
    variants = ['raw','fe'] if name=='full' else ['raw']
    columns = FEATURES[name]

    def one_algorithm(algorithm):
        all_configs = []
        for config in (0,1):
            oo = np.zeros(len(build));preds = [];models = []
            for j,(a,b) in enumerate(inner):
                m = PatientModel(algorithm,config,columns,False,seed+j+3,jobs).fit(d.iloc[build[a]],t[build[a]],e[build[a]])
                oo[b] = m.risk(d.iloc[build[b]])
                preds.append([m.risk(d.iloc[ix]) for ix in (select,cal,val)])
                models.append(m)
            all_configs.append((oo,[np.mean([p[j] for p in preds],axis=0) for j in range(3)],models))
        chosen,config_scores = choose({str(i):v[0] for i,v in enumerate(all_configs)},yinner,winner_weights,t[build],e[build])
        config = int(chosen)
        result = {'raw':all_configs[config]}
        if name=='full':
            oo = np.zeros(len(build));preds = [];models = []
            for j,(a,b) in enumerate(inner):
                m = PatientModel(algorithm,config,columns,True,seed+j+3,jobs).fit(d.iloc[build[a]],t[build[a]],e[build[a]])
                oo[b] = m.risk(d.iloc[build[b]])
                preds.append([m.risk(d.iloc[ix]) for ix in (select,cal,val)])
                models.append(m)
            result['fe'] = (oo,[np.mean([p[j] for p in preds],axis=0) for j in range(3)],models)
        return algorithm,config,config_scores,result

    results = joblib.Parallel(n_jobs=workers,prefer='threads')(
        joblib.delayed(one_algorithm)(n) for n in ALGORITHMS)
    pools,recipes,winners,calibrators,outs,cuts,thresholds,selection_scores = {},{},{},{},{},{},{},{}
    train_winners = {}
    calibration_info = {}
    for variant in variants:
        pools[variant] = {n:r[variant][2] for n,_,_,r in results}
        oo = np.column_stack([r[variant][0] for _,_,_,r in results])
        matrices = [np.column_stack([r[variant][1][j] for _,_,_,r in results]) for j in range(3)]
        def objective(weights):
            p = np.clip(oo@weights,EPS,1-EPS)
            return float(np.sum(winner_weights*(-yinner*np.log(p)-(1-yinner)*np.log1p(-p)))/winner_weights.sum()+1e-4*np.dot(weights,weights))
        def objective_gradient(weights):
            p = np.clip(oo@weights,EPS,1-EPS)
            residual = winner_weights*(p-yinner)/(p*(1-p))
            return oo.T@residual/winner_weights.sum()+2e-4*weights
        optimized = minimize(objective,np.ones(len(ALGORITHMS))/len(ALGORITHMS),method='SLSQP',
            jac=objective_gradient,bounds=[(0,1)]*len(ALGORITHMS),
            constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],options={'maxiter':100,'ftol':1e-8})
        if not optimized.success: raise RuntimeError('Weighted blending: '+str(optimized.message))
        weights = np.maximum(optimized.x,0);weights /= weights.sum()
        rr = {'weights':weights}
        observed = winner_weights>0
        for c in (.1,1.):
            key = 'stack0.1' if c==.1 else 'stack1'
            rr[key] = LogisticRegression(C=c,max_iter=500,random_state=seed).fit(oo[observed],yinner[observed],sample_weight=winner_weights[observed])
        recipes[variant] = rr
        keys = [*ALGORITHMS,'blend','stack0.1','stack1']
        pred = [{k:recipe_prediction(k,b,rr) for k in keys} for b in matrices]
        winner,scores = choose(pred[0],ys,ws,t[select],e[select])
        winners[variant],selection_scores[variant] = winner,scores
        train_winners[variant] = pred[0][winner]
        calibrator,q,method,cs = calibration(pred[1][winner],yc,wc,t[cal],e[cal],seed+13)
        calibrators[variant] = calibrator
        reference = np.clip(calibrator.predict_proba(pred[0][winner][:,None])[:,1],EPS,1-EPS)
        thresholds[variant] = working_thresholds(yc,q,wc,reference)
        cuts[variant] = np.quantile(reference,[1/3,2/3]).tolist()
        calibration_info[variant] = {'method':method,'scores':cs}
        for k,p in pred[2].items(): outs[variant+'::'+k] = p
        outs[variant+'::calibrated'] = np.clip(calibrator.predict_proba(pred[2][winner][:,None])[:,1],EPS,1-EPS)
        outs[variant+'::uncalibrated'] = pred[2][winner]
    selected,_ = choose(train_winners,ys,ws,t[select],e[select])
    outs['final'] = outs[selected+'::calibrated']
    outs['winner_raw'] = outs[selected+'::uncalibrated']
    decisions = {key:outs['final']>=threshold for key,threshold in thresholds[selected].items()}
    risk_group = np.digitize(outs['final'],cuts[selected],right=True)
    gouter = CensorKM().fit(t[train],e[train],s[train])
    yy,ww = gouter.weights(t[val],e[val],s[val])
    model = FoldRecipe(columns,pools,recipes,winners,calibrators,selected,thresholds,cuts)
    roles = pd.DataFrame({'row':np.r_[build,select,cal,val],
        'role':['build']*len(build)+['selector']*len(select)+['calibration']*len(cal)+['validation']*len(val)})
    details = {'selected_variant':selected,'winners':winners,'calibration':calibration_info,'thresholds':thresholds,'risk_cuts':cuts,
        'config_by_algorithm':{n:c for n,c,_,_ in results},'config_scores':{n:sc for n,_,sc,_ in results},
        'selector_scores':selection_scores,'weights':{v:recipes[v]['weights'].tolist() for v in variants},'seed':seed}
    return model,outs,decisions,risk_group,yy,ww,roles,details


def survival_curves(t,e,frequency=None):
    w = np.ones(len(t)) if frequency is None else np.asarray(frequency,float)
    survival,net,cif = 1.,1.,0.
    rows = [{'Ай':0,'Жинақталған үдеу қаупі':0.,'Себептік KM':1.,'Тәуекелдегі адам':float(w.sum())}]
    for month in range(1,TAU+1):
        n = w[t>=month].sum()
        d1 = w[(t==month)&(e==1)].sum()
        d2 = w[(t==month)&(e==2)].sum()
        if n>0:
            cif += survival*d1/n
            survival *= 1-(d1+d2)/n
            net *= 1-d1/n
        rows.append({'Ай':month,'Жинақталған үдеу қаупі':float(cif),'Себептік KM':float(net),'Тәуекелдегі адам':float(n)})
    return pd.DataFrame(rows)


def logrank(t,e,group):
    observed,expected,V = np.zeros(3),np.zeros(3),np.zeros((3,3))
    for month in range(1,TAU+1):
        n = np.array([np.sum((t>=month)&(group==j)) for j in range(3)],float)
        deaths = np.array([np.sum((t==month)&(e==1)&(group==j)) for j in range(3)],float)
        total,event = n.sum(),deaths.sum()
        if total<=1 or event==0: continue
        q = n/total
        observed += deaths;expected += event*q
        V += event*(total-event)/(total-1)*(np.diag(q)-np.outer(q,q))
    diff = observed-expected
    rank = int(np.linalg.matrix_rank(V))
    statistic = float(diff@np.linalg.pinv(V)@diff) if rank else 0.
    return float(chi2.sf(statistic,rank)) if rank else 1.


def risk_groups(d,t,e,group,name):
    rows,curves = [],[]
    labels = ['Төмен тәуекел','Орташа тәуекел','Жоғары тәуекел']
    rng = np.random.default_rng(SEED)
    for j in range(3):
        ix = np.flatnonzero(group==j)
        if not len(ix):
            rows.append({'Контур':SET_KK[name],'Топ':labels[j],'Адам саны':0,'24 айдағы қауіп':np.nan,'95% ДИ төмен':np.nan,'95% ДИ жоғары':np.nan,'Үдеу саны':0,'Ерте цензура':0})
            continue
        curve = survival_curves(t[ix],e[ix])
        for r in curve.to_dict('records'):curves.append({'Контур':SET_KK[name],'Топ':labels[j],**r})
        estimates = []
        for _ in range(1000):
            freq = np.bincount(rng.integers(0,len(ix),len(ix)),minlength=len(ix))
            estimates.append(survival_curves(t[ix],e[ix],freq).iloc[-1]['Жинақталған үдеу қаупі'])
        lo,hi = np.quantile(estimates,[.025,.975])
        rows.append({'Контур':SET_KK[name],'Топ':labels[j],'Адам саны':len(ix),'24 айдағы қауіп':float(curve.iloc[-1]['Жинақталған үдеу қаупі']),
            '95% ДИ төмен':float(lo),'95% ДИ жоғары':float(hi),'Үдеу саны':int(((e[ix]==1)&(t[ix]<=TAU)).sum()),
            'Ерте цензура':int(((e[ix]==0)&(t[ix]<TAU)).sum())})
    return rows,curves,logrank(t,e,group)


def subgroup_audit(d,t,e,p,w):
    groups = {'eGFR ≥45':d.eGFR>=45,'eGFR 30–44':(d.eGFR>=30)&(d.eGFR<45),'eGFR <30':d.eGFR<30,
       'Диабет жоқ':d.diabetes==0,'Диабет бар':d.diabetes==1,'UPCR <0,15 г/г':d.UPCR<.15,
       'UPCR ≥0,15 г/г':d.UPCR>=.15,'UPCR белгісіз':d.UPCR.isna(),'Ерлер':d.gender==1,'Әйелдер':d.gender==2,
       '65 жасқа дейін':d.age<65,'65+ жас':d.age>=65}
    rows = []
    for label,mask in groups.items():
        m = np.asarray(mask)
        y = ((e[m]==1)&(t[m]<=TAU)).astype(int)
        cache = MetricsCache(y,p[m],w[m],t[m],e[m])
        point = cache.evaluate()
        ok = len(y)>=30 and min(int(((y==1)&(w[m]>0)).sum()),int(((y==0)&(w[m]>0)).sum()))>=10
        boot = bootstrap_caches({'x':cache})['x'] if ok else None
        for j,key in enumerate(METRICS):
            lo,hi = np.nanquantile(boot[:,j],[.025,.975]) if boot is not None else (np.nan,np.nan)
            rows.append({'Топ':label,'Адам саны':len(y),'24 айдағы үдеу':int(y.sum()),'Ерте цензура':int((w[m]==0).sum()),
                'Өлшем':METRICS[key],'Баға':point[key],'95% ДИ төмен':float(lo),'95% ДИ жоғары':float(hi),
                'Ескерту':'' if ok else 'Шағын топ: ДИ берілмейді'})
    return pd.DataFrame(rows)


def save_table(root, name, title, df, previews=True):
    d = root / "tables_kk"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d/f"{name}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(d/f"{name}.xlsx", engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Нәтижелер", index=False)
        ws = writer.book["Нәтижелер"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cells in ws.columns:
            ws.column_dimensions[cells[0].column_letter].width = min(50, max(14, max(len(str(c.value or "")) for c in cells)+1))
    if previews and len(df):
        # Paginate both dimensions: never shrink a 20-column clinical table.
        for c0 in range(0, len(df.columns), 5):
            cols = list(range(c0, min(c0+5, len(df.columns))))
            if c0:
                cols = [0] + cols
            for r0 in range(0, len(df), 20):
                part = df.iloc[r0:r0+20, cols].copy()
                part = part.map(lambda x: f"{x:.4f}" if isinstance(x, (float, np.floating)) and np.isfinite(x) else str(x)) if hasattr(part, "map") else part.applymap(str)
                part = part.map(lambda x: textwrap.fill(x, 25)) if hasattr(part, "map") else part.applymap(lambda x: textwrap.fill(str(x), 25))
                headers = [textwrap.fill(str(c), 24) for c in part.columns]
                heights = [.22*max(c.count("\n")+1 for c in headers)+.18]
                heights += [.22*max(str(v).count("\n")+1 for v in row)+.18 for row in part.values]
                total = sum(heights)
                fig, ax = plt.subplots(figsize=(max(9, len(cols)*2.4), max(3, total+1.3)))
                ax.axis("off")
                ax.set_title(title, fontsize=12, pad=18)
                table = ax.table(cellText=part.values, colLabels=headers, loc="center", cellLoc="left")
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                for (r, c), cell in table.get_celld().items():
                    cell.set_height(heights[r]/(total+1.3))
                    if r == 0:
                        cell.set_facecolor("#dbeafe")
                fig.savefig(d/f"{name}_r{r0//20+1}_c{c0//5+1}.png", dpi=300, bbox_inches="tight")
                plt.close(fig)
    CATALOG.append({"Атауы": title, "Түрі": "Кесте", "Файл": f"tables_kk/{name}.xlsx", "Дерек": f"tables_kk/{name}.csv"})


def save_figure(root, name, title, fig, data):
    folder = root/"figures_kk"
    folder.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96))
    for ext in ("png", "svg"):
        fig.savefig(folder/f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(folder/f"{name}_data.csv", index=False, encoding="utf-8-sig")
    data.to_excel(folder/f"{name}_data.xlsx", sheet_name="Сурет деректері", index=False)
    CATALOG.append({"Атауы": title, "Түрі": "Сурет", "Файл": f"figures_kk/{name}.png", "Дерек": f"figures_kk/{name}_data.csv"})


def create_figures(root,d,t,e,stores,groups,risk_table,curves,pvalues):
    fig,ax = plt.subplots(2,3,figsize=(18,10))
    source = []
    keys = [*ALGORITHMS,'blend','stack0.1','stack1']
    for i,name in enumerate(('full','lite')):
        data = stores[name]
        y,w = data['y'],data['w']
        for j,metric in enumerate(('ap','auc','brier')):
            for shift,variant,color in [(-.18,'raw','#94a3b8'),(.18,'fe','#0d9488')]:
                if variant=='fe' and name=='lite': continue
                vals = [score(y,data['p'][variant+'::'+k],w,t,e)[metric] for k in keys]
                ax[i,j].bar(np.arange(len(keys))+shift,vals,.36,color=color,label=VARIANT_KK[variant])
                source += [{'Контур':SET_KK[name],'Нұсқа':VARIANT_KK[variant],'Модель':VARIANT_KK.get(k,k),'Өлшем':METRICS[metric],'Баға':v} for k,v in zip(keys,vals)]
            ax[i,j].set_xticks(range(len(keys)),[VARIANT_KK.get(k,k) for k in keys],rotation=65,ha='right',fontsize=8)
            ax[i,j].set(title=SET_KK[name],ylabel=METRICS[metric]);ax[i,j].legend(fontsize=8)
    save_figure(root,'fig_04_model_comparison_fe_kk','24 айлық болжам: модельдер, индекстер және ансамбльдер',fig,pd.DataFrame(source))
    fig,ax = plt.subplots(1,2,figsize=(13,5))
    rows = []
    for name in ('full','lite'):
        data = stores[name]
        series = [('final',SET_KK[name])]
        if name=='full': series += [('raw::Cox_ridge','Кокс: бастапқы толық контур')]
        known = data['w']>0
        for key,label in series:
            pp = data['p'][key][known];yy = data['y'][known];ww = data['w'][known]
            precision,recall,_ = precision_recall_curve(yy,pp,sample_weight=ww)
            fp,tp,_ = roc_curve(yy,pp,sample_weight=ww)
            ax[0].plot(recall,precision,label=label);ax[1].plot(fp,tp,label=label)
            rows += [{'Контур':label,'Қисық':'PR','x':float(x),'y':float(v)} for x,v in zip(recall,precision)]
            rows += [{'Контур':label,'Қисық':'ROC','x':float(x),'y':float(v)} for x,v in zip(fp,tp)]
    ax[1].plot([0,1],[0,1],'--',color='gray',label='Кездейсоқ таңдау')
    ax[0].set(xlabel='Сезімталдық (IPCW)',ylabel='Оң болжам құндылығы (IPCW)')
    ax[1].set(xlabel='Жалған оң нәтижелер үлесі (IPCW)',ylabel='Сезімталдық (IPCW)')
    for a in ax:a.legend(fontsize=8)
    save_figure(root,'fig_04_pr_roc_curves_kk','24 айлық үдеу қаупінің OOF тексеруі',fig,pd.DataFrame(rows))
    fig,ax = plt.subplots(1,2,figsize=(12,5))
    rows = []
    for j,name in enumerate(('full','lite')):
        data = stores[name];y,w = data['y'],data['w']
        for key,label in [('winner_raw','Калибрлеуге дейін'),('final','Калибрлеуден кейін')]:
            p = data['p'][key];bins = np.minimum((p*10).astype(int),9)
            xs,ys = [],[]
            for b in range(10):
                m = bins==b
                if w[m].sum()<=0: continue
                xp,yp = np.average(p[m],weights=w[m]),np.average(y[m],weights=w[m])
                xs.append(xp);ys.append(yp)
                rows.append({'Контур':SET_KK[name],'Нұсқа':label,'Болжанған қауіп':float(xp),'IPCW оқиға үлесі':float(yp),'Салмақ қосындысы':float(w[m].sum())})
            ax[j].plot(xs,ys,'o-',label=label)
        ax[j].plot([0,1],[0,1],'--',color='gray',label='Мінсіз калибрлеу')
        ax[j].set(title=SET_KK[name],xlabel='Болжанған 24 айлық қауіп',ylabel='Оқиғалардың IPCW үлесі');ax[j].legend(fontsize=8)
    save_figure(root,'fig_04_calibration_kk','Прогрессия қаупін калибрлеу',fig,pd.DataFrame(rows))
    fig,ax = plt.subplots(2,3,figsize=(17,9))
    colors = ['#0284c7','#d97706','#dc2626']
    for i,name in enumerate(('full','lite')):
        sub = risk_table[risk_table['Контур']==SET_KK[name]]
        vals = sub['24 айдағы қауіп'].values
        lo,hi = sub['95% ДИ төмен'].values,sub['95% ДИ жоғары'].values
        ax[i,0].bar(range(3),vals,color=colors,yerr=np.maximum(np.vstack([vals-lo,hi-vals]),0),capsize=4)
        ax[i,0].set_xticks(range(3),['Төмен','Орташа','Жоғары'])
        ax[i,0].set(title=SET_KK[name],ylabel='24 айлық қауіп (Аален–Йохансен)')
        for j,label in enumerate(['Төмен тәуекел','Орташа тәуекел','Жоғары тәуекел']):
            cc = curves[(curves['Контур']==SET_KK[name])&(curves['Топ']==label)]
            if len(cc):
                ax[i,1].step(cc['Ай'],cc['Жинақталған үдеу қаупі'],where='post',label=label,color=colors[j])
                ax[i,2].step(cc['Ай'],cc['Себептік KM'],where='post',label=label,color=colors[j])
        ax[i,1].set(title='Өлімді ескеретін жинақталған қауіп',xlabel='Бақылау уақыты, ай',ylabel='Үдеу ықтималдығы',ylim=(0,1))
        ax[i,2].set(title=f'Себептік KM; сипаттамалық log-rank p={pvalues[name]:.3g}',xlabel='Бақылау уақыты, ай',ylabel='Үдеусіз KM (өлім — цензура)',ylim=(0,1))
        for j in (1,2):ax[i,j].legend(fontsize=8)
    # Curves contain all at-risk counts; join the bars and intervals as source data.
    source = curves.merge(risk_table,on=['Контур','Топ'],how='left')
    save_figure(root,'fig_04_risk_stratification_kk','Оқытуда бекітілген шектер бойынша үш тәуекел тобы',fig,source)


def plot_subgroups(root,table):
    fig,ax = plt.subplots(1,2,figsize=(15,8))
    for j,key in enumerate(('ap','auc')):
        sub = table[table['Өлшем']==METRICS[key]]
        x = sub['Баға'].to_numpy(float)
        lo,hi = sub['95% ДИ төмен'].to_numpy(float),sub['95% ДИ жоғары'].to_numpy(float)
        ax[j].scatter(x,np.arange(len(sub)),color='#0d9488')
        valid = np.isfinite(lo)&np.isfinite(hi)
        ax[j].errorbar(x[valid],np.arange(len(sub))[valid],xerr=np.maximum(np.vstack([x[valid]-lo[valid],hi[valid]-x[valid]]),0),fmt='none',capsize=3,color='#0d9488')
        ax[j].set_yticks(range(len(sub)),sub['Топ']);ax[j].invert_yaxis();ax[j].set_xlabel(METRICS[key])
    save_figure(root,'fig_04_subgroup_robustness_kk','Толық контур: клиникалық топтардағы OOF тұрақтылық',fig,table)


def explain(root,d,fold,val,n_rows):
    import shap
    variant = fold.selected
    x = engineered(d.iloc[val],FULL,variant=='fe')
    rng = np.random.default_rng(SEED)
    sample = x.iloc[rng.choice(len(x),min(n_rows,len(x)),replace=False)]
    background = x.iloc[rng.choice(len(x),min(4,len(x)),replace=False)]
    def predict(a):
        return fold.probability(pd.DataFrame(a,columns=x.columns),derived=True)
    explainer = shap.Explainer(predict,shap.maskers.Independent(background),algorithm='permutation',seed=SEED)
    sv = explainer(sample,max_evals=2*len(x.columns)+1)
    values = np.asarray(sv.values)
    means = np.abs(values).mean(axis=0)
    order = np.argsort(means)
    fig,ax = plt.subplots(1,2,figsize=(15,9))
    points,summary = [],[]
    for k,c in enumerate(x.columns):
        summary.append({'Белгі':KK[c],'Код':c,'Орташа абсолют SHAP':float(means[k])})
        for r,idx in enumerate(sample.index):
            points.append({'ID':int(d.loc[idx,'ID']),'Белгі':KK[c],'Белгі мәні':float(sample.iloc[r,k]),'SHAP үлесі':float(values[r,k])})
    for rank,k in enumerate(order):
        v = sample.iloc[:,k].to_numpy(float);finite = np.isfinite(v)
        color = np.full(len(v),.5)
        if finite.any() and np.ptp(v[finite])>0:color[finite]=(v[finite]-v[finite].min())/np.ptp(v[finite])
        ax[0].scatter(values[:,k],rank+rng.normal(0,.08,len(v)),c=color,cmap='coolwarm',vmin=0,vmax=1,s=20)
    labels = [KK[x.columns[k]] for k in order]
    ax[0].set_yticks(range(len(order)),labels);ax[0].axvline(0,lw=.8,color='gray')
    ax[0].set(xlabel='24 айлық ықтималдыққа SHAP үлесі',title='SHAP таралуы: көк — төмен, қызыл — жоғары')
    ax[1].barh(labels,means[order],color='#0d9488');ax[1].set(xlabel='Орташа абсолют SHAP',title='Белгілер үлесі')
    save_figure(root,'fig_04_shap_progression_kk','Бастапқы факторлардың нақты калибрленген модельге үлесі',fig,pd.DataFrame(points))
    np.savez_compressed(root/'outputs/stage_04/shap_values.npz',values=values,data=sample.values,columns=np.array(x.columns),ids=d.loc[sample.index,'ID'].to_numpy())
    return pd.DataFrame(summary)


def package(root,source):
    files = []
    for folder in ['outputs/stage_04','tables_kk','figures_kk','reports','configs','logs','splits']:
        p = root/folder
        if p.exists():files.extend(f for f in p.rglob('*') if f.is_file() and
            ('stage_04' in f.parts or '04' in f.name or f.name=='ckd_route_folds.csv') and f.name!='checksums.csv'
            and 'cache' not in f.parts and 'frozen' not in f.name and f.suffix!='.joblib')
    files += [p for p in [root/'stage_status.json',root/'README_STAGE_04_RU.md',root/'README_START_HERE_RU.md',root/'run_stage_04.bat',source] if p.is_file()]
    files = sorted(set(files))
    def arc(p):return p.relative_to(root).as_posix() if p.is_relative_to(root) else 'src/'+p.name
    manifest = root/'outputs/stage_04/checksums.csv'
    pd.DataFrame([{'Файл':arc(p),'Байт':p.stat().st_size,'SHA-256':digest(p)} for p in files]).to_csv(manifest,index=False,encoding='utf-8-sig')
    dest = root/'feedback/TO_SEND_STAGE_04.zip';dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in files+[manifest]:z.write(f,arc(f))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None:raise RuntimeError('Повреждён feedback ZIP')
    return dest


def report_text(info,stores,model_info,risk_table,pvalues,elapsed):
    s = '# 4-кезең: СБА үдеуінің 24 айлық болжамы\n\n'
    s += f"CKD-ROUTE: {info['n']} адам; барлық мерзімде {info['events_all']} үдеу, 24 айда {info['events_24']} үдеу. "
    s += f"Үдеуге дейінгі өлім: {info['deaths_first']} (24 айда {info['deaths_24']}); 24 айға дейін ерте цензура: {info['early_censored']}. Ешкім ≥6 ай бақылау шартымен шығарылмады.\n\n"
    s += 'Нәтиже: >50% eGFR жоғалуы немесе диализдің басталуы. 30%/40% төмендеу жаңа нысана ретінде енгізілген жоқ. '
    s += 'Бірінші оқиға — үдеу, оған дейінгі өлім немесе бақылаудың аяқталуы. Бір айда тең болса, 1-кезеңдегідей үдеуге басымдық беріледі; нақты деректе мұндай теңдік жоқ.\n\n'
    s += f"Соңғы зертханалық бақылаудан кейін {info['prog_after_lab_end']} үдеу және {info['death_after_lab_end']} өлім тіркелген. "
    s += 'Негізгі талдау 1-кезеңдегі нақты оқиға мерзімін сақтайды. Бұл зертханалық және соңғы нәтиже бақылауының әртүрлілігін көрсетуі мүмкін, бірақ файл оны толық түсіндірмейді. '
    s += 'Соңғы зертханалық күнде цензуралау — қосымша нәтиже-анықтамасы сезімталдығы; модельдер осы талдауға қайта бапталмайды.\n\n'
    s += '## Модель және тексеру\n\n'
    s += 'Бастапқы деректерде 5 CKD-ROUTE фолды болмағандықтан, random_state=42 бар StratifiedKFold жасалды. '
    s += 'Стратификация: 24 айға дейінгі үдеу, бәсекелес өлім, ерте цензура, қалғандар. Фолдтар ID бойынша сақталады. '
    s += 'Әр сыртқы train: 75% құрастыру, 12,5% таңдау, 12,5% тәуелсіз калибрлеу. Құрастыруда екі ішкі фолд бар. '
    s += 'Бастапқы екі конфигурация ішкі OOF арқылы таңдалады; FE дәл сол конфигурациямен салыстырылады. '
    s += 'Импутация, масштабтау, категорияларды кодтау тек тиісті ішкі train пациенттерінде оқытылады.\n\n'
    s += 'Жеті алгоритм әр бақыланған ай үшін үш шартты ықтималдықты үйренеді: оқиғасыз қалу, үдеу, өлім. '
    s += 'Цензурадан кейін жолдар жасалмайды; 24 айға жетпеген адам бинарлық теріс пациентке айналдырылмайды. '
    s += 'Ай нөмірі — 1..24 тұрақты есептеу торы, пациенттің болашақ белгісі емес. '
    s += '24 айлық CIF = Σ S(m−1)·h_үдеу(m). Тұрақты бастапқы ковариаттар ғана қолданылады. '
    s += 'Файлдағы ай тіркелген анықталу уақыты ретінде қабылданады; нақты биологиялық басталуы интервал ішінде болуы мүмкін. '
    s += 'Кокс эталоны екі себептің ridge-регуляризацияланған Breslow модельдерінен құралады; олардың базалық қауіптері бәсекелес CIF-ке біріктіріледі.\n\n'
    s += 'Weighted blending және LogisticRegression OOF stacking тек құрастыру тобының ішкі OOF ықтималдықтарында үйренеді. '
    s += 'Кейін жеке таңдаушы топта жеңімпаз анықталады. Sigmoid/isotonic бөлек калибрлеу тобында, ішкі cross-fit IPCW Брайер/ECE бойынша салыстырылады. '
    s += 'Метаоқыту мен калибрлеуде 24 айлық нәтижесі белгісіз адамдардың салмағы 0; өлім — үдеу нәтижесі үшін бәсекелес теріс нәтиже.\n\n'
    s += '## Цензура және метрикалар\n\n'
    s += 'IPCW цензура моделі тек train-де, бастапқы eGFR ≥45 / 30–44 / <30 топтарында reverse KM арқылы бағаланады. '
    s += 'G(u−) қолданылады: бір айда оқиға цензурадан бұрын саналады. 24 айда цензураланған адам осы айға дейін оқиғасыз екені белгілі. '
    s += 'Үдеу/өлім ≤24 ай болса салмақ 1/G(T−); ≥24 ай оқиғасыз болса 1/G(24−); ерте цензурада 0. '
    s += 'G<0,05 болса есеп тоқтайды, жасырын салмақ қырқуы жоқ. Бұл топтар ішінде шартты тәуелсіз цензура және позитивтілік жорамалдарына сүйенеді; '
    s += 'өлшенбеген ақпараттық цензураның әсері жойылғаны дәлелденбейді. Жеңіл контурға eGFR болжам белгісі ретінде берілмейді; ол цензураның зерттеу бағалауында ғана қолданылады.\n\n'
    s += 'PR-AUC — салмақталған Average Precision. ROC-AUC: жағдайлар — 24 айдағы үдеу; бақылаулар — осы уақытқа дейін үдемегендер, соның ішінде бәсекелес өлім. '
    s += 'Брайер/Log-Loss/ECE Horvitz–Thompson түрінде барлық N-ге бөлінеді, тек толық бақыланғандарға емес. '
    s += 'C-index — 24 айға дейінгі себептік Harrell көрсеткіші; өлім кезінде салыстыру аяқталады. Ол CIF үшін ROC-AUC-ты алмастырмайтын қосымша ранжирлеу бағасы.\n\n'
    s += '95% аралықтар: 1000 жұпталған пациенттік bootstrap. Модельдер, фолдтар және цензура салмақтары қайта бағаланбайды: '
    s += 'аралықтар сақталған OOF рәсіміне шартты және толық оқыту белгісіздігін қамтымайды. Шағын кіші топта оқиға <10 болса ДИ берілмейді. '
    s += 'Сыртқы тексеру жоқ; NHANES 2021–2023 жабық әрі бұл жапон клиникалық когортасының сыртқы тесті болып саналмайды.\n\n'
    s += '## Белгілер және түсіндіру\n\n'
    s += 'Толық контур eGFR мен UPCR-ді қамтиды. Cr, eGFR(0M), сатылар және UPCR санаттары детерминдік қайталау ретінде енгізілмейді. '
    s += 'Жеңіл контурда сандық eGFR/UPCR жоқ; бастапқы тест-жолақтағы ақуыз бар. -1 — шынайы категория, пропуск емес. '
    s += 'FE: log1p(UPCR). DBP, нейтрофил/лимфоцит, тромбоцит, CRP, глобулин, кальций және фосфор жоқ; тиісті индекстер есептелмейді. '
    s += 'Жеңіл контурға қолда жоқ индекс қосылмайды және бірдей екі модель қайта оқытылмайды.\n\n'
    s += 'Тәуекел топтары — train-дегі ықтималдықтың 1/3 және 2/3 квантильдері; бұл клиникалық расталған абсолютті шектер емес. '
    s += 'Нақты 24 айлық топтық қауіп Аален–Йохансен арқылы бағаланады; жай оқиға пайызы қолданылмайды. '
    s += 'Өлімді цензура деп алған KM және log-rank тек қосымша себептік сипаттама; 1−KM абсолютті үдеу қаупі деп түсіндірілмейді. '
    s += 'OOF топтары басқа фолдтардың нәтижелеріне тәуелді болғандықтан log-rank p мәні растаушы тест емес. '
    s += 'Топтар айырмасы себептілік немесе ем әсері емес. Шектер сыртқы validation жауаптарымен таңдалмайды; сол фолдта Se≥0,85 кепілденбейді.\n\n'
    s += 'SHAP нақты 0-сыртқы фолдтағы таңдалған, калибрленген толық модельді түсіндіреді: аз OOF үлгісі және төрт фондық нүкте. '
    s += 'Бір permutation циклі есептеу бюджетін шектейді; бұл толық когортаның тұрақты маңыздылығы емес. Тәуелді туынды белгілерді бөлек өзгерту шартты комбинациялар тудырады.\n\n'
    s += '## Алынған OOF нәтижелері\n\n| Контур | PR-AUC | ROC-AUC | Брайер | C-index |\n|---|---:|---:|---:|---:|\n'
    for name,data in stores.items():
        mm = score(data['y'],data['p']['final'],data['w'],data['t'],data['e'])
        s += f"| {SET_KK[name]} | {mm['ap']:.4f} | {mm['auc']:.4f} | {mm['brier']:.4f} | {mm['cindex']:.4f} |\n"
    for name in stores:
        r = risk_table[risk_table['Контур']==SET_KK[name]]
        low,high = r.iloc[0]['24 айдағы қауіп'],r.iloc[-1]['24 айдағы қауіп']
        ratio = f'{high/low:.2f}' if np.isfinite(low) and low>0 else 'анықталмайды'
        s += f"\n{SET_KK[name]}: жоғары/төмен топ қаупінің қатынасы — {ratio}; сипаттамалық log-rank p={pvalues[name]:.4g}.\n"
    s += f'\nЕсептеу уақыты: {elapsed:.1f} с. Бекітілген модель бес сыртқы фолд рецептін орташалайды. '
    s += 'Әзірлеу пациенттеріндегі оның predict_proba нәтижесі OOF емес: бағалау үшін тек oof_predictions.csv пайдаланылады. '
    s += 'Бір контурдың не ансамбльдің абсолютті жеңісі барлық OOF көрсеткіштерін көргеннен кейін жарияланбайды; таңдау әр train ішінде орындалды.\n\n'
    s += 'Дерек және негізгі мақала: https://doi.org/10.5061/dryad.kq23s ; https://doi.org/10.1371/journal.pone.0190493\n'
    return s


def main():
    parser = argparse.ArgumentParser(description='CKD-ROUTE competing-risk model, baseline only; external NHANES CLOSED')
    source = Path(__file__).resolve()
    parser.add_argument('--root',type=Path,default=source.parent.parent if source.parent.name=='src' else source.parent)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--shap-rows',type=int,default=16)
    parser.add_argument('--force',action='store_true')
    args = parser.parse_args()
    root = args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    out = root/'outputs/stage_04'
    for p in [out,out/'cache',root/'configs',root/'reports',root/'logs',root/'splits']:p.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',handlers=[
        logging.FileHandler(root/'logs/stage_04_latest.log',mode='w',encoding='utf-8'),logging.StreamHandler(sys.stdout)])
    started = time.perf_counter()
    status = {'stage':4,'status':'RUNNING','version':VERSION,'external_test':'CLOSED','started_utc':datetime.now(timezone.utc).isoformat()}
    if (root/'stage_status.json').is_file():shutil.copy2(root/'stage_status.json',out/'previous_stage_status.json')
    write_json(root/'stage_status.json',status)
    try:
        checked('resources',args.workers in (1,2) and args.jobs>=1 and args.shap_rows>=1,'workers=1/2; jobs>=1; shap_rows>=1')
        packages = ['numpy','pandas','scipy','scikit-learn','catboost','xgboost','lightgbm','matplotlib','openpyxl','shap']
        versions = {p:importlib.metadata.version(p) for p in packages}
        protocol = read_metadata(root,'outputs/stage_01/protocol_locked.json','TO_SEND_STAGE_01.zip')
        prior = read_metadata(root,'outputs/stage_03/stage_status.json','TO_SEND_STAGE_03.zip')
        checked('stage3_pass',prior.get('status')=='PASS' and prior.get('external_test')=='CLOSED','Previous screening stage PASS; external test remains closed')
        checked('stage1_route_contract',protocol['audit_ckd_route']['n_rows']==1138 and protocol['audit_ckd_route']['n_ckd_progression_all']==280,'1st-stage endpoint audit')
        fp = font_manager.findfont('DejaVu Sans',fallback_to_default=False)
        checked('kazakh_font',all(ord(c) in FT2Font(fp).get_charmap() for c in 'ӘҒҚҢӨҰҮҺІәғқңөұүһі'),fp)
        plt.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':False,'font.size':10})
        d,t,e,info = cohort(root,args.data)
        LOG.info('Недоступны PP/MAP (нет DBP), NLR/PLR/SII/PNI (нет лейкоформулы/PLT), CAR (нет CRP), Ca_x_P (нет Ca/P). FE: log1p(UPCR).')
        labels,s = stratification(t,e),strata(d)
        splitpath = root/'splits/ckd_route_folds.csv'
        if splitpath.exists():
            sp = pd.read_csv(splitpath)
            checked('saved_split_alignment',np.array_equal(sp.ID,d.ID) and np.array_equal(sp.stratification,labels),'Exact CKD-ROUTE ID/order/labels')
            folds = sp.cv_fold.to_numpy(int)
        else:
            folds = np.empty(len(d),int)
            for fold,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(d,labels)):folds[va]=fold
            pd.DataFrame({'ID':d.ID,'cv_fold':folds,'stratification':labels}).to_csv(splitpath,index=False,encoding='utf-8-sig')
        checked('five_route_folds',set(folds)==set(range(5)) and all(set(labels[folds==f])==set(labels) for f in range(5)),'Five patient-level stratified folds')
        READS.append({'path':str(splitpath),'sha256':digest(splitpath)})
        LOG.info('BLOCKED from X: %s',BLOCKED)
        locked = {'version':VERSION,'seed':SEED,'horizon_months':TAU,'features':FEATURES,'blocked':BLOCKED,'endpoint':'>50% eGFR loss OR RRT',
            'external_test':'CLOSED','inner_folds':2,'outer_folds':5,'build_selector_calibration':[.75,.125,.125],
            'model_type':'Monthly multinomial competing hazards; ridge cause-specific Cox pair',
            'tuning':'Two configurations on raw inner OOF; same selected configuration for FE',
            'selection':'AP within 0.005 of maximum; then AUC within 0.005; then minimum IPCW Brier',
            'calibration':'sigmoid vs isotonic, independent calibration pool, cross-fit Brier then ECE',
            'censoring':'Train-only reverse KM in three BASELINE eGFR strata; G(t-); no weight clipping',
            'risk_groups':'Selector probability tertiles; each outer fold train only','bootstrap':1000,
            'model_parameter_grids':parameter_manifest(args.jobs),
            'versions':versions,'input_files':READS,'source_sha256':digest(source),
            'resources':{'platform':platform.platform(),'python':sys.version,'cpus':os.cpu_count(),'workers':args.workers,'jobs':args.jobs}}
        write_json(root/'configs/stage_04_locked.json',locked)
        signature = hashlib.sha256(json.dumps(locked,sort_keys=True).encode()).hexdigest()
        stores,all_roles,details,model_info = {},[],[],[]
        first_model = None
        comparison_rows,ablation_rows,clinical_rows = [],[],[]
        risk_rows,curve_rows,pvalues = [],[],{}
        alt_t,alt_e = outcomes(d,True)
        sensitivity_rows = []
        for si,name in enumerate(('full','lite')):
            LOG.info('Контур %s',name)
            predictions,decision = {},{mode:np.zeros(len(d),bool) for mode in MODE_KK}
            group = np.full(len(d),-1,int);y=np.zeros(len(d),int);w=np.zeros(len(d));alternative_w=np.zeros(len(d));models=[]
            for fold in range(5):
                va = np.flatnonzero(folds==fold);tr = np.flatnonzero(folds!=fold)
                cache = out/f'cache/{name}_fold{fold}.joblib'
                result = None
                if cache.exists() and not args.force:
                    saved = joblib.load(cache)
                    if saved.get('signature')==signature:result=saved['result']
                if result is None:
                    LOG.info('%s fold %d: обучение; прошло %.1f мин',name,fold,(time.perf_counter()-started)/60)
                    with threadpool_limits(limits=1):result=fit_outer(d,t,e,tr,va,name,args.jobs,args.workers,SEED+si*1000+fold*10)
                    temp = cache.with_suffix('.tmp');joblib.dump({'signature':signature,'result':result},temp,compress=1);temp.replace(cache)
                model,pp,dd,gg,yy,ww,roles,detail = result
                models.append(model)
                if name=='full' and fold==0:first_model=(model,va)
                for key,p in pp.items():predictions.setdefault(key,np.full(len(d),np.nan))[va]=p
                for mode in decision:decision[mode][va]=dd[mode]
                group[va],y[va],w[va] = gg,yy,ww
                _,alternative_w[va]=CensorKM().fit(alt_t[tr],alt_e[tr],s[tr]).weights(alt_t[va],alt_e[va],s[va])
                ledger = roles.copy();ledger['ID']=d.iloc[roles.row].ID.values;ledger['feature_set']=name;ledger['outer_fold']=fold
                all_roles.append(ledger.drop(columns='row'));details.append({'feature_set':name,'fold':fold,**detail})
            checked('oof_coverage_'+name,all(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() for p in predictions.values()) and (group>=0).all(),'One OOF prediction per ID')
            frozen = FrozenModel(models,name)
            modelpath = out/f'frozen_{name}.joblib';joblib.dump(frozen,modelpath,compress=1)
            probe = d[FEATURES[name]].iloc[:2]
            checked('joblib_'+name,np.allclose(frozen.predict_proba(probe),joblib.load(modelpath).predict_proba(probe),rtol=0,atol=1e-12),'Roundtrip prediction equality')
            model_info.append({'feature_set':name,'file':str(modelpath.relative_to(root)),'bytes':modelpath.stat().st_size,'sha256':digest(modelpath)})
            stores[name]={'p':predictions,'y':y,'w':w,'t':t,'e':e,'groups':group,'decisions':decision}
            caches = {key:MetricsCache(y,p,w,t,e) for key,p in predictions.items() if key!='winner_raw'}
            LOG.info('%s: bootstrap 1000 для %d OOF вариантов',name,len(caches))
            with threadpool_limits(limits=1):boot=bootstrap_caches(caches)
            for key,c in caches.items():
                point=c.evaluate()
                for j,metric in enumerate(METRICS):
                    lo,hi=np.nanquantile(boot[key][:,j],[.025,.975])
                    label = ' / '.join(VARIANT_KK.get(part,part) for part in key.split('::'))
                    comparison_rows.append({'Контур':SET_KK[name],'Модель':label,'Өлшем':METRICS[metric],'Баға':point[metric],'95% ДИ төмен':float(lo),'95% ДИ жоғары':float(hi)})
            if name=='full':
                for algorithm in ALGORITHMS:
                    delta=boot['fe::'+algorithm]-boot['raw::'+algorithm]
                    a=caches['fe::'+algorithm].evaluate();b=caches['raw::'+algorithm].evaluate()
                    for j,metric in enumerate(METRICS):
                        lo,hi=np.nanquantile(delta[:,j],[.025,.975])
                        ablation_rows.append({'Модель':algorithm,'Өлшем':METRICS[metric],'Айырма':a[metric]-b[metric],'95% ДИ төмен':float(lo),'95% ДИ жоғары':float(hi)})
            for mode,dd in decision.items():clinical_rows.append({'Контур':SET_KK[name],'Режим':MODE_KK[mode],**clinical(y,dd,w,len(d))})
            rr,cc,pv = risk_groups(d,t,e,group,name);risk_rows.extend(rr);curve_rows.extend(cc);pvalues[name]=pv
            oof=d[['ID']].copy();oof['cv_fold']=folds;oof['time_months']=t;oof['event_type']=e
            oof['target24_observed']=np.where(w>0,y,np.nan);oof['ipcw']=w;oof['risk_group']=group
            for key,p in predictions.items():oof[key]=p
            for key,v in decision.items():oof['decision_'+key]=v.astype(int)
            oof.to_csv(out/f'oof_{name}.csv',index=False,encoding='utf-8-sig')
            alt_y=((alt_e==1)&(alt_t<=TAU)).astype(int)
            for key,val in score(alt_y,predictions['final'],alternative_w,alt_t,alt_e).items():
                sensitivity_rows.append({'Контур':SET_KK[name],'Өлшем':METRICS[key],'Соңғы зертханадағы цензура':val,'Ескерту':'Модель қайта оқытылмады; нәтиже анықтамасының сезімталдығы'})
            del models,frozen
        risk_table,curves = pd.DataFrame(risk_rows),pd.DataFrame(curve_rows)
        subgroup = subgroup_audit(d,t,e,stores['full']['p']['final'],stores['full']['w'])
        cohort_rows=[{'Көрсеткіш':k,'Мәні':v} for k,v in {
            'Барлық пациенттер':info['n'],'Барлық мерзімдегі үдеу':info['events_all'],'24 айдағы үдеу':info['events_24'],
            '24 айдағы үдеу, % (бақыланған сан / N)':100*info['events_24']/len(d),'Үдеуге дейінгі өлім':info['deaths_first'],
            '24 айдағы бәсекелес өлім':info['deaths_24'],'Ерте цензура (<24 ай)':info['early_censored'],'Шығарылған пациенттер':0,
            'Жасы, медиана':float(d.age.median()),'Ерлер, саны':int(d.gender.eq(1).sum()),'Диабет, саны':int(d.diabetes.eq(1).sum()),
            'Бастапқы eGFR, медиана':float(d.eGFR.median()),'UPCR, медиана (г/г)':float(d.UPCR.median()),
            'Гемоглобин, медиана (г/дл)':float(d.Hb.median()),'Қан альбумині, медиана (г/дл)':float(d.Alb.median()),
            'Соңғы зертханадан кейінгі үдеу':info['prog_after_lab_end'],'Соңғы зертханадан кейінгі өлім':info['death_after_lab_end']}.items()]
        save_table(root,'table_04_cohort_summary_kk','CKD-ROUTE когорты және бастапқы көрсеткіштер',pd.DataFrame(cohort_rows))
        save_table(root,'table_04_model_comparison_kk','Модельдерді салыстыру: OOF, IPCW және 95% ДИ',pd.DataFrame(comparison_rows))
        save_table(root,'table_04_ablation_kk','Бірдей конфигурациядағы клиникалық индекстің әсері',pd.DataFrame(ablation_rows))
        save_table(root,'table_04_risk_groups_kk','Үш тәуекел тобы: Аален–Йохансеннің 24 айлық бағасы',risk_table)
        save_table(root,'table_04_clinical_thresholds_kk','Нефрологтың жұмыс шектері (тек train-де таңдалған)',pd.DataFrame(clinical_rows))
        save_table(root,'table_04_subgroups_kk','Клиникалық топтардағы тұрақтылық',subgroup)
        save_table(root,'table_04_time_sensitivity_kk','Оқиға мерзімінің анықтамасына сезімталдық',pd.DataFrame(sensitivity_rows))
        roles = pd.concat(all_roles,ignore_index=True);roles.to_csv(out/'inner_roles_audit.csv',index=False,encoding='utf-8-sig')
        write_json(out/'fold_decisions.json',details);write_json(out/'model_manifest.json',model_info)
        roles_ok=all(len(g)==len(d) and g.ID.nunique()==len(d) and set(g.role)=={'build','selector','calibration','validation'}
                     for _,g in roles.groupby(['feature_set','outer_fold']))
        checked('role_ledger',roles_ok,'10 disjoint outer-fold role ledgers; all 1138 patients')
        create_figures(root,d,t,e,stores,None,risk_table,curves,pvalues)
        plot_subgroups(root,subgroup)
        LOG.info('SHAP: объяснение фактической модели на %d OOF пациентах',args.shap_rows)
        shap_table=explain(root,d,*first_model,args.shap_rows)
        save_table(root,'table_04_shap_kk','Бастапқы белгілердің 24 айлық қауіпке SHAP үлесі',shap_table)
        save_table(root,'table_04_catalog_kk','4-кезең кестелері мен суреттері',pd.DataFrame(CATALOG),previews=False)
        report=report_text(info,stores,model_info,risk_table,pvalues,time.perf_counter()-started)
        (root/'reports/stage_04_report_kk.md').write_text(report,encoding='utf-8')
        guide='''# Этап 4 — CKD-ROUTE\n\nЗапуск: run_stage_04.bat из D:\\ga_suzgi.\nExcel: data/raw/ckd_route/ROUTE_proteinuria_dataset.xlsx. Можно задать --data PATH.\nВнешние NHANES CSV не читаются. Новых пакетов survival не требуется.\nРезультат: outputs/stage_04, figures_kk/fig_04*, tables_kk/table_04*, reports/stage_04_report_kk.md.\nУспех: stage_status.json содержит PASS, external_test=CLOSED; feedback/TO_SEND_STAGE_04.zip.\nОшибка: logs/stage_04_latest.log; диагностический ZIP создаётся автоматически.\nПовторный запуск продолжает валидные кеши фолдов. --force пересчитывает обучение.\nМодели: outputs/stage_04/frozen_full.joblib и frozen_lite.joblib.\nДля joblib.load добавьте src в sys.path и импортируйте stage_04_ckd_route.\nВход модели — только перечисленные baseline-столбцы; допустимы NaN.\nМетрики берите из oof_full.csv/oof_lite.csv, а не predict_proba обучающих пациентов.\nКраткое наблюдение не превращается в отрицательный бинарный исход.\nМодель оценивает конкурирующую 24-месячную вероятность; детали и допущения — в отчёте.\nЦель времени — 5–10 минут; реальные время и платформа сохраняются в stage_status.json.\nАвтоматического перехода к Этапу 5 нет.\n'''
        (root/'README_STAGE_04_RU.md').write_text(guide,encoding='utf-8')
        readme=root/'README_START_HERE_RU.md';old=readme.read_text(encoding='utf-8-sig') if readme.exists() else '# Suzgi AI\n'
        marker='\n\n## Этап 4: CKD-ROUTE\n'
        readme.write_text(old.split(marker)[0]+marker+'Запуск run_stage_04.bat. См. README_STAGE_04_RU.md.\n',encoding='utf-8')
        names=['model_comparison_fe','pr_roc_curves','risk_stratification','calibration','shap_progression','subgroup_robustness']
        checked('six_figures_four_formats',all((root/f'figures_kk/fig_04_{n}_kk{suffix}').is_file() for n in names for suffix in ['.png','.svg','_data.csv','_data.xlsx']),'Six real-data figures, PNG300/SVG/CSV/XLSX')
        from PIL import Image
        for n in names:
            with Image.open(root/f'figures_kk/fig_04_{n}_kk.png') as im:im.verify()
        checked('predictor_isolation',all(not set(v)&set(BLOCKED) for v in FEATURES.values()),'Only explicit baseline allowlists reach PatientModel')
        checked('nhanes_external_closed',all('nhanes_2021' not in r['path'].lower() and 'nhanes_2017' not in r['path'].lower() for r in READS),'No NHANES patient-file reads')
        excel_reads = [r for r in READS if r['path'].endswith('.xlsx')]
        checked('unchanged_input_excel',len(excel_reads)==1 and digest(Path(excel_reads[0]['path']))==EXPECTED_SHA,'Original Excel SHA-256 identical before/after')
        status.update(status='PASS',checks=CHECKS,versions=versions,cohort=info,models=model_info,
            elapsed_seconds=round(time.perf_counter()-started,2),platform=platform.platform(),input_files=READS,
            limitations=['Internal CKD-ROUTE validation only','Censoring assumptions and endpoint-follow-up ambiguity disclosed',
                         'Bootstrap conditional on fitted predictions and censor models','Small-sample model-agnostic SHAP'],feedback_zip='feedback/TO_SEND_STAGE_04.zip')
        write_json(root/'stage_status.json',status);write_json(out/'stage_status.json',status)
        dest=package(root,source)
        LOG.info('PASS | external_test=CLOSED | %.1f с | %s',status['elapsed_seconds'],dest)
        return 0
    except Exception as exc:
        LOG.error('FAIL: %s\n%s',exc,traceback.format_exc())
        status.update(status='FAIL',error=str(exc),traceback=traceback.format_exc(),checks=CHECKS,elapsed_seconds=round(time.perf_counter()-started,2))
        write_json(root/'stage_status.json',status);write_json(out/'stage_status.json',status)
        try:package(root,source)
        except Exception:LOG.exception('Не удалось собрать диагностический ZIP')
        return 1


if __name__=='__main__':
    raise SystemExit(main())
