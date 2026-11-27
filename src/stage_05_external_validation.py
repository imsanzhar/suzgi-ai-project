"""Suzgi AI Stage 5: immutable temporal external validation, no external fitting.

The external cohort is opened only after six models pass development-only OOF
replay checks (absolute tolerance 1e-6). Original Stage-3 model bytes are used
when available. Missing models are rebuilt using the archived winner, blending
weights, stacking C and calibration method; no selection is rerun.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import logging
import math
import os
import platform
from pathlib import Path, PureWindowsPath
import shutil
import sys
import textwrap
import time
import traceback
import uuid
import zipfile
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits
sys.modules.setdefault('stage_05_external_validation',sys.modules[__name__])
VERSION='5.0.0'
TARGETS=('target_a_signal','target_b_acr30')
SETS=('basic','cbc','extended')
TARGET_KK={TARGETS[0]:'A: жалпы зертханалық белгі',TARGETS[1]:'B: альбуминурия'}
SET_KK={'basic':'Негізгі','cbc':'ЖҚА','extended':'Кеңейтілген'}
METRICS={'ap':'PR-AUC','auc':'ROC-AUC','brier':'Брайер бағасы','logloss':'Логарифмдік шығын','ece':'Калибрлеу қатесі (ECE)'}
MODE_KK={'se85':'Әзірлеудегі Se ≥0,85','top10':'Әзірлеудегі 10% шегі','top20':'Әзірлеудегі 20% шегі','youden':'Юден шегі','f1':'F1 шегі','fixed05':'Тұрақты 0,5 шегі'}
STEMS=['DEMO_L','CBC_L','BIOPRO_L','ALB_CR_L','BPXO_L','BMX_L','GHB_L','DIQ_L','BPQ_L','KIQ_U_L']
EPS=1e-8
LOG=logging.getLogger('stage_05')
CHECKS,CATALOG={},[]
OPENED=False
FIT_ATTEMPTS=0


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def bsha(data):return hashlib.sha256(data).hexdigest()


def checked(name,ok,detail):
    CHECKS[name]={'status':'PASS' if ok else 'FAIL','detail':str(detail)}
    if not ok:raise RuntimeError(f'{name}: {detail}')


def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8')
    temp.replace(path)


def jsonhash(obj):return bsha(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode())


def stamp():return datetime.now(timezone.utc).isoformat()


class Artifacts:
    """Read exact, hash-anchored historical artifacts, never patient test files."""
    def __init__(self,root):self.root=root;self.cache={}
    def bytes(self,stage,relative):
        key=f'{stage}:{relative}'
        if key in self.cache:return self.cache[key]
        expected=ANCHORS[key]
        p=self.root/relative
        data=None
        if relative!='stage_status.json' and p.is_file():data=p.read_bytes()
        if data is None:
            name=f'TO_SEND_STAGE_{stage:02}.zip'
            candidates=[self.root/'feedback'/name,self.root/name]
            candidates=[p for p in candidates if p.is_file()]
            if not candidates:
                candidates=list((self.root/'feedback').glob(f'TO_SEND_STAGE_{stage:02}*.zip'))+list(self.root.glob(f'TO_SEND_STAGE_{stage:02}*.zip'))
            checked('artifact_archive_unique_'+str(stage),len(candidates)>=1,'Need '+name)
            valid=[]
            for archive in sorted(set(candidates)):
                with zipfile.ZipFile(archive) as z:
                    if relative in z.namelist():
                        candidate=z.read(relative)
                        if bsha(candidate)==expected:valid.append(candidate)
            checked('archived_artifact_'+key,len(valid)>=1,relative)
            data=valid[0]
        checked('anchor_'+key,bsha(data)==expected,'SHA-256 matches reviewed Stage '+str(stage))
        self.cache[key]=data
        return data
    def json(self,stage,relative):return json.loads(self.bytes(stage,relative).decode('utf-8-sig'))
    def csv(self,stage,relative):return pd.read_csv(io.BytesIO(self.bytes(stage,relative)))


def import_stage3(data,folder):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'stage_03_ensembles_fe.py'
    if not path.exists():path.write_bytes(data)
    checked('stage3_snapshot',sha(path)==bsha(data),'Exact archived source; never run Stage-3 main')
    spec=importlib.util.spec_from_file_location('stage_03_ensembles_fe',path)
    module=importlib.util.module_from_spec(spec)
    sys.modules['stage_03_ensembles_fe']=module
    spec.loader.exec_module(module)
    return module


class ReplayedFold:
    def __init__(self,plan,winner,pools,weights,meta,calibrator):
        self.plan,self.winner,self.pools=plan,winner,pools
        self.weights,self.meta,self.calibrator=weights,meta,calibrator
    def predict_proba(self,x):
        s3=sys.modules['stage_03_ensembles_fe']
        if self.winner=='Baseline matched':
            z=s3.engineer(x,self.plan,False)
            p=np.mean([m.predict_proba(z)[:,1] for m in self.pools['baseline']],axis=0)
        elif self.winner in s3.ALGORITHMS:
            z=s3.engineer(x,self.plan)
            p=np.mean([m.predict_proba(z)[:,1] for m in self.pools[self.winner]],axis=0)
        else:
            z=s3.engineer(x,self.plan)
            matrix=np.column_stack([np.mean([m.predict_proba(z)[:,1] for m in self.pools[n]],axis=0) for n in s3.ALGORITHMS])
            p=matrix@self.weights if self.winner=='Weighted Blending' else self.meta.predict_proba(matrix)[:,1]
        if self.winner!='Baseline matched':p=np.asarray(p,dtype=np.float64)
        p=np.clip(self.calibrator.predict_proba(p[:,None])[:,1],EPS,1-EPS)
        return np.column_stack([1-p,p])


class ReplayedFrozen:
    def __init__(self,folds,target,fset,thresholds):
        self.folds,self.target,self.feature_set,self.thresholds=folds,target,fset,thresholds
        self.classes_=np.array([0,1])
    def predict_proba(self,x):
        p=np.mean([m.predict_proba(x)[:,1] for m in self.folds],axis=0)
        return np.column_stack([1-p,p])


for cls in (ReplayedFold,ReplayedFrozen):cls.__module__='stage_05_external_validation'


def replay_fold(s3,x,y,folds,record,plan,params,baseline,jobs,workers):
    """Only fit prechosen components on development data; no minimize/choose."""
    checked('replay_before_open',not OPENED,'No fitting after external access')
    seed,fold=int(record['seed']),int(record['fold'])
    train=np.flatnonzero(folds!=fold);val=np.flatnonzero(folds==fold)
    build,rest=train_test_split(train,test_size=.25,stratify=y[train],random_state=seed)
    select,cal=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=seed+1)
    checked(f'replay_sizes_{seed}',[len(build),len(select),len(cal),len(val)]==[record[k] for k in ('n_build','n_selector','n_calibration','n_validation')],'Same Stage-3 roles')
    inner=list(StratifiedKFold(2,shuffle=True,random_state=seed+2).split(build,y[build]))
    winner=record['winner']
    names=['baseline'] if winner=='Baseline matched' else ([winner] if winner in s3.ALGORITHMS else list(s3.ALGORITHMS))
    def one(name):
        base=name=='baseline'
        algorithm=baseline if base else name
        z=s3.engineer(x.iloc[build],plan,not base)
        zc=s3.engineer(x.iloc[cal],plan,not base)
        zv=s3.engineer(x.iloc[val],plan,not base)
        oo=np.zeros(len(build));models=[];pc=[];pv=[]
        for j,(a,b) in enumerate(inner):
            m=s3.build_model(algorithm,params[algorithm],y[build[a]],seed+j+3,jobs)
            m.fit(z.iloc[a],y[build[a]])
            oo[b]=m.predict_proba(z.iloc[b])[:,1]
            pc.append(m.predict_proba(zc)[:,1]);pv.append(m.predict_proba(zv)[:,1]);models.append(m)
        return name,oo,np.mean(pc,axis=0),np.mean(pv,axis=0),models
    results=joblib.Parallel(n_jobs=workers,prefer='threads')(joblib.delayed(one)(n) for n in names)
    pools={n:m for n,_,_,_,m in results}
    oo=np.column_stack([r[1] for r in results]);pc=np.column_stack([r[2] for r in results]);pv=np.column_stack([r[3] for r in results])
    # Stage 3 stacks all six FE predictions before selecting one column. Its
    # float64 models promote XGBoost's float32 averages to float64. Preserve
    # that promotion even when replay only fits the selected single model.
    # The separately handled baseline keeps its original estimator dtype.
    if winner!='Baseline matched':pc=pc.astype(np.float64);pv=pv.astype(np.float64)
    weights=np.asarray(record['weights'],float)
    meta=None
    if winner in s3.ALGORITHMS or winner=='Baseline matched':calp=pc[:,0];valp=pv[:,0]
    elif winner=='Weighted Blending':
        calp=pc@weights;valp=pv@weights
    else:
        c=float(winner.rsplit('=',1)[1])
        meta=LogisticRegression(C=c,max_iter=500,random_state=seed).fit(oo,y[build])
        calp=meta.predict_proba(pc)[:,1];valp=meta.predict_proba(pv)[:,1]
    method=record['calibration'][winner]['method']
    calibrator=CalibratedClassifierCV(s3.ProbabilityOnly(),method=method,
        cv=StratifiedKFold(2,shuffle=True,random_state=seed+16),ensemble=True,n_jobs=1)
    calibrator.fit(calp[:,None],y[cal])
    model=ReplayedFold(plan,winner,pools,weights,meta,calibrator)
    p=np.clip(calibrator.predict_proba(valp[:,None])[:,1],EPS,1-EPS)
    return model,p


def metric_point(y,p,w=None):
    return WeightedCache(y,p).evaluate(np.ones(len(y)) if w is None else np.asarray(w,float))


class WeightedCache:
    def __init__(self,y,p):
        self.y=np.asarray(y,int);self.p=np.clip(np.asarray(p,float),EPS,1-EPS)
        self.order=np.argsort(-self.p,kind='stable');v=self.p[self.order]
        self.starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]
        self.bins=np.minimum((self.p*10).astype(int),9)
        self.square=(self.p-self.y)**2
        self.loss=-self.y*np.log(self.p)-(1-self.y)*np.log1p(-self.p)
    def evaluate(self,w):
        w=np.asarray(w,float);total=w.sum()
        positive=np.add.reduceat((w*self.y)[self.order],self.starts)
        negative=np.add.reduceat((w*(1-self.y))[self.order],self.starts)
        tp,fp=positive.cumsum(),negative.cumsum()
        if total<=0 or tp[-1]<=0 or fp[-1]<=0:return {k:np.nan for k in METRICS}
        ap=np.sum(positive*tp/np.maximum(tp+fp,EPS))/tp[-1]
        auc=np.sum(negative*(tp-.5*positive))/(tp[-1]*fp[-1])
        ece=np.abs(np.bincount(self.bins,weights=w*(self.y-self.p),minlength=10)).sum()/total
        return dict(zip(METRICS,map(float,(ap,auc,np.dot(w,self.square)/total,np.dot(w,self.loss)/total,ece))))


def patient_bootstrap(caches,seed=42,iterations=1000):
    rng=np.random.default_rng(seed);n=len(next(iter(caches.values())).y)
    samples={k:[] for k in caches}
    for _ in range(iterations):
        f=np.bincount(rng.integers(0,n,n),minlength=n)
        for key,c in caches.items():samples[key].append(list(c.evaluate(f).values()))
    return {k:np.asarray(v) for k,v in samples.items()}


def survey_bootstrap(caches,weights,df,design,seed=43,iterations=1000):
    """Rao-Wu rescaled PSU bootstrap: sample (m_h-1) PSUs within stratum."""
    rng=np.random.default_rng(seed)
    units=design[['sdmvstra','sdmvpsu']].drop_duplicates().sort_values(['sdmvstra','sdmvpsu'])
    groups=[]
    for h,g in units.groupby('sdmvstra'):
        psus=g.sdmvpsu.to_numpy()
        checked('survey_stratum_'+str(h),len(psus)>=2,'Full DEMO design has >=2 PSUs')
        indices=[np.flatnonzero((df.sdmvstra.to_numpy()==h)&(df.sdmvpsu.to_numpy()==p)) for p in psus]
        groups.append(indices)
    samples={k:[] for k in caches}
    for _ in range(iterations):
        factor=np.zeros(len(df))
        for indices in groups:
            m=len(indices);count=np.bincount(rng.integers(0,m,m-1),minlength=m)*m/(m-1)
            for ix,f in zip(indices,count):factor[ix]=f
        for key,c in caches.items():samples[key].append(list(c.evaluate(weights[key]*factor).values()))
    return {k:np.asarray(v) for k,v in samples.items()}


ANCHORS={'1:stage_status.json': '193708ef7c52f8fc53642bc3e75794713b4b6023818fd75249facbf30c7be6fb', '1:outputs/stage_01/protocol_locked.json': '74c1bec4fc55f01e0fab613f290f1d4ca2ea8d2e5d0819d935bc1fe3ac52321b', '1:outputs/stage_01/raw_files_manifest.json': '72dda106958690867f1abd0520b5e8c4373bc3d8e08356966721a78cd363299e', '3:src/stage_03_ensembles_fe.py': 'e2698e1267ecbb85b4ff8faae5e26aeca3c7739b89e33506906c1757f6e51ca1', '3:configs/stage_03_locked.json': '3344673eecbb832dbac7a6deb0e26ae31b521d0bf31794c9539b743cb0272a7a', '3:outputs/stage_03/stage_status.json': '13d07ab8b37b915aa5beb8af35efc328705e3228ad59e2500d7270d5c1a3d752', '3:outputs/stage_03/model_manifest.json': '77b2069abcb227b85943d33ef6ff66800f6527aabdfd90187243aab6cea0c834', '3:outputs/stage_03/fold_decisions.json': '3b842c8d4294b64cb47531edb78330415ec8f56b295b2241b572314c3cd4abb0', '3:tables_kk/table_03_bootstrap_ci_kk.csv': 'd81fe0e75cee8b1ea8d5ce6bbae85737736fc6a16d4bf62cc10172e78b9b8fc5', '3:tables_kk/table_03_thresholds_kk.csv': 'bc5d568dbcda7ae3e4f82bb62ef1b5c573c2f9f484762dec5912be473f81c309', '3:tables_kk/table_03_frozen_choices_kk.csv': '3aba65a406f5833f60c384ce88b05c0e67b465a867a886ca67eaf1350f84be4e', '3:outputs/stage_03/params_target_a_signal__basic.json': '01c3ef5926767e704796acba205208199cec8a0801117cc1516a0cde986247d2', '3:outputs/stage_03/oof_target_a_signal__basic.csv': 'a81775c134ac719cd58eea2c7e0645160d7da696404d7cea4c2a67ec8f1cd854', '3:outputs/stage_03/params_target_a_signal__cbc.json': '7b7893a71636a06abe38ce0f42b14a273e8a482f1e918187d370ec56de0bc174', '3:outputs/stage_03/oof_target_a_signal__cbc.csv': 'fe0a91a1bbd1315513b15c446277b6cd516ea5ac6483e3384aaa54a44fa9c9db', '3:outputs/stage_03/params_target_a_signal__extended.json': 'ff200ae2d7505207880953a4ac6e9e669db9c3aa232c06cc81a67deb8853685f', '3:outputs/stage_03/oof_target_a_signal__extended.csv': 'd4e3ffb3844d75cc9725fb302fb67b4197509338f850903a1aece081d5c4fa36', '3:outputs/stage_03/params_target_b_acr30__basic.json': 'cb486c00a874def2a6413520500dfa6a2914df09dddcc6b026a3b848de0f64ef', '3:outputs/stage_03/oof_target_b_acr30__basic.csv': 'efb4876335cae213c1d0c8468c6914c4e3838443c2a6032a05e7f85eb17ec1e7', '3:outputs/stage_03/params_target_b_acr30__cbc.json': '91483ce10786a4030a68e143643c9f15911b595b841124f26e8ff7ae6efc1f42', '3:outputs/stage_03/oof_target_b_acr30__cbc.csv': '7cdb930993e6b092fdbaa6c0a4411a90692772cb4518e170b7e175dad02dfd79', '3:outputs/stage_03/params_target_b_acr30__extended.json': 'c502e7272275c96c8c92a2e3067b4175e051a44d308cec070c6b9cc25f06ff1d', '3:outputs/stage_03/oof_target_b_acr30__extended.csv': 'd5af7137a4da3d8478f927bb3d29cd8f37bf59a77aaf6f1b82c4a4c4b728fe8f', '4:outputs/stage_04/stage_status.json': '3bd0cd641e987b39dde2b765bce70ad3f276475033f9787dd08c9d11e656d0f1', '4:tables_kk/table_04_model_comparison_kk.csv': '582dbe034712e84acf7bff2625ff5ef4a484c28de79cf23fd22468778e87a2fe'}


def input_record(lock,filename):
    matches=[r for r in lock['input_files'] if PureWindowsPath(r['path']).name==filename]
    checked('locked_input_'+filename,len(matches)==1,filename)
    return matches[0]


def verified_development(root,lock):
    paths={'data':'data/processed/nhanes_2017_2020_prepared.csv','splits':'splits/nhanes_2017_2020_folds.csv',
           'cbc':'data/raw/nhanes_2017_2020/P_CBC.xpt'}
    for name,relative in paths.items():
        path=root/relative
        if not path.is_file():raise FileNotFoundError('Нет входа Этапа 1: '+str(path))
        checked('development_sha_'+name,sha(path)==input_record(lock,path.name)['sha256'],path)
    d=pd.read_csv(root/paths['data']);sp=pd.read_csv(root/paths['splits'])
    checked('development_n',len(d)==8019 and d.SEQN.is_unique and d.cycle.eq('nhanes_2017_2020').all(),'8019 development patients')
    for c in ['SEQN','cv_fold',*TARGETS]:checked('split_'+c,np.array_equal(d[c],sp[c]),c)
    checked('five_folds',set(d.cv_fold)==set(range(5)),'Exact Stage-1 folds')
    cbc=pd.read_sas(root/paths['cbc'],format='xport',encoding='latin1')
    checked('development_cbc_id',cbc.SEQN.is_unique,'One CBC record per participant')
    original=d.SEQN.to_numpy().copy()
    extra=[c for c in ['LBDNENO','LBDLYMNO'] if c not in d]
    d=d.merge(cbc[['SEQN']+extra],on='SEQN',how='left',sort=False,validate='one_to_one')
    checked('development_join',np.array_equal(original,d.SEQN),'Unchanged development order')
    return d


def verify_models(root,out,art,s3,lock,dev,jobs,workers):
    manifest=art.json(3,'outputs/stage_03/model_manifest.json')
    decisions=art.json(3,'outputs/stage_03/fold_decisions.json')
    choices=art.csv(3,'tables_kk/table_03_frozen_choices_kk.csv')
    old_thresholds=art.csv(3,'tables_kk/table_03_thresholds_kk.csv')
    checked('stage3_threshold_table_schema','Режим' in old_thresholds and 'Бағалау' in old_thresholds,'Metrics table; numeric deployment cutoffs are in model_manifest.json')
    modeldir=out/'cache/models';modeldir.mkdir(parents=True,exist_ok=True)
    entries,models,references,audit=[],{},{},[]
    folds=dev.cv_fold.to_numpy(int)
    for t in TARGETS:
        for fset in SETS:
            key=t+'__'+fset
            rec=next(r for r in manifest if r['target']==t and r['feature_set']==fset)
            ref=art.csv(3,f'outputs/stage_03/oof_{key}.csv')
            for c in ['SEQN','cv_fold',t]:checked('reference_'+key+'_'+c,np.array_equal(ref[c],dev[c]),c)
            reference=ref['final'].to_numpy(float);y=ref[t].to_numpy(int)
            records=sorted([r for r in decisions if r['target']==t and r['feature_set']==fset],key=lambda r:r['fold'])
            checked('five_recipes_'+key,len(records)==5 and [r['winner'] for r in records]==rec['winner_per_fold'],'Exact frozen winners')
            for r in records:
                row=choices[(choices['Мақсат']==s3.TARGET_KK[t])&(choices['Жиын']==s3.SET_KK[fset])&(choices['Сыртқы фолд']==r['fold'])]
                checked('choice_'+key+'_'+str(r['fold']),len(row)==1 and row.iloc[0]['Таңдалған модель']==s3.VARIANT_KK.get(r['winner'],r['winner'])
                    and row.iloc[0]['Калибрлеу']==r['calibration'][r['winner']]['method'],'CSV/JSON winner and calibration agree')
            original=root.joinpath(*PureWindowsPath(rec['path']).parts)
            dest=modeldir/f'{key}.joblib'
            origin='original_stage3_joblib'
            if original.is_file():
                checked('original_model_sha_'+key,sha(original)==rec['sha256'],original)
                if not dest.exists() or sha(dest)!=rec['sha256']:shutil.copy2(original,dest)
                model=joblib.load(dest)
            else:
                origin='development_only_frozen_recipe_replay'
                cached=dest.with_suffix('.replay.json')
                signature=jsonhash({'anchors':ANCHORS,'key':key,'versions':lock['versions'],'dev_sha':input_record(lock,'nhanes_2017_2020_prepared.csv')['sha256']})
                if dest.exists() and cached.exists() and json.loads(cached.read_text())['signature']==signature:
                    cm=json.loads(cached.read_text());checked('replayed_cache_'+key,sha(dest)==cm['sha256'],'Sealed replay cache')
                    model=joblib.load(dest)
                else:
                    LOG.info('%s: готовой модели нет; восстановление замороженных компонентов только на 2017–2020',key)
                    params=art.json(3,f'outputs/stage_03/params_{key}.json')['params']
                    baseline=lock['stage2_best'][key]['model'];fitted=[]
                    for r in records:
                        with threadpool_limits(limits=1):m,_=replay_fold(s3,dev,y,folds,r,lock['plans'][fset],params,baseline,jobs,workers)
                        fitted.append(m)
                    model=ReplayedFrozen(fitted,t,fset,rec['thresholds'])
                    joblib.dump(model,dest,compress=1)
                    write_json(cached,{'signature':signature,'sha256':sha(dest)})
            checked('model_structure_'+key,len(model.folds)==5 and model.target==t and model.feature_set==fset,'Five calibrated fold recipes')
            checked('numeric_frozen_thresholds_'+key,model.thresholds==rec['thresholds'],'No threshold estimation in Stage 5')
            oof=np.empty(len(dev))
            for fold,m in enumerate(model.folds):
                checked('winner_'+key+'_'+str(fold),m.winner==records[fold]['winner'],'Archived winner')
                checked('fold_plan_'+key+'_'+str(fold),m.plan==lock['plans'][fset],'Exact Stage-3 feature plan')
                actual_cal=getattr(m,'calibrator',None)
                if actual_cal is None:actual_cal=m.calibrators[m.winner]
                checked('calibration_method_'+key+'_'+str(fold),actual_cal.method==records[fold]['calibration'][m.winner]['method'],'Frozen calibration method')
                actual_weights=getattr(m,'weights',None)
                if actual_weights is None:actual_weights=m.recipes['weights']
                checked('blending_weights_'+key+'_'+str(fold),np.array_equal(np.asarray(actual_weights),np.asarray(records[fold]['weights'])),'Exact archived blending weights')
                if m.winner.startswith('OOF Stacking'):
                    actual_meta=getattr(m,'meta',None)
                    if actual_meta is None:actual_meta=m.recipes[m.winner]
                    checked('stacking_C_'+key+'_'+str(fold),actual_meta.C==float(m.winner.rsplit('=',1)[1]),'Frozen stacking regularization')
                va=np.flatnonzero(folds==fold)
                oof[va]=m.predict_proba(dev.iloc[va][lock['plans'][fset]['inputs']])[:,1]
            max_delta=float(np.max(np.abs(oof-reference)))
            checked('oof_probabilities_'+key,max_delta<=1e-6,f'Max |delta p|={max_delta:.12g}; abort before opening if not identical')
            actual=s3.metric_values(y,oof);expected=s3.metric_values(y,reference)
            checked('oof_metrics_'+key,all(abs(actual[k]-expected[k])<=1e-6 for k in expected),{'actual':actual,'reference':expected})
            references[key]={'y':y,'p':reference,'metric':expected}
            entries.append({'key':key,'target':t,'feature_set':fset,'path':str(dest.relative_to(out)),
                'sha256':sha(dest),'original_sha256':rec['sha256'],'origin':origin,'thresholds':rec['thresholds'],'winners':rec['winner_per_fold']})
            models[key]=model
            audit.append({'key':key,'max_probability_delta':max_delta,'actual':actual,'reference':expected,'origin':origin})
            LOG.info('%s: OOF identity PASS (max delta %.3g)',key,max_delta)
    write_json(out/'model_oof_identity_audit.json',audit)
    return entries,models,references


def external_path(root):return root/'data/processed/nhanes_2021_2023_prepared.csv'


def preflight_external_files(root,raw_manifest):
    # Existence/size only. No hashing or patient-content read before the gate.
    path=external_path(root)
    checked('external_csv_exists',path.is_file(),'Required Stage-1 external prepared CSV: '+str(path))
    for stem in STEMS:
        p=root/f'data/raw/nhanes_2021_2023/{stem}.xpt'
        r=next(r for r in raw_manifest if r['dataset_group']=='nhanes_2021_2023' and r['file_name']==stem+'.xpt')
        checked('external_source_exists_'+stem,p.is_file() and p.stat().st_size==r['size_bytes'],'Metadata-only preflight: '+str(p))


def ckdepi(scr,age,female):
    k=np.where(female,.7,.9);a=np.where(female,-.241,-.302)
    ratio=np.asarray(scr)/k
    return 142*np.minimum(ratio,1)**a*np.maximum(ratio,1)**-1.2*.9938**np.asarray(age)*np.where(female,1.012,1.)


def verify_external_against_raw(ext,tables,protocol):
    """Independently replay the fixed Stage-1 preparation, never refit a method."""
    merged=tables['DEMO_L'].copy()
    for stem in STEMS[1:]:
        q=tables[stem].copy();overlap=[c for c in q if c in merged and c!='SEQN']
        q=q.rename(columns={c:c+'__'+stem for c in overlap})
        merged=merged.merge(q,on='SEQN',how='left',sort=False,validate='one_to_one')
    r=pd.DataFrame({'SEQN':merged.SEQN.astype(int)})
    r['age_years']=merged.RIDAGEYR;r['sex_female']=(merged.RIAGENDR==2).astype(int);r['bmi_kg_m2']=merged.BMXBMI
    r['sbp_mean_mmhg']=merged[['BPXOSY1','BPXOSY2','BPXOSY3']].mean(axis=1)
    r['dbp_mean_mmhg']=merged[['BPXODI1','BPXODI2','BPXODI3']].mean(axis=1)
    mapping={'hgb_g_l':('LBXHGB',10),'rbc_10e12_l':('LBXRBCSI',1),'wbc_10e9_l':('LBXWBCSI',1),
        'plt_10e9_l':('LBXPLTSI',1),'hct_pct':('LBXHCT',1),'mcv_fl':('LBXMCVSI',1),'mch_pg':('LBXMCHSI',1),
        'rdw_pct':('LBXRDW',1),'hba1c_pct':('LBXGH',1),'glucose_mmol_l':('LBXSGL',.05551),
        'total_chol_mmol_l':('LBXSCH',.02586),'triglycerides_mmol_l':('LBXSTR',.01129),'serum_albumin_g_l':('LBXSAL',10)}
    for name,(raw,factor) in mapping.items():r[name]=merged[raw]*factor
    h=protocol['protocol']['urine_albumin_harmonization']
    backward=h['backward_intercept']+h['backward_slope']*merged.URXUMA
    harmonized=np.where(merged.URXUMA.isna(),np.nan,np.where((merged.URDUMALC==1)|(backward<=h['fia_llod_fill_ug_ml']),h['fia_llod_fill_ug_ml'],backward))
    r['acr_harmonized_mg_g']=np.round(harmonized/merged.URXUCR*100,2)
    r['acr_published_mg_g']=merged.URDACT
    r['egfr_ckdepi_2021']=ckdepi(merged.LBXSCR,merged.RIDAGEYR,merged.RIAGENDR==2)
    eligible=(merged.RIDAGEYR>=18)&merged.LBXSCR.notna()&merged.URDACT.notna()&r.acr_harmonized_mg_g.notna()&(merged.RIDEXPRG!=1)&(merged.KIQ025!=1)
    r['target_a_signal']=((r.egfr_ckdepi_2021<60)|(r.acr_harmonized_mg_g>=30)).astype(int)
    r['target_b_acr30']=(r.acr_harmonized_mg_g>=30).astype(int)
    r['target_a_orig_urdact']=((r.egfr_ckdepi_2021<60)|(r.acr_published_mg_g>=30)).astype(int)
    r['target_b_orig_urdact']=(r.acr_published_mg_g>=30).astype(int)
    r['egfr_ge_60']=(r.egfr_ckdepi_2021>=60).astype(int)
    r['known_diabetes_selfrep']=(merged.DIQ010==1).astype(int);r['known_htn_selfrep']=(merged.BPQ020==1).astype(int)
    r['wt_mec']=merged.WTMEC2YR
    ph='WTPH2YR__CBC_L' if 'WTPH2YR__CBC_L' in merged else 'WTPH2YR'
    r['wt_phlebotomy']=merged[ph];r['sdmvstra']=merged.SDMVSTRA;r['sdmvpsu']=merged.SDMVPSU
    r=r.loc[eligible].reset_index(drop=True)
    checked('external_n',len(ext)==len(r)==protocol['audit_2021_2023']['n_eligible_final']==5509,'Same fixed Stage-1 cohort')
    checked('external_cycle',ext.cycle.eq('nhanes_2021_2023').all() and ext.SEQN.is_unique,'2021–2023 only, unique IDs')
    checked('external_exact_ids',np.array_equal(ext.SEQN,r.SEQN),'Exact Stage-1 participant IDs/order')
    for c in [*TARGETS,'target_a_orig_urdact','target_b_orig_urdact','egfr_ge_60','known_diabetes_selfrep','known_htn_selfrep']:
        checked('external_binary_'+c,c in ext and ext[c].isin([0,1]).all(),c)
    for c in r:
        checked('external_raw_equivalence_'+c,c in ext and np.allclose(ext[c].to_numpy(float),r[c].to_numpy(float),rtol=1e-10,atol=1e-10,equal_nan=True),c)
    cbc=tables['CBC_L']
    extra=[c for c in ('LBDNENO','LBDLYMNO') if c not in ext]
    ext=ext.merge(cbc[['SEQN']+extra],on='SEQN',how='left',sort=False,validate='one_to_one')
    for c in ('LBDNENO','LBDLYMNO'):
        expected=cbc.set_index('SEQN')[c].reindex(ext.SEQN).to_numpy(float)
        checked('external_differential_'+c,np.allclose(ext[c],expected,equal_nan=True,rtol=1e-12,atol=1e-12),c)
    design=tables['DEMO_L'][['SDMVSTRA','SDMVPSU']].rename(columns={'SDMVSTRA':'sdmvstra','SDMVPSU':'sdmvpsu'}).dropna().drop_duplicates()
    return ext,design


def open_external_once(root,protocol,raw_manifest,dev_ids,ledger,ledger_path):
    global OPENED
    checked('external_gate_verified',ledger['phase']=='OPENING' and ledger['models_verified']==6,'All development checks completed')
    OPENED=True
    path=external_path(root)
    data=path.read_bytes()  # First authorized patient-content access.
    receipts=[{'path':str(path),'sha256':bsha(data),'historical_sha256_available':False}]
    ext=pd.read_csv(io.BytesIO(data))
    tables={}
    for stem in STEMS:
        p=root/f'data/raw/nhanes_2021_2023/{stem}.xpt'
        raw=p.read_bytes()
        expected=next(r for r in raw_manifest if r['dataset_group']=='nhanes_2021_2023' and r['file_name']==stem+'.xpt')
        checked('external_raw_sha_'+stem,bsha(raw)==expected['sha256'],'Exact Stage-1 XPT hash')
        receipts.append({'path':str(p),'sha256':bsha(raw),'historical_sha256_available':True})
        table=pd.read_sas(io.BytesIO(raw),format='xport',encoding='latin1')
        checked('external_raw_unique_'+stem,table.SEQN.is_unique,stem)
        tables[stem]=table
    ext,design=verify_external_against_raw(ext,tables,protocol)
    overlap=set(map(int,dev_ids))&set(map(int,ext.SEQN))
    assert len(overlap)==0,'Development/external SEQN overlap'
    checked('cohort_disjoint',len(overlap)==0,'0 shared participants')
    ledger['external_files']=receipts
    write_json(ledger_path,ledger)
    return ext,design


def ban_fitting(s3):
    """Fail immediately on any accidental post-opening training call."""
    def forbidden(*args,**kwargs):
        global FIT_ATTEMPTS
        FIT_ATTEMPTS+=1
        raise RuntimeError('ZERO-RETUNING: fit/partial_fit/fit_transform forbidden after external opening')
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.isotonic import IsotonicRegression
    from sklearn.ensemble import ExtraTreesClassifier,GradientBoostingClassifier
    classes=[Pipeline,SimpleImputer,StandardScaler,LogisticRegression,CalibratedClassifierCV,IsotonicRegression,s3.ProbabilityOnly,ExtraTreesClassifier,GradientBoostingClassifier]
    try:
        from catboost import CatBoostClassifier
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        classes += [CatBoostClassifier,XGBClassifier,LGBMClassifier]
    except ImportError:pass
    for cls in classes:
        for method in ('fit','partial_fit','fit_transform'):
            if hasattr(cls,method):setattr(cls,method,forbidden)


def clinical(y,p,threshold):
    pos=np.asarray(y)==1;selected=np.asarray(p)>=threshold
    tp=int((pos&selected).sum());fp=int((~pos&selected).sum());fn=int((pos&~selected).sum());tn=int((~pos&~selected).sum())
    def div(a,b):return a/b if b else np.nan
    return {'Шек':float(threshold),'Сезімталдық':div(tp,tp+fn),'Ерекшелік':div(tn,tn+fp),
        'Оң болжам құндылығы (PPV)':div(tp,tp+fp),'Теріс болжам құндылығы (NPV)':div(tn,tn+fn),'F1':div(2*tp,2*tp+fp+fn),
        'Жіберілген үлес':float(selected.mean()),'Белгісі жоқтардағы қысқару, %':100*div(tn,tn+fp),
        'Жалпы жүктеменің қысқаруы, %':100*div(tn+fn,len(pos)),'TP':tp,'FP':fp,'TN':tn,'FN':fn}


def cohort_shift(dev,ext,columns):
    rows=[]
    units={'age_years':'жыл','sex_female':'әйел = 1','bmi_kg_m2':'кг/м²','sbp_mean_mmhg':'мм сын. бағ.',
        'dbp_mean_mmhg':'мм сын. бағ.','hgb_g_l':'г/л','rbc_10e12_l':'10¹²/л','wbc_10e9_l':'10⁹/л','plt_10e9_l':'10⁹/л',
        'hct_pct':'%','mcv_fl':'фл','mch_pg':'пг','rdw_pct':'%','hba1c_pct':'%','glucose_mmol_l':'ммоль/л',
        'total_chol_mmol_l':'ммоль/л','triglycerides_mmol_l':'ммоль/л','serum_albumin_g_l':'г/л'}
    for c in columns:
        a=pd.to_numeric(dev[c],errors='coerce');b=pd.to_numeric(ext[c],errors='coerce')
        pooled=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
        rows.append({'Белгі':c,'Өлшем бірлігі':units.get(c,'0/1'),'2017–2020: N':len(a),'2021–2023: N':len(b),'2017–2020: орташа':a.mean(),
            '2021–2023: орташа':b.mean(),'2017–2020: медиана':a.median(),'2021–2023: медиана':b.median(),
            '2017–2020: бос, %':100*a.isna().mean(),'2021–2023: бос, %':100*b.isna().mean(),
            'Стандартталған орташа айырма':(b.mean()-a.mean())/pooled if pooled>0 else 0.})
    return pd.DataFrame(rows)


def subgroup_metrics(ext,probabilities):
    masks={'Ерлер':ext.sex_female==0,'Әйелдер':ext.sex_female==1,'18–44 жас':ext.age_years.between(18,44),
        '45–64 жас':ext.age_years.between(45,64),'65+ жас':ext.age_years>=65,'80 жасқа толмаған':ext.age_years<80,
        'Белгілі диабет жоқ':ext.known_diabetes_selfrep==0,'Белгілі диабет бар':ext.known_diabetes_selfrep==1,
        'Белгілі гипертония жоқ':ext.known_htn_selfrep==0,'Белгілі гипертония бар':ext.known_htn_selfrep==1,
        'Екі диагноз да көрсетілмеген':(ext.known_diabetes_selfrep==0)&(ext.known_htn_selfrep==0),'eGFR ≥60':ext.egfr_ge_60==1}
    rows=[]
    for ti,t in enumerate(TARGETS):
        p=probabilities[t+'__extended']
        for label,mask in masks.items():
            m=np.asarray(mask);y=ext.loc[mask,t].to_numpy(int)
            ok=len(y)>=30 and len(np.unique(y))==2 and min(int(y.sum()),int(len(y)-y.sum()))>=10
            if len(y)==0:continue
            cache=WeightedCache(y,p[m]);point=cache.evaluate(np.ones(len(y)))
            boot=patient_bootstrap({'x':cache},seed=500+ti)['x'] if ok else None
            for j,key in enumerate(METRICS):
                if key not in ('ap','auc','brier'):continue
                lo,hi=np.nanquantile(boot[:,j],[.025,.975]) if boot is not None else (np.nan,np.nan)
                rows.append({'Мақсат':TARGET_KK[t],'Топ':label,'Адам саны':len(y),'Белгі саны':int(y.sum()),
                    'Белгі жиілігі':float(y.mean()),'Өлшем':METRICS[key],'Баға':point[key],'95% ДИ төмен':float(lo),'95% ДИ жоғары':float(hi),
                    'Ескерту':'' if ok else 'Шағын топ: ДИ есептелмеді'})
    return pd.DataFrame(rows)


def analysis(ctx,ext,design,predictions):
    dev=ctx['dev'];refs=ctx['references']
    internal={k:WeightedCache(r['y'],r['p']) for k,r in refs.items()}
    external={}
    for t in TARGETS:
        for s in SETS:
            key=t+'__'+s
            external[key+'::harm']=WeightedCache(ext[t],predictions[key])
            alt='target_a_orig_urdact' if t==TARGETS[0] else 'target_b_orig_urdact'
            external[key+'::original']=WeightedCache(ext[alt],predictions[key])
    LOG.info('Bootstrap 1000: internal OOF and external patient samples')
    iboot=patient_bootstrap(internal,seed=101);eboot=patient_bootstrap(external,seed=202)
    primary,rows,sensitivity=[],[],[]
    for t in TARGETS:
        for s in SETS:
            key=t+'__'+s
            a=internal[key].evaluate(np.ones(len(dev)))
            b=external[key+'::harm'].evaluate(np.ones(len(ext)))
            result={'target':t,'feature_set':s,'internal':{},'external':{}}
            for j,m in enumerate(METRICS):
                il,ih=np.nanquantile(iboot[key][:,j],[.025,.975]);el,eh=np.nanquantile(eboot[key+'::harm'][:,j],[.025,.975])
                dl,dh=np.nanquantile(eboot[key+'::harm'][:,j]-iboot[key][:,j],[.025,.975])
                rows.append({'Мақсат':TARGET_KK[t],'Жиын':SET_KK[s],'Өлшем':METRICS[m],'Ішкі OOF':a[m],'OOF ДИ төмен':float(il),'OOF ДИ жоғары':float(ih),
                    'Сыртқы тест':b[m],'Сыртқы ДИ төмен':float(el),'Сыртқы ДИ жоғары':float(eh),'Айырма (сыртқы−ішкі)':b[m]-a[m],
                    'Айырма ДИ төмен':float(dl),'Айырма ДИ жоғары':float(dh)})
                result['internal'][m]={'point':a[m],'ci':[float(il),float(ih)]};result['external'][m]={'point':b[m],'ci':[float(el),float(eh)]}
            primary.append(result)
    weighted,weightmap={},{}
    for wname,column in [('WTPH2YR','wt_phlebotomy'),('WTMEC2YR','wt_mec')]:
        w=ext[column].to_numpy(float);w=np.where(np.isfinite(w)&(w>0),w,0.)
        checked('valid_survey_weights_'+wname,(w>0).sum()>30,'Nonpositive/missing weights excluded; no predictor use')
        for key,c in external.items():
            kk=key+'::'+wname;weighted[kk]=c;weightmap[kk]=w
    LOG.info('Bootstrap 1000: stratified PSU Rao-Wu replicates for survey estimates')
    wboot=survey_bootstrap(weighted,weightmap,ext,design,seed=303)
    for t in TARGETS:
        for s in SETS:
            key=t+'__'+s
            for scale,label in [('harm','FIA шкаласына үйлестірілген'),('original','URDACT түзетусіз')]:
                for wname in ['unweighted','WTPH2YR','WTMEC2YR']:
                    cache=external[key+'::'+scale]
                    if wname=='unweighted':w=np.ones(len(ext));boot=eboot[key+'::'+scale];method='1000 пациенттік bootstrap'
                    else:
                        kk=key+'::'+scale+'::'+wname;w=weightmap[kk];boot=wboot[kk];method='1000 страта-PSU Rao–Wu bootstrap'
                    point=cache.evaluate(w)
                    for j,m in enumerate(METRICS):
                        lo,hi=np.nanquantile(boot[:,j],[.025,.975])
                        sensitivity.append({'Мақсат':TARGET_KK[t],'Жиын':SET_KK[s],'Шкала':label,'Салмақ':'Салмақсыз' if wname=='unweighted' else wname,
                            'Адам саны (салмақ >0)':int((w>0).sum()),'Өлшем':METRICS[m],'Баға':point[m],
                            '95% ДИ төмен':float(lo),'95% ДИ жоғары':float(hi),'ДИ әдісі':method})
    thresholds=[]
    for r in ctx['models']:
        key=r['key'];t=r['target'];s=r['feature_set']
        for mode,cut in r['thresholds'].items():
            for label,y,p in [('Ішкі OOF: бекітілген жалпы шек',refs[key]['y'],refs[key]['p']),('Сыртқы тест: өзгеріссіз шек',ext[t].to_numpy(int),predictions[key])]:
                thresholds.append({'Мақсат':TARGET_KK[t],'Жиын':SET_KK[s],'Режим':MODE_KK[mode],'Бағалау':label,**clinical(y,p,cut)})
    shift_columns=list(dict.fromkeys(ctx['lock']['plans']['extended']['original']+list(TARGETS)+['target_a_orig_urdact','target_b_orig_urdact']))
    # Original-URDACT labels also exist in Stage-1 development data.
    shift=cohort_shift(dev,ext,shift_columns)
    source_names=dict(getattr(sys.modules['stage_03_ensembles_fe'],'FEATURE_KK',{}))
    source_names.update({TARGETS[0]:'A зертханалық белгісі',TARGETS[1]:'B: альбуминурия',
                         'target_a_orig_urdact':'A: URDACT түзетусіз','target_b_orig_urdact':'B: URDACT түзетусіз'})
    shift['Белгі']=shift['Белгі'].map(lambda c:source_names.get(c,c))
    subgroup=subgroup_metrics(ext,predictions)
    master=[{'Кезең':'1','Модуль':'Деректерді дайындау','Популяция':'NHANES / CKD-ROUTE','N':'8019 / '+str(len(ext))+' / 1138',
             'Нәтиже':'Когорталар бөлек; меткалар мен енгізу белгілері бекітілген','PR-AUC':np.nan,'ROC-AUC':np.nan,'Брайер':np.nan}]
    for t in TARGETS:
        for s in SETS:
            key=t+'__'+s;base=ctx['lock']['stage2_best'][key]
            master.append({'Кезең':'2','Модуль':TARGET_KK[t]+' / '+SET_KK[s],'Популяция':'NHANES 2017–2020','N':8019,
                'Нәтиже':base['model']+' (2-кезеңде таңдалған)','PR-AUC':base['pr_auc'],'ROC-AUC':base['roc_auc'],'Брайер':base['brier_score']})
            r=next(r for r in primary if r['target']==t and r['feature_set']==s)
            for stage,kind,pop,n in [('3','internal','NHANES 2017–2020 OOF',8019),('5','external','NHANES 2021–2023 уақыттық тест',len(ext))]:
                master.append({'Кезең':stage,'Модуль':TARGET_KK[t]+' / '+SET_KK[s],'Популяция':pop,'N':n,'Нәтиже':'Бекітілген бес рецепт',
                    'PR-AUC':r[kind]['ap']['point'],'ROC-AUC':r[kind]['auc']['point'],'Брайер':r[kind]['brier']['point']})
    st4=ctx['stage4_metrics']
    for contour in ['Толық бастапқы контур','Жеңілдетілген контур']:
        part=st4[(st4['Контур']==contour)&(st4['Модель']=='Таңдалған және калибрленген рәсім')]
        def get(metric):return float(part.loc[part['Өлшем']==metric,'Баға'].iloc[0])
        master.append({'Кезең':'4','Модуль':'Үдеу / '+contour,'Популяция':'CKD-ROUTE: 24 ай, IPCW','N':1138,'Нәтиже':'Бәсекелес өлім ескерілген ішкі OOF',
            'PR-AUC':get('PR-AUC (IPCW)'),'ROC-AUC':get('ROC-AUC (24 ай, IPCW)'),'Брайер':get('Брайер бағасы (IPCW)')})
    master=pd.DataFrame(master).sort_values('Кезең',kind='stable')
    return {'metrics':primary,'metric_table':pd.DataFrame(rows),'sensitivity':pd.DataFrame(sensitivity),'thresholds':pd.DataFrame(thresholds),
            'shift':shift,'subgroups':subgroup,'master':master}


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


def figures(root,ctx,ext,pred,results):
    mt=results['metric_table']
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,t in enumerate(TARGETS):
        for j,metric in enumerate(('ap','auc')):
            ax=axes[i,j]
            part=mt[(mt['Мақсат']==TARGET_KK[t])&(mt['Өлшем']==METRICS[metric])].set_index('Жиын').loc[[SET_KK[s] for s in SETS]]
            for offset,col,lo,hi,color,label in [(-.18,'Ішкі OOF','OOF ДИ төмен','OOF ДИ жоғары','#94a3b8','2017–2020: ішкі OOF'),
                    (.18,'Сыртқы тест','Сыртқы ДИ төмен','Сыртқы ДИ жоғары','#0d9488','2021–2023: сыртқы тест')]:
                val=part[col].to_numpy(float)
                err=np.maximum(np.vstack([val-part[lo].to_numpy(float),part[hi].to_numpy(float)-val]),0)
                ax.bar(np.arange(3)+offset,val,.36,yerr=err,capsize=3,label=label,color=color)
            ax.set_xticks(range(3),[SET_KK[s] for s in SETS]);ax.set(title=TARGET_KK[t],ylabel=METRICS[metric]);ax.legend(fontsize=8)
    save_figure(root,'fig_05_internal_vs_external_kk','Уақыт бойынша тасымалдану: ішкі және сыртқы тексеру',fig,mt)
    fig,axes=plt.subplots(2,2,figsize=(12,9));rows=[]
    for i,t in enumerate(TARGETS):
        y=ext[t].to_numpy(int)
        for s in SETS:
            p=pred[t+'__'+s];precision,recall,_=precision_recall_curve(y,p);fp,tp,_=roc_curve(y,p)
            axes[i,0].plot(recall,precision,label=SET_KK[s]);axes[i,1].plot(fp,tp,label=SET_KK[s])
            rows += [{'Мақсат':TARGET_KK[t],'Жиын':SET_KK[s],'Қисық':'PR','x':float(x),'y':float(v)} for x,v in zip(recall,precision)]
            rows += [{'Мақсат':TARGET_KK[t],'Жиын':SET_KK[s],'Қисық':'ROC','x':float(x),'y':float(v)} for x,v in zip(fp,tp)]
        axes[i,0].axhline(y.mean(),ls='--',color='gray',label='Белгінің үлесі');axes[i,1].plot([0,1],[0,1],'--',color='gray',label='Кездейсоқ таңдау')
        axes[i,0].set(xlabel='Сезімталдық',ylabel='Оң болжам құндылығы',title=TARGET_KK[t]);axes[i,1].set(xlabel='Жалған оң нәтижелер үлесі',ylabel='Сезімталдық',title=TARGET_KK[t])
        for a in axes[i]:a.legend(fontsize=8)
    save_figure(root,'fig_05_external_pr_roc_kk','NHANES 2021–2023: сыртқы ажырату қабілеті',fig,pd.DataFrame(rows))
    fig,axes=plt.subplots(1,2,figsize=(12,5));rows=[]
    for i,t in enumerate(TARGETS):
        y=ext[t].to_numpy(int)
        for s in SETS:
            p=pred[t+'__'+s];bins=np.minimum((np.clip(p,EPS,1-EPS)*10).astype(int),9);xs=[];ys=[]
            for b in range(10):
                mask=bins==b
                if not mask.any():continue
                x,v=float(p[mask].mean()),float(y[mask].mean());xs.append(x);ys.append(v)
                rows.append({'Мақсат':TARGET_KK[t],'Жиын':SET_KK[s],'Болжанған ықтималдық':x,'Белгінің нақты үлесі':v,'Адам саны':int(mask.sum())})
            axes[i].plot(xs,ys,'o-',label=SET_KK[s])
        axes[i].plot([0,1],[0,1],'--',color='gray',label='Мінсіз калибрлеу')
        axes[i].set(title=TARGET_KK[t],xlabel='Болжанған ықтималдық',ylabel='Зертханалық белгі үлесі');axes[i].legend(fontsize=8)
    save_figure(root,'fig_05_external_calibration_kk','Сыртқы калибрлеу: модельдер қайта бапталмады',fig,pd.DataFrame(rows))
    fig,axes=plt.subplots(1,2,figsize=(13,5));rows=[]
    for i,t in enumerate(TARGETS):
        y=ext[t].to_numpy(int);n=len(y)
        grid=np.linspace(.01,.5,100)  # Prespecified display grid; never choose its maximum.
        for s in SETS:
            p=pred[t+'__'+s];values=[]
            for threshold in grid:
                selected=p>=threshold;tp=np.sum(selected&(y==1));fp=np.sum(selected&(y==0))
                nb=float(tp/n-fp/n*threshold/(1-threshold));values.append(nb)
                rows.append({'Мақсат':TARGET_KK[t],'Стратегия':SET_KK[s],'Шек':float(threshold),'Таза пайда':nb})
            axes[i].plot(grid,values,label=SET_KK[s])
        everyone=y.mean()-(1-y.mean())*grid/(1-grid)
        axes[i].plot(grid,everyone,'--',color='gray',label='Барлығын тексеру');axes[i].axhline(0,color='black',ls=':',label='Ешкімді жібермеу')
        for threshold,nb in zip(grid,everyone):
            rows.append({'Мақсат':TARGET_KK[t],'Стратегия':'Барлығын тексеру','Шек':float(threshold),'Таза пайда':float(nb)})
            rows.append({'Мақсат':TARGET_KK[t],'Стратегия':'Ешкімді жібермеу','Шек':float(threshold),'Таза пайда':0.})
        axes[i].set(title=TARGET_KK[t],xlabel='Тексеруге жіберу шегі',ylabel='Таза пайда (бір адамға)');axes[i].legend(fontsize=8)
    save_figure(root,'fig_05_decision_curve_external_kk','Сыртқы шешім қисығы: пайда–зиян арақатынасының сценарийі',fig,pd.DataFrame(rows))
    sub=results['subgroups'];fig,axes=plt.subplots(1,2,figsize=(15,9))
    for i,t in enumerate(TARGETS):
        a=sub[(sub['Мақсат']==TARGET_KK[t])&(sub['Өлшем']=='PR-AUC')]
        b=sub[(sub['Мақсат']==TARGET_KK[t])&(sub['Өлшем']=='ROC-AUC')]
        for part,offset,label,marker in [(a,-.12,'PR-AUC','o'),(b,.12,'ROC-AUC','s')]:
            x=part['Баға'].to_numpy(float);lo=part['95% ДИ төмен'].to_numpy(float);hi=part['95% ДИ жоғары'].to_numpy(float)
            yy=np.arange(len(part))+offset;valid=np.isfinite(lo)&np.isfinite(hi)
            line=axes[i].scatter(x,yy,label=label,marker=marker)
            axes[i].errorbar(x[valid],yy[valid],xerr=np.maximum(np.vstack([x[valid]-lo[valid],hi[valid]-x[valid]]),0),fmt='none',capsize=3,color=line.get_facecolors()[0])
        axes[i].set_yticks(range(len(a)),a['Топ']);axes[i].invert_yaxis();axes[i].set(title=TARGET_KK[t],xlabel='Метрика және 95% сенім аралығы');axes[i].legend()
    save_figure(root,'fig_05_external_subgroups_kk','Кеңейтілген контур: сыртқы клиникалық топтар',fig,sub)
    fig,ax=plt.subplots(figsize=(14,8));ax.set_axis_off();ax.set_xlim(0,1);ax.set_ylim(0,1)
    def box(x,y,w,h,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015',facecolor=color,edgecolor='#334155',linewidth=1.2))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11,linespacing=1.6)
    box(.3,.87,.4,.09,'Suzgi AI / NephroPredict','#e2e8f0')
    box(.03,.37,.43,.40,'Скрининг модулі\nNHANES 2017–2020: n=8019\nНегізгі / ЖҚА / Кеңейтілген\nA: eGFR <60 және/немесе ACR ≥30\nB: ACR ≥30\nБес калибрленген рецепттің орташа болжамы','#dbeafe')
    box(.54,.37,.43,.40,'Үдеуді болжау модулі\nCKD-ROUTE: n=1138\nТек бастапқы клиникалық көрсеткіштер\n24 айлық үдеу ықтималдығы\nЦензура және бәсекелес өлім ескерілген\nІшкі OOF: толық / жеңіл контур','#ccfbf1')
    ax.annotate('',xy=(.245,.78),xytext=(.40,.87),arrowprops={'arrowstyle':'->','lw':1.5})
    ax.annotate('',xy=(.755,.78),xytext=(.60,.87),arrowprops={'arrowstyle':'->','lw':1.5})
    metrics=results['master']
    r=metrics[metrics['Кезең']=='5'];st4=metrics[metrics['Кезең']=='4']
    extlines=[f"{TARGET_KK[t][0]} / Кеңейтілген: ROC-AUC = "+f"{next(z['external']['auc']['point'] for z in results['metrics'] if z['target']==t and z['feature_set']=='extended'):.3f}" for t in TARGETS]
    box(.03,.10,.43,.18,'Уақыттық сыртқы тест: 2021–2023\nn='+str(len(ext))+'; қайта оқыту жоқ\n'+'\n'.join(extlines),'#eff6ff')
    vals=st4['ROC-AUC'].to_numpy(float)
    box(.54,.10,.43,.18,'Ішкі тексеру: 24 ай, IPCW\nТолық ROC-AUC = '+f'{vals[0]:.3f}'+'\nЖеңіл ROC-AUC = '+f'{vals[1]:.3f}'+'\nСыртқы клиникалық тексеру қажет','#f0fdfa')
    ax.annotate('',xy=(.245,.29),xytext=(.245,.37),arrowprops={'arrowstyle':'->','lw':1.5})
    ax.annotate('',xy=(.755,.29),xytext=(.755,.37),arrowprops={'arrowstyle':'->','lw':1.5})
    ax.text(.5,.025,'Екі бөлек популяция; модульдер бірге клиникалық маршрут ретінде тексерілмеген.',ha='center',fontsize=10)
    save_figure(root,'fig_05_suzgi_ai_full_architecture_kk','Suzgi AI: екі зерттеу модулі және олардың тексеруі',fig,metrics)


def report_text(ctx,ext,results,ledger):
    s='# 5-кезең: уақыттық сыртқы тексеру және жобаның қорытындысы\n\n'
    s+='Даму когорты: NHANES 2017–2020, n=8019. Сыртқы когорта: NHANES 2021–2023, n='+str(len(ext))+'. '
    s+='Бұл кейінгі кезеңдегі уақыттық тексеру; Қазақстандағы клиникалық сыртқы тексеру емес. CKD-ROUTE — бөлек жапон клиникалық когорты.\n\n'
    s+='## Бір рет ашу және бекітілген модельдер\n\n'
    s+='Сыртқы файлға дейін алты модельдің 30 рецептіндегі OOF болжамдары мен бес метрикасы мұрағаттағы 3-кезең нәтижесімен абсолютті 1e−6 шегінде салыстырылды. '
    s+='Дайын joblib болса, бастапқы SHA-256 тексерілді. Жоқ болса, жеңімпаз атауы, blending салмағы, stacking C және калибрлеу әдісі мұрағаттан алынып, '
    s+='компоненттер тек 2017–2020 дерегінде қалпына келтірілді. Оңтайландыру, модельді қайта таңдау немесе жаңа шек есептеу орындалған жоқ. '
    s+='Сыртқы ықтималдық — бес калибрленген рецепт ықтималдығының арифметикалық орташа мәні.\n\n'
    s+='stage_03_locked.json ішіндегі stage2_best — 2-кезең базалық модельдері; ол 3-кезеңнің финал OOF эталоны емес. '
    s+='Финал эталон — хешпен бекітілген oof_*.csv/final. table_03_thresholds_kk.csv сандық шек бағанын қамтымайды; '
    s+='деплойменттің нақты жалпы шектері model_manifest.json және FrozenModel.thresholds ішінде сақталған. '
    s+='fold_decisions.json ішіндегі ішкі фолд шектері бөлек және бес рецепттің орташа болжамына арналған жалпы шекпен алмастырылмайды.\n\n'
    s+='Кіруді тіркеу уақыты (UTC): '+str(ledger['opened_utc'])+'. '
    s+='Ашылған соң fit/partial_fit/fit_transform бұғатталды. Шектер мен модель файлдарының хештері өзгермегені тексерілді. '
    s+='Қайта іске қосу аяқталған бағалауды қайта өткізбейді; техникалық жалғастыру тек бекітілген кештен орындалады.\n\n'
    if ledger.get('reporting_revisions'):
        s+='Есепті техникалық түзету журналы (болжамдар өзгермеген):\n'
        for revision in ledger['reporting_revisions']:
            s+='- '+revision['utc']+': '+revision['reason']+'\n'
        s+='\n'
    s+='## Файлдар, белгілер және әдіс ауысуы\n\n'
    s+='Сыртқы prepared CSV-дің тарихи SHA-256 мәні 1-кезең мұрағатында жоқ. Бірінші рұқсат етілген оқуда оның SHA-256 мәні тіркелді. '
    s+='Барлық он бастапқы XPT-дің бұрын сақталған SHA-256 мәндері тексерілді; когорта ID-лары, енгізу көрсеткіштері, меткалар, диагноз индикаторлары және салмақтар '
    s+='қозғалмайтын 1-кезең ережелерімен қайта есептеліп CSV-мен салыстырылды. Даму және сыртқы SEQN қиылысы нөлге тең.\n\n'
    s+='Негізгі меткалар: A — eGFR <60 және/немесе ACR ≥30 мг/г; B — ACR ≥30 мг/г. '
    s+='2021–2023 альбумині үшін бекітілген кері Deming: old = −1.643 + 1.189 × new. '
    s+='LLOD/теріс мәндер 1-кезеңдегі 0.3/√2 ережесімен өңделіп, ACR екі таңбаға дөңгелектенді. '
    s+='URDACT түзетусіз шкаласы тек алдын ала берілген сезімталдық талдауы; жақсырақ көрінген нұсқа негізгі талдауға айналдырылмайды. '
    s+='Модель енгізулерінде креатинин, eGFR, ACR, зәр альбумині/креатинині және BUN жоқ.\n\n'
    s+='pulse_pressure, NLR, PLR, SII және TyG формулалары 3-кезең кодынан өзгеріссіз қолданылады. '
    s+='Импутация/масштабтау параметрлері тиісті даму train-фолдтарынан сақталған. 2021–2023 CBC_L файлынан тек абсолютті лейкоформула қосылды. '
    s+='TyG үшін глюкоза мен триглицеридтердің мг/дл мәндері 1-кезеңдегі 0.05551 және 0.01129 коэффициенттерінің кері түрімен алынады. '
    s+='Ашқарын статусы расталмағандықтан TyG клиникалық инсулинрезистенттік диагнозы емес.\n\n'
    s+='## Сыртқы нәтижелер\n\n| Мақсат | Контур | PR-AUC (95% ДИ) | ROC-AUC (95% ДИ) | Брайер |\n|---|---|---|---|---:|\n'
    for r in results['metrics']:
        ap,auc,br=r['external']['ap'],r['external']['auc'],r['external']['brier']
        s+=f"| {TARGET_KK[r['target']]} | {SET_KK[r['feature_set']]} | {ap['point']:.4f} [{ap['ci'][0]:.4f}; {ap['ci'][1]:.4f}] | {auc['point']:.4f} [{auc['ci'][0]:.4f}; {auc['ci'][1]:.4f}] | {br['point']:.4f} |\n"
    s+='\n## Белгісіздік, салмақтар және тасымалдану\n\n'
    s+='Негізгі ДИ: 1000 пациенттік bootstrap. Бір когортадағы контурлар мен екі метка шкаласына бірдей қайталау салмақтары қолданылады. '
    s+='Ішкі–сыртқы айырма ДИ екі бөлек когортаның тәуелсіз bootstrap үлгілерінен есептеледі; бір пациентті кезеңдер арасында жұптау жоқ. '
    s+='Модельдер bootstrap кезінде қайта оқытылмайды, сондықтан ДИ бекітілген модельге шартты. Даму OOF-інде 2-кезеңнің бұрынғы жаһандық гиперпараметр таңдауының ығысуы бар.\n\n'
    s+='Ішкі ДИ бұл қорытындыда ортақ қайта іріктеулермен есептелген; 3-кезеңнің бастапқы ДИ-інен шағын Monte Carlo айырмасы болуы мүмкін.\n\n'
    s+='Қан талдаулары бар когорта үшін CDC ұсынған WTPH2YR негізгі салмақталған сезімталдық нұсқасы; WTMEC2YR бөлек салыстыру. '
    s+='Нөл/жоқ салмаққа жаңа салмақ болжанбайды. Салмақталған ДИ — толық DEMO дизайнындағы страта ішінде PSU саны−1 кластерін іріктейтін '
    s+='1000 Rao–Wu қайта масштабталған bootstrap. Жай пациенттік bootstrap күрделі NHANES дизайнының есебі деп аталмайды. '
    s+='Бұл белгіге тәуелді зерттеу доменінің бағасы; АҚШ не Қазақстан бойынша клиникалық енгізуді өздігінен дәлелдемейді.\n\n'
    s+='PR-AUC белгі жиілігіне тәуелді. Кезеңдер айырмасына құрам, әдіс ауысуы, іріктеу және калибрлеу өзгерісі ықпал етуі мүмкін. '
    s+='Ішкі OOF әр адамға бір сыртқы фолд рецептімен, ал сыртқы тест бес рецепттің орташа мәнімен есептеледі; айырмаға агрегация тәсілі де әсер етуі мүмкін. '
    s+='Сыртқы нәтиже нашар болса да, модель, салмақ, калибрлеу немесе шек осы деректе өзгертілмейді.\n\n'
    s+='## Жұмыс шектері және клиникалық мағына\n\n'
    s+='Se≥0.85, Top-10/20, Youden және F1 — 2017–2020-де бекітілген сандық шектер. Сыртқы сезімталдықтың 0.85-ке немесе '
    s+='нақты жіберу үлесінің 10/20%-ға жетуі кепілденбейді; бұл өлшенетін нәтиже. Сыртқы top-k қайта ранжирлеуі орындалмайды. '
    s+='TN/(TN+FP) — белгісі жоқтардағы қысқару, ал (TN+FN)/N — жалпы қысқару. Соңғысына өткізіп алған оң белгілер де кіреді; '
    s+='FN мен сезімталдық міндетті түрде бірге көрсетіледі. Бұл шығынсыз үнем не ақша үнемінің дәлелі емес.\n\n'
    s+='DCA Net Benefit = TP/N − FP/N × p_t/(1−p_t), алдын ала бекітілген 0.01–0.50 торында. Ең жақсы сыртқы шек таңдалмайды. '
    s+='Бұл қосымша тексерудің пайда–зиян арақатынасына қатысты сценарий; клиникалық нәтиженің немесе қаржылық тиімділіктің дәлелі емес. '
    s+='Модель төмен қауіп көрсетсе де, клиникалық көрсетілім бойынша қажет тексеру тоқтатылмайды. Нақты қазақстандық бағаларға негізделген экономика бұл скриптте есептелмеген.\n\n'
    s+='Белгілі диабет/гипертония индикаторлары өзіндік есепке сүйенеді; 1-кезеңдегі жоқ жауапты 0-ге айналдыру ережесі сақталған. '
    s+='Екі диагнозы көрсетілмеген топты расталған симптомсыз немесе аурусыз топ деп атауға болмайды. eGFR≥60 — сақталған фильтрация; '
    s+='ол барлық адамда креатинин қалыпты немесе бүйрек зақымы жоқ дегенді білдірмейді. NHANES бір реттік белгісі созылмалы ХБП диагнозын растамайды.\n\n'
    s+='## Жобаның екі модулі\n\n'
    s+='1–3/5 кезеңдер — NHANES скринингі. 4-кезең — CKD-ROUTE бастапқы көрсеткіштерімен 24 айлық үдеу қаупі. '
    s+='Бұл екі бөлек популяция мен екі бөлек нысана. Скринингтен клиникалық прогрессияға дейінгі толық маршрут бірге тексерілген жоқ. '
    s+='Шетелдік деректердегі нәтиже Қазақстанда қолдану дәлдігін растамайды; жергілікті тексеру және енгізу әсері бөлек зерттеу болып қалады.\n\n'
    s+='Дерек әдістері: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/ALB_CR_L.htm ; '
    s+='https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/CBC_L.htm\n'
    return s


def package(root,source):
    out=root/'outputs/stage_05';files=[]
    for folder in [out,root/'tables_kk',root/'figures_kk',root/'reports',root/'configs',root/'logs']:
        if folder.exists():files += [p for p in folder.rglob('*') if p.is_file() and 'cache' not in p.parts and
            (folder==out or '05' in p.name) and p.name!='checksums.csv' and not p.name.startswith('.') and p.suffix!='.joblib']
    files += [p for p in [root/'stage_status.json',root/'README_STAGE_05_RU.md',root/'README_START_HERE_RU.md',root/'run_stage_05.bat',source] if p.is_file()]
    files=sorted(set(files))
    def arc(p):return p.relative_to(root).as_posix() if p.is_relative_to(root) else 'src/'+p.name
    manifest=out/'checksums.csv'
    pd.DataFrame([{'Файл':arc(p),'Байт':p.stat().st_size,'SHA-256':sha(p)} for p in files]).to_csv(manifest,index=False,encoding='utf-8-sig')
    dest=root/'feedback/TO_SEND_STAGE_05.zip';dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files+[manifest]:z.write(p,arc(p))
    verify_archive(dest)
    return dest


def verify_archive(path,require_pass=False):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise RuntimeError('Повреждён итоговый ZIP')
        if require_pass:
            status=json.loads(z.read('stage_status.json'))
            if status.get('status')!='PASS' or status.get('external_test')!='OPENED_AND_EVALUATED_ONCE':
                raise RuntimeError('Архив ещё не содержит завершённую внешнюю оценку')
        m=pd.read_csv(z.open('outputs/stage_05/checksums.csv'))
        for _,r in m.iterrows():
            if bsha(z.read(r['Файл']))!=r['SHA-256']:raise RuntimeError('Несовпадение SHA-256 в ZIP: '+r['Файл'])


def acquire_run_lock(out):
    path=out/'.execution.lock';f=path.open('a+b')
    if path.stat().st_size==0:f.write(b'0');f.flush()
    f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close();raise RuntimeError('Этап 5 уже выполняется другим процессом')
    return f


def load_sealed_context(out,ledger):
    path=out/'cache/development_sealed.joblib'
    checked('sealed_development_context',path.is_file() and sha(path)==ledger['context_sha256'],'Immutable pre-opening context')
    ctx=joblib.load(path)
    checked('sealed_contract',jsonhash(ctx['contract'])==ledger['contract_sha256'],'Same model/threshold/data contract')
    s3=import_stage3(ctx['stage3_source'],out/'cache/source')
    for r in ctx['models']:checked('sealed_model_'+r['key'],sha(out/r['path'])==r['sha256'],'No model-file changes')
    return ctx,s3


def main():
    global OPENED
    parser=argparse.ArgumentParser(description='Suzgi AI: one-time external validation of frozen Stage-3 recipes')
    source=Path(__file__).resolve()
    parser.add_argument('--root',type=Path,default=source.parent.parent if source.parent.name=='src' else source.parent)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--check-only',action='store_true',help='Verify models/development data; leave external cohort CLOSED')
    parser.add_argument('--reporting-revision-reason',type=str,help='Document a technical report correction using already sealed predictions only')
    args=parser.parse_args();root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    out=root/'outputs/stage_05'
    for p in [out,out/'cache',root/'configs',root/'reports',root/'logs']:p.mkdir(parents=True,exist_ok=True)
    try:run_lock=acquire_run_lock(out)
    except RuntimeError as exc:print(str(exc));return 2
    ledger_path=out/'external_open_once.json'
    ledger=json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.exists() else None
    if ledger and ledger.get('phase')=='EVALUATED' and args.reporting_revision_reason:
        ledger['phase']='PREDICTIONS_SEALED';write_json(ledger_path,ledger)
    if ledger and ledger.get('phase')=='EVALUATED':
        try:
            verify_archive(root/'feedback/TO_SEND_STAGE_05.zip',require_pass=True)
            print('PASS: внешняя оценка уже выполнена один раз. Архив проверен; исходный тест повторно не открывался.')
            run_lock.close()
            return 0
        except Exception as exc:
            # A crash during final archive publication must not require a new test read.
            ledger['phase']='PREDICTIONS_SEALED';ledger['publication_resume_reason']=str(exc)
            write_json(ledger_path,ledger)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',handlers=[
        logging.FileHandler(root/'logs/stage_05_latest.log',mode='a',encoding='utf-8'),logging.StreamHandler(sys.stdout)])
    started=time.perf_counter();fresh=ledger is None
    status={'stage':5,'version':VERSION,'status':'RUNNING','external_test':'CLOSED' if fresh else 'OPENED_RESUMING_SEALED_CACHE','started_utc':stamp()}
    if (root/'stage_status.json').is_file() and not (out/'previous_stage_status.json').exists():shutil.copy2(root/'stage_status.json',out/'previous_stage_status.json')
    write_json(root/'stage_status.json',status)
    try:
        checked('resources',args.workers in (1,2) and args.jobs>=1,'workers 1/2, jobs >=1')
        fp=font_manager.findfont('DejaVu Sans',fallback_to_default=False)
        checked('kazakh_font',all(ord(c) in FT2Font(fp).get_charmap() for c in 'ӘҒҚҢӨҰҮҺІәғқңөұүһі'),fp)
        plt.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':False,'font.size':10})
        versions={k:importlib.metadata.version('scikit-learn' if k=='sklearn' else k) for k in ['numpy','pandas','scipy','sklearn','catboost','xgboost','lightgbm','matplotlib','openpyxl','joblib']}
        if fresh:
            checked('no_premature_reporting_revision',not args.reporting_revision_reason,'Reporting revisions require already sealed external predictions')
            art=Artifacts(root)
            protocol=art.json(1,'outputs/stage_01/protocol_locked.json');old1=art.json(1,'stage_status.json')
            lock=art.json(3,'configs/stage_03_locked.json');old3=art.json(3,'outputs/stage_03/stage_status.json')
            old4=art.json(4,'outputs/stage_04/stage_status.json')
            checked('historical_statuses',old1['status']=='completed' and old3['status']==old4['status']=='PASS'
                and lock['external_test']==old3['external_test']==old4['external_test']=='CLOSED','Stages 1/3/4 audited; test previously closed')
            raw_manifest=art.json(1,'outputs/stage_01/raw_files_manifest.json')
            preflight_external_files(root,raw_manifest)
            stage3_source=art.bytes(3,'src/stage_03_ensembles_fe.py')
            s3=import_stage3(stage3_source,out/'cache/source')
            dev=verified_development(root,lock)
            forbidden=set(protocol['forbidden_screening_predictors'])|set(TARGETS)|{'cv_fold','cycle','egfr_ge_60','wt_mec','wt_phlebotomy','known_diabetes_selfrep','known_htn_selfrep'}
            for name,plan in lock['plans'].items():checked('feature_allowlist_'+name,not set(plan['inputs'])&forbidden,plan['inputs'])
            entries,models,refs=verify_models(root,out,art,s3,lock,dev,args.jobs,args.workers)
            ci=art.csv(3,'tables_kk/table_03_bootstrap_ci_kk.csv')
            for t in TARGETS:
                for fset in SETS:
                    part=ci[(ci['Мақсат']==s3.TARGET_KK[t])&(ci['Жиын']==s3.SET_KK[fset])]
                    for m in METRICS:
                        value=float(part.loc[part['Өлшем']==s3.METRIC_KK[m],'Баға'].iloc[0])
                        checked('historical_metric_'+t+'__'+fset+'__'+m,abs(value-refs[t+'__'+fset]['metric'][m])<=1e-6,'OOF CSV matches historical metric table')
            stage4_metrics=art.csv(4,'tables_kk/table_04_model_comparison_kk.csv')
            contract={'version':VERSION,'anchors':ANCHORS,'models':entries,'stage3_source_sha':bsha(stage3_source),
                'development_sha':input_record(lock,'nhanes_2017_2020_prepared.csv')['sha256'],'n_development':8019,'expected_n_external':5509,
                'external_path':'data/processed/nhanes_2021_2023_prepared.csv','historical_external_csv_sha256':None,
                'harmonization':protocol['protocol']['urine_albumin_harmonization'],'dca_thresholds':{'min':.01,'max':.5,'count':100},
                'sensitivity_scales':['harmonized_FIA','unadjusted_URDACT'],'sensitivity_weights':['unweighted','WTPH2YR','WTMEC2YR'],
                'patient_bootstrap':1000,'survey_bootstrap':'1000 Rao-Wu stratified PSU resamples','versions':versions,'source_stage5_sha256':sha(source)}
            ctx={'contract':contract,'models':entries,'stage3_source':stage3_source,'dev':dev,'references':refs,'lock':lock,'protocol':protocol,
                'raw_manifest':raw_manifest,'stage4_metrics':stage4_metrics,'pre_open_checks':dict(CHECKS)}
            write_json(root/'configs/stage_05_locked.json',contract)
            context_path=out/'cache/development_sealed.joblib';joblib.dump(ctx,context_path,compress=1)
            if args.check_only:
                status.update(status='PREFLIGHT_PASS',external_test='CLOSED',checks=CHECKS,versions=versions)
                write_json(root/'stage_status.json',status);write_json(out/'preflight_status.json',status)
                print('PREFLIGHT_PASS: 6 models verified; NHANES 2021–2023 remains CLOSED. Run without --check-only to evaluate once.')
                return 0
            ledger={'phase':'OPENING','run_id':str(uuid.uuid4()),'opened_utc':stamp(),'models_verified':6,'evaluations':0,
                'contract_sha256':jsonhash(contract),'context_sha256':sha(context_path),'source_stage5_sha256':sha(source)}
            # Exclusive persistent marker commits the one-time access before any test bytes are read.
            with ledger_path.open('x',encoding='utf-8') as f:json.dump(ledger,f,ensure_ascii=False,indent=2)
            LOG.info('Development identity PASS. Opening external cohort ONCE; all fitting is now disabled.')
            OPENED=True;ban_fitting(s3)
            ext,design=open_external_once(root,protocol,raw_manifest,dev.SEQN,ledger,ledger_path)
            inputs=out/'cache/external_input_sealed.joblib';temp=inputs.with_suffix('.tmp')
            joblib.dump({'external':ext,'design':design},temp,compress=1);temp.replace(inputs)
            ledger.update(phase='INPUTS_SEALED',input_sha256=sha(inputs));write_json(ledger_path,ledger)
        else:
            if args.check_only:raise RuntimeError('Внешний тест уже был открыт; --check-only не восстанавливает закрытый статус')
            if ledger['phase']=='OPENING':
                raise RuntimeError('Предыдущий запуск прерван после разрешения открытия, до полного снимка. Автоматическое повторное чтение исходного теста запрещено. Нужна документированная техническая проверка; маркер не удалять.')
            checked('resume_phase',ledger['phase'] in ('INPUTS_SEALED','PREDICTIONS_SEALED'),'Resume immutable caches only')
            old_code=ledger.get('current_reporting_source_sha256',ledger['source_stage5_sha256'])
            if sha(source)!=old_code or args.reporting_revision_reason:
                checked('documented_reporting_revision',ledger['phase']=='PREDICTIONS_SEALED' and bool(args.reporting_revision_reason and args.reporting_revision_reason.strip()),
                    'Changed code may only regenerate reports from sealed predictions, with --reporting-revision-reason; no raw reads or new fitting')
                ledger.setdefault('reporting_revisions',[]).append({'utc':stamp(),'old_code_sha256':old_code,'new_code_sha256':sha(source),'reason':args.reporting_revision_reason.strip()})
                ledger['current_reporting_source_sha256']=sha(source);write_json(ledger_path,ledger)
            ctx,s3=load_sealed_context(out,ledger)
            CHECKS.update(ctx['pre_open_checks'])
            OPENED=True;ban_fitting(s3)
            inputs=out/'cache/external_input_sealed.joblib'
            checked('sealed_external_input',inputs.is_file() and sha(inputs)==ledger['input_sha256'],'No reread of original external cohort')
            data=joblib.load(inputs);ext,design=data['external'],data['design'];dev=ctx['dev']
            models=None
        if ledger['phase']=='INPUTS_SEALED':
            if models is None:models={r['key']:joblib.load(out/r['path']) for r in ctx['models']}
            predictions={};fold_predictions={}
            for r in ctx['models']:
                key=r['key'];plan=ctx['lock']['plans'][r['feature_set']]
                x=ext[plan['inputs']]
                foldp=[f.predict_proba(x)[:,1] for f in models[key].folds]
                p=np.mean(foldp,axis=0)
                checked('external_predictions_'+key,len(p)==len(ext) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Mean of five frozen calibrated predictions')
                predictions[key]=p
                for j,v in enumerate(foldp):fold_predictions[key+'__fold'+str(j)]=v
            cols=['SEQN',*TARGETS,'target_a_orig_urdact','target_b_orig_urdact','egfr_ge_60','age_years','sex_female',
                  'known_diabetes_selfrep','known_htn_selfrep','wt_phlebotomy','wt_mec','sdmvstra','sdmvpsu']
            table=ext[cols].copy()
            for key,p in predictions.items():table[key]=p
            for key,p in fold_predictions.items():table[key]=p
            predpath=out/'external_predictions_2021_2023.csv';temp=predpath.with_suffix('.tmp')
            table.to_csv(temp,index=False,encoding='utf-8-sig',float_format='%.17g');temp.replace(predpath)
            ledger.update(phase='PREDICTIONS_SEALED',prediction_sha256=sha(predpath),predictions_sealed_utc=stamp())
            write_json(ledger_path,ledger)
        else:
            predpath=out/'external_predictions_2021_2023.csv'
            checked('sealed_predictions',predpath.is_file() and sha(predpath)==ledger['prediction_sha256'],'Exactly the first frozen predictions')
            frame=pd.read_csv(predpath,float_precision='round_trip')
            checked('prediction_ids',np.array_equal(frame.SEQN,ext.SEQN),'Sealed row order')
            predictions={t+'__'+s:frame[t+'__'+s].to_numpy(float) for t in TARGETS for s in SETS}
        memory_sha={k:bsha(np.asarray(p,dtype=np.float64).tobytes()) for k,p in predictions.items()}
        with threadpool_limits(limits=1):results=analysis(ctx,ext,design,predictions)
        write_json(out/'external_metrics.json',{'evaluation':'One temporal evaluation; no external fitting','n_external':len(ext),'metrics':results['metrics'],
            'scales':['harmonized_FIA_primary','URDACT_sensitivity'],'uncertainty':'1000 patient bootstrap; survey sensitivity uses 1000 stratified PSU resamples'})
        bundles=[('table_05_external_cohort_shift_kk','Когорта құрамы мен көрсеткіштерінің уақыттық өзгерісі','shift'),
            ('table_05_external_metrics_kk','Уақыттық сыртқы тексеру: метрикалар және 95% ДИ','metric_table'),
            ('table_05_sensitivity_harmonization_weights_kk','Әдіс шкаласы мен таңдама салмақтарына сезімталдық','sensitivity'),
            ('table_05_frozen_thresholds_transfer_kk','Өзгеріссіз шектердің сыртқы тасымалдануы','thresholds'),
            ('table_05_external_subgroups_kk','Сыртқы клиникалық топтардағы тұрақтылық','subgroups'),
            ('table_05_master_project_summary_kk','Suzgi AI жобасының бес кезеңдік қорытындысы','master')]
        for name,title,key in bundles:save_table(root,name,title,results[key])
        figures(root,ctx,ext,predictions,results)
        save_table(root,'table_05_catalog_kk','5-кезең кестелері мен суреттері',pd.DataFrame(CATALOG))
        (root/'reports/stage_05_report_kk.md').write_text(report_text(ctx,ext,results,ledger),encoding='utf-8')
        guide='''# Этап 5 — однократная внешняя проверка\n\nРаспакуйте код в D:\\ga_suzgi. Запуск PowerShell: .\\run_stage_05.bat\nСначала можно проверить готовность без открытия теста: .\\run_stage_05.bat --check-only\nНужны исходные артефакты этапов 1/3/4, CSV разработки, splits, P_CBC.xpt, внешний prepared CSV и 10 внешних XPT Этапа 1.\nПри наличии models/stage_03/frozen_*.joblib они загружаются с проверкой SHA-256.\nПри отсутствии модели восстанавливаются только по frozen-рецептам на 2017–2020; несоответствие OOF >1e-6 останавливает процесс до открытия теста.\nЕсли восстановление не проходит, используйте исходные joblib/окружение Этапа 3. Допуск автоматически не ослабляется.\nПороговые числа — из model_manifest.json; таблица table_03_thresholds содержит только метрики.\nОднократное открытие: outputs/stage_05/external_open_once.json. Не удаляйте этот файл и не создавайте новый root для повторного теста.\nПовторный завершённый запуск проверяет готовый ZIP, не открывая исходный тест.\nТехническое продолжение возможно из INPUTS_SEALED/PREDICTIONS_SEALED, без обучения и чтения исходного внешнего набора.\nOPENING без готового снимка блокирует автоматическое повторное чтение; ошибка сохраняется в диагностическом архиве.\nУспех: stage_status.json — PASS, external_test=OPENED_AND_EVALUATED_ONCE.\nИтог: feedback/TO_SEND_STAGE_05.zip; отчёт reports/stage_05_report_kk.md.\nКеш содержит копии моделей и снимки для воспроизводимости; он не включается в компактный feedback. Сохраните его локально.\nЛог: logs/stage_05_latest.log. Экономия нагрузки не означает отсутствие FN или доказанный финансовый эффект.\n5–12 минут — целевой бюджет; фактическое время зависит от наличия моделей и записывается в статусе.\n'''
        (root/'README_STAGE_05_RU.md').write_text(guide,encoding='utf-8')
        readme=root/'README_START_HERE_RU.md';old=readme.read_text(encoding='utf-8-sig') if readme.exists() else '# Suzgi AI\n'
        marker='\n\n## Этап 5: внешняя проверка\n'
        readme.write_text(old.split(marker)[0]+marker+'Запуск run_stage_05.bat. См. README_STAGE_05_RU.md.\n',encoding='utf-8')
        checked('model_files_unchanged',all(sha(out/r['path'])==r['sha256'] for r in ctx['models']),'No training or model-file changes after opening')
        checked('zero_post_open_fit_calls',FIT_ATTEMPTS==0,'No attempted training, recalibration or fit_transform')
        checked('frozen_contract_unchanged',jsonhash(ctx['contract'])==ledger['contract_sha256'],'Model/threshold contract unchanged')
        checked('prediction_values_unchanged',all(bsha(np.asarray(p,dtype=np.float64).tobytes())==memory_sha[k] for k,p in predictions.items()),'Analyses did not mutate predictions')
        checked('thresholds_unchanged',ctx['contract']['models']==ctx['models'],'Frozen numerical cutoffs only')
        checked('prediction_file_unchanged',sha(out/'external_predictions_2021_2023.csv')==ledger['prediction_sha256'],'All analyses used the first immutable predictions')
        fig_names=['internal_vs_external','external_pr_roc','external_calibration','decision_curve_external','external_subgroups','suzgi_ai_full_architecture']
        checked('six_figures_four_formats',all((root/f'figures_kk/fig_05_{n}_kk{suffix}').is_file() for n in fig_names for suffix in ['.png','.svg','_data.csv','_data.xlsx']),'6 figures, 300 dpi PNG + SVG + source CSV/XLSX')
        from PIL import Image
        for name in fig_names:
            with Image.open(root/f'figures_kk/fig_05_{name}_kk.png') as im:im.verify()
        checked('seven_tables',all((root/f'tables_kk/{n}.{suffix}').is_file() for n,_,_ in bundles for suffix in ['csv','xlsx'])
            and (root/'tables_kk/table_05_catalog_kk.xlsx').is_file()
            and all(any((root/'tables_kk').glob(n+'_r*_c*.png')) for n in [b[0] for b in bundles]+['table_05_catalog_kk']),
            'Seven Kazakh table bundles with paginated PNG exports')
        ledger.update(phase='EVALUATED',evaluations=1,evaluated_utc=stamp(),metrics_sha256=sha(out/'external_metrics.json'))
        write_json(ledger_path,ledger)
        status.update(status='PASS',external_test='OPENED_AND_EVALUATED_ONCE',external_evaluations=1,checks=CHECKS,versions=versions,
            n_development=8019,n_external=len(ext),n_route=1138,elapsed_seconds=round(time.perf_counter()-started,2),platform=platform.platform(),
            model_identity_audit='outputs/stage_05/model_oof_identity_audit.json',feedback_zip='feedback/TO_SEND_STAGE_05.zip',
            limitations=['Temporal US validation, not Kazakhstan validation','Stage-3 development selection bias disclosed',
                         'Single-visit renal signal, not confirmed chronic diagnosis','No local cost evaluation in this script'])
        write_json(root/'stage_status.json',status);write_json(out/'stage_status.json',status)
        archive=package(root,source)
        LOG.info('PASS | external_test=OPENED_AND_EVALUATED_ONCE | %.1f s | %s',status['elapsed_seconds'],archive)
        return 0
    except Exception as exc:
        LOG.error('FAIL: %s\n%s',exc,traceback.format_exc())
        current=json.loads(ledger_path.read_text()) if ledger_path.exists() else None
        if current:
            if current.get('phase')=='EVALUATED':current['phase']='PREDICTIONS_SEALED'
            current['last_error']=str(exc);current['last_error_utc']=stamp();write_json(ledger_path,current)
        status.update(status='FAIL',external_test='OPENED_INTERRUPTED_NO_RETUNING' if current else 'CLOSED',error=str(exc),
            traceback=traceback.format_exc(),checks=CHECKS,elapsed_seconds=round(time.perf_counter()-started,2))
        write_json(root/'stage_status.json',status);write_json(out/'stage_status.json',status)
        try:package(root,source)
        except Exception:LOG.exception('Не удалось собрать диагностический ZIP')
        return 1
    finally:run_lock.close()


if __name__=='__main__':
    raise SystemExit(main())
