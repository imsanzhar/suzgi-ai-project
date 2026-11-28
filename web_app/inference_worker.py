"""One read-only inference subprocess. Exiting releases native model allocations."""
from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import sys
import types

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def runtime_module(root, stage):
    """Use unchanged prediction definitions without executing training/plot imports.

    No source rewriting on disk; class names remain compatible with the existing
    joblib artifacts. Only explicitly listed constants/classes/helpers execute.
    """
    import numpy as np
    import pandas as pd
    from sklearn.base import BaseEstimator, ClassifierMixin

    name = 'stage_03_ensembles_fe' if stage == 3 else 'stage_04_ckd_route'
    source = next((p for p in (root / 'src' / (name + '.py'), root / (name + '.py'))
                   if p.is_file()), None)
    if source is None:
        raise FileNotFoundError('source_module_missing: ' + name)
    if stage == 3:
        wanted = {'EPS', 'ALGORITHMS', 'engineer', 'apply_recipe',
                  'ProbabilityOnly', 'FoldModel', 'FrozenModel'}
    else:
        wanted = {'EPS', 'TAU', 'SCHEMA', 'FULL', 'LITE', 'BLOCKED', 'ALGORITHMS',
                  'engineered', 'recipe_prediction', 'ProbabilityOnly',
                  'PatientModel', 'FoldRecipe', 'FrozenModel', 'CensorKM'}
    parsed = ast.parse(source.read_text(encoding='utf-8-sig'), filename=str(source))
    nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    found = set()
    for node in parsed.body:
        names = set()
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(x.id for x in ast.walk(target)
                             if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store))
        if not names & wanted:
            continue
        found.update(names & wanted)
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and member.name == 'fit':
                    member.body = ast.parse("raise RuntimeError('training_disabled')").body
        nodes.append(node)
    if found != wanted:
        raise RuntimeError('Unsupported source schema: ' + ','.join(sorted(wanted - found)))
    module = types.ModuleType(name)
    module.__file__ = str(source)
    module.__dict__.update(np=np, pd=pd, BaseEstimator=BaseEstimator,
                           ClassifierMixin=ClassifierMixin)
    sys.modules[name] = module
    code = compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                   str(source), 'exec')
    exec(code, module.__dict__)
    return {'file': str(source.relative_to(root)), 'sha256': sha(source)}


def infer(body):
    if not isinstance(body, dict):
        raise ValueError('invalid_worker_request')
    root = Path(body['root']).resolve()
    stage = int(body['stage'])
    if stage not in (3, 4):
        raise ValueError('invalid_stage')
    relative = PureWindowsPath(body['file'])
    if relative.is_absolute():
        raise ValueError('absolute_manifest_path')
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError('unsafe_manifest_path')
    if sha(path) != body['sha256']:
        raise ValueError('model_checksum_mismatch')
    rows = body['rows']
    columns = body['columns']
    if not isinstance(rows, list) or not 1 <= len(rows) <= 64:
        raise ValueError('invalid_worker_batch')
    if not isinstance(columns, list) or not 1 <= len(columns) <= 64:
        raise ValueError('invalid_worker_columns')
    if any(set(r) != set(columns) for r in rows):
        raise ValueError('worker_feature_mismatch')
    source_info = runtime_module(root, stage)
    import joblib
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        model = joblib.load(path)
        if len(getattr(model, 'folds', [])) != 5:
            raise ValueError('five_folds_required')
        if not callable(getattr(model, 'predict_proba', None)):
            raise ValueError('invalid_model_interface')
        frame = pd.DataFrame(rows, columns=columns)
        response = {'source': source_info}
        if stage == 3:
            if model.target != body['target'] or model.feature_set != body['feature_set']:
                raise ValueError('model_identity_mismatch')
            thresholds = {k: float(v) for k, v in model.thresholds.items()}
            if not {'se85', 'youden', 'top20'}.issubset(thresholds):
                raise ValueError('frozen_thresholds_missing')
            for k, v in body.get('thresholds', {}).items():
                if k not in thresholds or abs(float(v) - thresholds[k]) > 1e-12:
                    raise ValueError('threshold_manifest_mismatch')
            p = np.asarray(model.predict_proba(frame))[:, 1]
            response['thresholds'] = thresholds
        else:
            if model.feature_set != body['feature_set']:
                raise ValueError('model_identity_mismatch')
            probabilities = np.array([f.probability(frame) for f in model.folds])
            p = np.mean(probabilities, axis=0)
            folds = []
            for f, q in zip(model.folds, probabilities):
                cuts = [float(x) for x in f.cuts[f.selected]]
                if len(cuts) != 2 or not 0 <= cuts[0] <= cuts[1] <= 1:
                    raise ValueError('frozen_risk_cuts_missing')
                folds.append({'probabilities': q.tolist(), 'cuts': cuts,
                              'groups': np.searchsorted(cuts, q, side='left').tolist(),
                              'thresholds': {k: float(v) for k, v in f.thresholds[f.selected].items()}})
            response['folds'] = folds
        if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise ValueError('invalid_model_output')
        response['probabilities'] = p.tolist()
        try:
            import resource
            response['worker_peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                1024 * 1024 if sys.platform == 'darwin' else 1024)
        except ImportError:
            response['worker_peak_rss_mb'] = None
        return response


def main():
    try:
        body = json.loads(sys.stdin.buffer.read(128 * 1024))
        # Third-party diagnostics go to stderr; stdout is a JSON-only protocol.
        with contextlib.redirect_stdout(sys.stderr):
            result = infer(body)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({'error': type(exc).__name__, 'detail': str(exc)[:500]}), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
