"""Test installed artifacts without training or reading patient cohorts."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from app import create_app
from model_service import SCREEN_PRESETS, ROUTE_PRESETS

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--require-models',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory(prefix='suzgi_web_test_') as runtime:
        app=create_app(args.root,Path(runtime));client=app.test_client();service=app.extensions['models']
        for route in ['/','/api/health','/api/metrics','/api/portfolio','/api/schema']:
            response=client.get(route);assert response.status_code==200,(route,response.status_code)
            print('OK',route)
        health=client.get('/api/health').json
        for module,sets,presets in [('screening',['basic','cbc','extended'],SCREEN_PRESETS),('progression',['full','lite'],ROUTE_PRESETS)]:
            for feature_set in sets:
                body={'feature_set':feature_set,'features':{c:presets[0][c] for c in service.columns[feature_set]}}
                response=client.post('/api/predict/'+module,json=body)
                expected=200 if health[module][feature_set] else 503
                assert response.status_code==expected,(module,feature_set,response.json)
                if expected==200:
                    assert response.json['method']=='mean_of_five_calibrated_folds'
                    print('OK actual model:',module,feature_set)
                else:print('MISSING artifact:',module,feature_set)
        invalid=client.post('/api/predict/progression',json={'feature_set':'full','features':{'eGFR(24M)':10}})
        assert invalid.status_code==400
        assert client.post('/api/predict/screening',json={},headers={'Origin':'https://example.org'}).status_code==403
        feedback=client.post('/api/feedback',json={'name':'Integration test','email':'test@example.org','message':'Local smoke test. No real contact data.','consent':True})
        assert feedback.status_code==201,feedback.json
        print(json.dumps(health,ensure_ascii=False,indent=2))
        if args.require_models:
            assert health['models_loaded']==8,'Eight frozen models are required. See diagnostics above.'
            assert not client.get('/api/metrics').json['missing_external_metrics'],'Stage-5 external metrics file is missing.'
        print('DONE: available models tested; no patient cohort was opened.')
if __name__=='__main__':main()
