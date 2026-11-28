"""Suzgi AI: local-only Flask research platform. Python 3.11+."""
from __future__ import annotations
import argparse
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException
from model_service import ModelService, APIError, scalar_json, csv_records

def create_app(root=None, runtime=None):
    app=Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=32*1024,JSON_SORT_KEYS=False,TEMPLATES_AUTO_RELOAD=True,SEND_FILE_MAX_AGE_DEFAULT=0)
    app.json.ensure_ascii=False
    project=Path(root or os.environ.get('SUZGI_PROJECT_ROOT',Path(__file__).resolve().parents[1])).resolve()
    service=ModelService(project);app.extensions['models']=service
    runtime=Path(runtime or Path(__file__).parent/'runtime');runtime.mkdir(parents=True,exist_ok=True)
    feedback_lock=threading.Lock();last_requests={}

    @app.before_request
    def local_boundary():
        # Prevent hostile web pages from posting to the local research server.
        if request.method=='POST':
            if request.headers.get('Sec-Fetch-Site')=='cross-site':raise APIError('origin_rejected',403)
            origin=request.headers.get('Origin')
            if origin and urlparse(origin).netloc!=request.host:raise APIError('origin_rejected',403)
            if not request.is_json:raise APIError('json_required',415)

    @app.after_request
    def headers(response):
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='strict-origin-when-cross-origin'
        response.headers['X-Frame-Options']='SAMEORIGIN'
        response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'self'"
        if request.path.startswith('/api/'):response.headers['Cache-Control']='no-store'
        return response

    @app.errorhandler(APIError)
    def api_error(exc):return jsonify(error=exc.code,fields=exc.fields),exc.status
    @app.errorhandler(Exception)
    def server_error(exc):
        if isinstance(exc,HTTPException):return jsonify(error='http_error',status=exc.code),exc.code
        app.logger.exception('Request failed')
        return jsonify(error='inference_failed'),500

    @app.get('/')
    def index():return render_template('index.html')
    @app.get('/models')
    def models_page():return render_template('models.html')
    @app.get('/api/health')
    def health():return jsonify(service.health())
    @app.get('/api/schema')
    def schema():return jsonify(service.schema())
    @app.get('/api/metrics')
    def metrics():return jsonify(service.metrics())
    @app.get('/api/portfolio')
    def portfolio():
        p=Path(__file__).parent/'data/author_portfolio.json'
        return jsonify(json.loads(p.read_text(encoding='utf-8')))
    @app.post('/api/predict/<module>')
    def predict(module):
        if module not in ('screening','progression'):raise APIError('invalid_module',404)
        return jsonify(service.predict(module,request.get_json(silent=True)))
    @app.post('/api/explain/<module>')
    def explain(module):
        if module not in ('screening','progression'):raise APIError('invalid_module',404)
        return jsonify(service.explain(module,request.get_json(silent=True)))
    @app.get('/research/figures/<name>')
    def figure(name):
        if not re.fullmatch(r'fig_0[345]_[A-Za-z0-9_]+\.(png|svg)',name):raise APIError('not_found',404)
        return send_from_directory(project/'figures_kk',name)
    @app.get('/api/table/<name>')
    def table(name):
        if not re.fullmatch(r'table_0[345]_[A-Za-z0-9_]+\.csv',name):raise APIError('not_found',404)
        path=project/'tables_kk'/name
        if not path.is_file():raise APIError('not_found',404)
        columns,rows,total=csv_records(path,limit=1500)
        return jsonify(scalar_json({'name':name,'columns':columns,'rows':rows,'total':total,'source_language':'kk'}))
    @app.post('/api/feedback')
    def feedback():
        body=request.get_json(silent=True)
        if not isinstance(body,dict):raise APIError('invalid_request')
        name=str(body.get('name','')).strip();email=str(body.get('email','')).strip();message=str(body.get('message','')).strip()
        if body.get('website') or body.get('consent') is not True:raise APIError('feedback_consent')
        if not 2<=len(name)<=100 or not re.fullmatch(r'[^\s@]{1,64}@[^\s@]{1,190}\.[^\s@]{2,24}',email) or not 10<=len(message)<=3000:raise APIError('feedback_invalid')
        with feedback_lock:
            now=time.monotonic();ip=request.remote_addr
            if now-last_requests.get(ip,-1000)<20:raise APIError('feedback_rate',429)
            last_requests[ip]=now
            with sqlite3.connect(runtime/'feedback.sqlite3') as db:
                db.execute('CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, utc TEXT, name TEXT, email TEXT, message TEXT, language TEXT)')
                rid=secrets.token_hex(6)
                db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?)',(rid,datetime.now(timezone.utc).isoformat(),name,email,message,str(body.get('language','kk'))[:2]))
        return jsonify(status='saved_locally',id=rid),201
    return app

def main():
    parser=argparse.ArgumentParser(description='Suzgi AI local research platform')
    parser.add_argument('--root',type=Path,default=None);parser.add_argument('--port',type=int,default=8050)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--open-browser',action='store_true')
    args=parser.parse_args()
    print('Suzgi AI: verifying frozen artifacts; isolated on-demand inference (no training)...',flush=True)
    app=create_app(args.root)
    readiness=app.extensions['models'].health()
    print(f"Frozen artifacts verified: {readiness['models_available']}/8; isolated on-demand inference. Details: /api/health",flush=True)
    if args.open_browser:
        def open_when_ready():
            import urllib.request
            url=f'http://127.0.0.1:{args.port}'
            for _ in range(80):
                try:
                    urllib.request.urlopen(url+'/api/health',timeout=1).close();webbrowser.open(url);return
                except OSError:time.sleep(.25)
        threading.Thread(target=open_when_ready,daemon=True).start()
    logging.basicConfig(level=logging.INFO)
    app.run(host=args.host,port=args.port,debug=False,use_reloader=False,threaded=True)
if __name__=='__main__':main()
