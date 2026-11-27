"""Run: python app.py   then open http://127.0.0.1:8000"""
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from ledger import Ledger, Full, LIMIT
app = Flask(__name__, static_folder='static')
try:
    from engine import Engine, BadClaim
    engine, problem = Engine(), None
except FileNotFoundError as e:
    engine, problem = None, f'Data file missing: {e.filename}. Copy the four CSV files into the data folder, then restart (see README).'
    class BadClaim(ValueError): pass

ledger = Ledger()

@app.get('/')
def home(): return send_from_directory('static', 'index.html')

@app.get('/health')
def health(): return jsonify(ready=engine is not None, message=problem or 'ready')

@app.post('/score')
def score():
    if engine is None: return jsonify(error=problem), 503
    try:
        out = engine.score(request.get_json(silent=True))
        out['places_used'] = ledger.used(datetime.now().strftime('%Y-%m')); out['places_limit'] = LIMIT
        return jsonify(out)
    except BadClaim as e: return jsonify(error=str(e)), 400

@app.post('/queue')
def queue():
    """A person chooses to use one of this calendar month's review places."""
    body = request.get_json(silent=True)
    cid = str(body.get('claim_id') or '').strip() if isinstance(body, dict) else ''
    if not cid: return jsonify(error='Enter a Claim ID before adding to the queue.'), 400
    try: month, used = ledger.add(cid, datetime.now().strftime('%Y-%m'))
    except Full: return jsonify(error=f'All {LIMIT} places for this month are used.'), 409
    return jsonify(claim_id=cid, month=month, places_used=used, places_limit=LIMIT)

if __name__ == '__main__':
    if problem: print(problem)
    app.run(host='127.0.0.1', port=8000)
