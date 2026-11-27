import tempfile, os
from ledger import Ledger
import app as m
m.ledger = Ledger(os.path.join(tempfile.mkdtemp(), 'q.json')); c = m.app.test_client()
for i in range(40): r = c.post('/queue', json={'claim_id': f'T{i}'}); assert r.status_code == 200
assert r.json['places_used'] == 40
assert c.post('/queue', json={'claim_id':'T40'}).status_code == 409
r = c.post('/queue', json={'claim_id':'T3'}); assert r.status_code == 200 and r.json['places_used'] == 40
for bad in ({}, [1], {'claim_id':'  '}): assert c.post('/queue', json=bad).status_code == 400
assert Ledger(m.ledger.path).used(r.json['month']) == 40
print('queue tests passed: limit 40, no double use, bad input refused, saved after restart')
