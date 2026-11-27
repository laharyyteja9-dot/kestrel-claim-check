"""40-places-a-month counter, kept in a local file (never upload it)."""
import json, os, threading
LIMIT = 40
class Full(Exception): pass
class Ledger:
    def __init__(self, path='data/review_queue.json'):
        self.path = path; self.lock = threading.Lock()
    def _read(self):
        if not os.path.exists(self.path): return {}
        with open(self.path) as f: return json.load(f)
    def used(self, month): return sum(1 for m in self._read().values() if m == month)
    def add(self, claim_id, month):
        """Adding the same claim again never uses a second place."""
        with self.lock:
            q = self._read()
            if claim_id not in q:
                if sum(1 for m in q.values() if m == month) >= LIMIT: raise Full()
                q[claim_id] = month
                with open(self.path + '.tmp', 'w') as f: json.dump(q, f)
                os.replace(self.path + '.tmp', self.path)
            return q[claim_id], sum(1 for m in q.values() if m == q[claim_id])
