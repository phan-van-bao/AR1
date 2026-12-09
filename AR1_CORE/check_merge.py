"""Verify preserved original input files. This is not simulation acceptance."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent.parent
def main():
    rows=json.loads((ROOT/'AR1_CORE/merge_manifest.json').read_text(encoding='utf-8'));bad=[]
    upgrades=ROOT/"AR1_CORE/release_updates.json"
    if upgrades.is_file():rows.update(json.loads(upgrades.read_text()))
    for r,want in rows.items():
        p=ROOT/r
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=want:bad.append(r)
    print(json.dumps({'scope':'Bundled integrity with release_updates overrides','files':len(rows),'changed_or_missing':bad,'status':'PASS' if not bad else 'FAIL'},indent=2));return bool(bad)
if __name__=='__main__':raise SystemExit(main())
