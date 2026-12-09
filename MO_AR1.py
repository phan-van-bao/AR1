"""Windows launcher. Run with py -3.12 MO_AR1.py."""
import os,sys,subprocess,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
env=root/'.venv'
python=env/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
def run(*args):
    subprocess.run(list(map(str,args)),check=True)
if not python.exists():
    run(sys.executable,'-m','venv',env)
digest=hashlib.sha256(Path('requirements.txt').read_bytes()+Path('AR1_CORE/requirements.txt').read_bytes()).hexdigest()
flag=env/'installed.sha256'
if not flag.exists() or flag.read_text()!=digest:
    run(python,'-m','pip','install','-r','requirements.txt')
    run(python,'AR1.py','prepare')
    flag.write_text(digest)
run(python,'AR1.py',*sys.argv[1:])
