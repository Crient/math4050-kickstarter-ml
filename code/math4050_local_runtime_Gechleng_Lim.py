"""Gechleng Lim: project-local OpenMP launcher for macOS XGBoost.

Reuses sklearn's bundled libomp; does not install system libraries or patch binaries.
Run: .venv/bin/python code/math4050_local_runtime_Gechleng_Lim.py --run
Other arguments are passed to the bounded experiment runner.
"""
from pathlib import Path
import importlib.util,os,sys,subprocess,json,hashlib
ROOT=Path(__file__).resolve().parents[1]

def local_environment():
    env=os.environ.copy();spec=importlib.util.find_spec('sklearn')
    library=Path(spec.origin).parent/'.dylibs/libomp.dylib'
    if sys.platform=='darwin' and library.is_file():
        env['DYLD_LIBRARY_PATH']=str(library.parent)+(os.pathsep+env['DYLD_LIBRARY_PATH'] if env.get('DYLD_LIBRARY_PATH') else '')
    return env,library

if __name__=='__main__':
    env,library=local_environment()
    record={'platform':sys.platform,'purpose':'XGBoost macOS runtime compatibility; no estimator configuration change','launcher':str(Path(__file__).relative_to(ROOT)),'library':str(library),'library_sha256':hashlib.sha256(library.read_bytes()).hexdigest() if library.is_file() else None,'runtime_environment':{'DYLD_LIBRARY_PATH':env.get('DYLD_LIBRARY_PATH')},'system_installation':False}
    folder=ROOT/'data/math4050/validation_Gechleng_Lim';folder.mkdir(parents=True,exist_ok=True)
    (folder/'local_runtime_Gechleng_Lim.json').write_text(json.dumps(record,indent=2)+'\n')
    sys.exit(subprocess.run([sys.executable,str(ROOT/'code/math4050_experiments_Gechleng_Lim.py'),*sys.argv[1:]],env=env).returncode)
