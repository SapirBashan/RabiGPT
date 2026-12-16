"""Dedicated venv to protect existing school and thesis packages."""
import os
import subprocess
import sys
from config import HOME
from utils import log, sha

def child_env():
    env=dict(os.environ)
    for k in ("PYTHONPATH","PYTHONHOME","PIP_TARGET","PIP_PREFIX","PIP_USER"):
        env.pop(k,None)
    env["PYTHONNOUSERSITE"]="1"
    env["PYTHONUNBUFFERED"]="1"
    env.setdefault("HF_HOME",str(HOME/"model_cache"))
    return env

def run(command):
    log.info("RUN %s"," ".join(map(str,command[:4])))
    process=subprocess.Popen([str(x) for x in command],cwd=HOME,env=child_env(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1)
    try:
        for line in process.stdout:log.info("  %s",line.rstrip())
        status=process.wait()
        if status:raise subprocess.CalledProcessError(status,command)
    except KeyboardInterrupt:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        raise

def prepare():
    if sys.version_info[:2] not in ((3,11),(3,12)):
        raise RuntimeError("ML dependency set targets Python 3.11 and 3.12. Use one of these interpreters.")
    envs=[HOME/(".venv-ml-"+str(sys.version_info.major)+str(sys.version_info.minor)),
          HOME/".venv-ml-312", HOME/".venv-ml-311"]
    existing=next((p for p in envs if (p/".requirements-sha").exists() and (p/("Scripts/python.exe" if os.name=="nt" else "bin/python")).exists()),None)
    if existing:
        log.info("Using existing ML environment %s",existing)
        return existing/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    path=HOME/(".venv-ml-"+str(sys.version_info.major)+str(sys.version_info.minor))
    python=path/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    requirements=HOME/"requirements-ml.txt"
    fingerprint=sha(requirements.read_bytes())
    ready=path/".requirements-sha"
    if not python.exists():
        log.info("Creating isolated environment %s",path)
        run([sys.executable,"-m","venv",path])
    if not ready.exists() or ready.read_text()!=fingerprint:
        log.info("Installing ML stack (several GB on first run)")
        run([python,"-m","pip","install","--disable-pip-version-check","--progress-bar","off","-r",requirements])
        run([python,"-m","pip","check"])
        ready.write_text(fingerprint)
    else:log.info("ML environment already installed")
    return python
