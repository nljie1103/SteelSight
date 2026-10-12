"""Single-active-job asynchronous subprocess manager for Streamlit.
Each run is recorded in web/data/training_runs/<id> and survives page refresh.
"""
import json, os, subprocess, sys, time, uuid
from pathlib import Path
WEB=Path(__file__).resolve().parent
RUNS=WEB/'data'/'training_runs'
LOCK=RUNS/'active.json'

def load_json(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return None

def run_state(job):
    if not isinstance(job,str) or len(job)!=32 or any(c not in '0123456789abcdef' for c in job):return None
    return load_json(RUNS/job/'status.json')

def process_alive(pid):
    try:
        pid=int(pid)
        if pid<=0:return False
        if os.name=='nt':
            import ctypes
            w=ctypes.windll.kernel32
            w.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
            w.OpenProcess.restype=ctypes.c_void_p
            handle=w.OpenProcess(0x1000,0,pid)
            if not handle:return False
            code=ctypes.c_uint32(0)
            ok=w.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code))
            w.CloseHandle(ctypes.c_void_p(handle))
            return bool(ok and code.value==259)
        os.kill(pid,0)
        proc=Path(f'/proc/{pid}/stat')
        if proc.is_file() and proc.read_text().split()[2]=='Z':return False
        return True
    except (OSError,ValueError):return False

def active_job():
    lock=load_json(LOCK)
    if not lock:return None
    data=run_state(lock.get('job_id'))
    if data and data.get('status') not in ('starting','running'):return None
    if data and process_alive(data.get('pid',0)):return data
    if time.time()-lock.get('created',0)<20:
        return data or dict(status='starting',job_id=lock.get('job_id'),model=lock.get('model'),message='启动中')
    if data:
        data['status']='failed';data['message']='后台进程已退出，请检查训练日志。'
        target=RUNS/lock['job_id']/'status.json'
        tmp=target.with_suffix('.dead.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8');os.replace(tmp,target)
    return None

def start_job(model,epochs,batch_size,learning_rate,patience,threads):
    if model not in ('cnn','vgg19','resnet18'):raise ValueError('模型选项错误')
    if not(1<=epochs<=100 and 1<=batch_size<=64 and 1<=patience<=50 and 1<=threads<=16 and 1e-6<=learning_rate<=.1):
        raise ValueError('训练参数超出限制')
    RUNS.mkdir(parents=True,exist_ok=True)
    if active_job():raise RuntimeError('已经有训练任务在运行，请等待结束。')
    job=uuid.uuid4().hex
    slot=dict(job_id=job,model=model,created=time.time())
    try:
        fd=os.open(str(LOCK),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:
        if active_job():raise RuntimeError('已有训练任务运行中')
        LOCK.unlink(missing_ok=True)
        fd=os.open(str(LOCK),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as f:json.dump(slot,f)
    folder=RUNS/job;folder.mkdir(exist_ok=True)
    log=open(folder/'train.log','ab',buffering=0)
    try:
        args=[sys.executable,'-u',str(WEB/'training_worker.py'),'--job-id',job,
              '--model',model,'--epochs',str(epochs),'--batch-size',str(batch_size),
              '--learning-rate',str(learning_rate),'--patience',str(patience),'--threads',str(threads)]
        flags=(subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW) if os.name=='nt' else 0
        proc=subprocess.Popen(args,cwd=str(WEB.parent),stdout=log,stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL,creationflags=flags)
        return job
    except Exception:
        LOCK.unlink(missing_ok=True)
        raise
    finally:log.close()

def stop_job(job):
    current=active_job()
    if not current or current.get('job_id')!=job:raise RuntimeError('该任务当前未运行')
    (RUNS/job/'stop.request').write_text('stop',encoding='ascii')

def list_jobs(limit=15):
    if not RUNS.is_dir():return []
    items=sorted((d for d in RUNS.iterdir() if d.is_dir() and len(d.name)==32),
                 key=lambda d:d.stat().st_mtime,reverse=True)[:limit]
    return [x for x in [run_state(p.name) for p in items] if x]

def tail_log(job,lines=90):
    if not run_state(job):return ''
    try:return '\n'.join((RUNS/job/'train.log').read_text(encoding='utf-8',errors='replace').splitlines()[-lines:])
    except OSError:return ''
