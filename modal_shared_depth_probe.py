"""Run a 144-view hard shared-depth candidate on Modal."""
import modal
if modal.is_local():
    from modal_splatanything import image as base_image, ROOT
else:
    base_image = modal.Image.debian_slim()
    ROOT = '/opt/InfiniSplat/InfiniSplat_v3'
app = modal.App('streetwalk-shared-depth-probe')
volume = modal.Volume.from_name('streetwalk-data', create_if_missing=True)
image = (base_image.add_local_file('probe_pano36_shared_depth.py', '/opt/streetwalk/probe_pano36_shared_depth.py')
         .add_local_file('run_pano24_v3.py', '/opt/streetwalk/run_pano24_v3.py'))


@app.function(image=image, gpu='A100-80GB', volumes={'/vol':volume}, timeout=3600)
def run(scene_name: str = 'pano36-four-sam'):
    import csv, os, re, subprocess, threading, uuid
    from datetime import datetime, timezone
    from pathlib import Path
    if not re.fullmatch(r'[A-Za-z0-9_-]+',scene_name):raise ValueError('Invalid scene name')
    root=Path('/vol/splatanything-v3');name=scene_name;out=root/'runs'/('shared-'+uuid.uuid4().hex[:12]);out.mkdir(parents=True)
    print(f'Run directory: {out}',flush=True)
    stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
                    writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration) as exc:print('Telemetry error:',exc,flush=True);break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        # Identical cameras must deterministically select the first valid crop.
        test="""import sys;sys.path.insert(0,'/opt/streetwalk');import torch;from probe_pano36_shared_depth import unify_depth; d=torch.stack([torch.ones(5,5),2*torch.ones(5,5),3*torch.ones(5,5)]); p=torch.eye(4).repeat(3,1,1); k=torch.eye(3).repeat(3,1,1); m=torch.ones_like(d,dtype=torch.bool); x,s=unify_depth(d,p,k,m,3); assert torch.allclose(x,torch.ones_like(x)); m[0,2,2]=False; x,s=unify_depth(d,p,k,m,3); assert x[0,2,2]==1 and x[1,2,2]==2 and x[2,2,2]==2; print('Shared-depth synthetic checks passed',flush=True)"""
        subprocess.run(['python','-c',test],cwd=ROOT,check=True)
        cmd=['python','-u','/opt/streetwalk/probe_pano36_shared_depth.py','--scene',str(root/'inputs'/name),'--cache',str(root/'preprocessed'/(name+'-756-v2')),'--weights',str(root/'weights'),'--out',str(out)]
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            if proc.wait():raise RuntimeError(f'Shared-depth inference failed; see {out}/log.txt')
    finally:stop.set();thread.join(timeout=10);volume.commit()
    print(f'Candidate complete: {out}',flush=True)
