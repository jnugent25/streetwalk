"""Run a reproducible Difix experiment on an existing Streetwalk scene."""
import modal
if modal.is_local():
    from modal_app import image as renderer_image
else:
    renderer_image=modal.Image.debian_slim()
app=modal.App('streetwalk-difix-experiment')
vol=modal.Volume.from_name('streetwalk-data',create_if_missing=True)
render_image=renderer_image.add_local_file('difix_render_views.py','/opt/streetwalk/difix_render_views.py').add_local_file('refine_splat.py','/opt/streetwalk/refine_splat.py')
difix_image=(modal.Image.from_registry('nvidia/cuda:12.6.3-runtime-ubuntu22.04',add_python='3.11')
 .apt_install('git','libgl1','libglib2.0-0')
 .pip_install('torch==2.7.1','torchvision==0.22.1',extra_index_url='https://download.pytorch.org/whl/cu126')
 .pip_install('diffusers==0.25.1','huggingface-hub==0.25.1','transformers==4.38.0','accelerate==0.33.0','peft==0.9.0','einops','safetensors','pillow','numpy<2')
 .run_commands('git clone https://github.com/nv-tlabs/Difix3D.git /opt/Difix3D && git -C /opt/Difix3D checkout c76edc595586e16732c91ddee82f3a6d83a8a9cc'))
@app.function(image=render_image,gpu='A100-80GB',volumes={'/vol':vol},timeout=1800)
def render():
    import subprocess
    try:subprocess.run(['python','-u','/opt/streetwalk/difix_render_views.py'],check=True)
    finally:vol.commit()
@app.function(image=modal.Image.debian_slim(python_version='3.11').pip_install('huggingface-hub==0.25.1'),volumes={'/vol':vol},timeout=3600)
def fetch():
    from huggingface_hub import snapshot_download
    for name,revision in [('difix_ref','d4830559772a5795c9d136302c5b197d6418d3fb'),('difix','2b0c6fb5797c26b01154dfdeb19d36e5e2eaf388')]:
        print('Fetching',name,flush=True)
        snapshot_download('nvidia/'+name,revision=revision,local_dir='/vol/difix-models/'+name,local_dir_use_symlinks=False)
        vol.commit()
@app.function(image=difix_image.add_local_file('difix_infer_views.py','/opt/streetwalk/difix_infer_views.py'),gpu='A100-80GB',volumes={'/vol':vol},timeout=3600)
def infer():
    import csv,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    out=Path('/vol/splatanything-v3/runs/98bc69afa2be/difix-experiment');out.mkdir(exist_ok=True)
    stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
                    writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e: print('Telemetry error',e,flush=True);break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:subprocess.run(['python','-u','/opt/streetwalk/difix_infer_views.py'],check=True)
    finally:stop.set();thread.join(timeout=10);vol.commit()

@app.function(image=render_image.add_local_file('difix_distill.py','/opt/streetwalk/difix_distill.py'),gpu='A100-80GB',volumes={'/vol':vol},timeout=1800)
def distill():
    import csv,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    out=Path('/vol/splatanything-v3/runs/98bc69afa2be/difix-experiment/distill');out.mkdir(exist_ok=True)
    stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:subprocess.run(['python','-u','/opt/streetwalk/difix_distill.py'],check=True)
    finally:stop.set();thread.join(timeout=10);vol.commit()
