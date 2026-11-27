"""Masked, held-out refinement of SplatAnything output on Modal."""
import modal
if modal.is_local():
    from modal_app import image as hyworld_image
else:
    hyworld_image = modal.Image.debian_slim()

app=modal.App('streetwalk-v3-refine')
volume=modal.Volume.from_name('streetwalk-data',create_if_missing=True)
image=(hyworld_image.add_local_file('refine_splat.py','/opt/streetwalk/refine_splat.py')
       .add_local_file('refine_v3_splat.py','/opt/streetwalk/refine_v3_splat.py'))

@app.function(image=image.add_local_file('evaluate_tsdf_hybrid.py','/opt/streetwalk/evaluate_tsdf_hybrid.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1800)
def evaluate_tsdf_hybrid():
    import csv,os,subprocess,threading
    from pathlib import Path
    from datetime import datetime,timezone
    root=Path('/vol/splatanything-v3');out=root/'runs/e93973bb5b89/hybrid-tsdf-v1-eval';out.mkdir(exist_ok=False)
    stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration) as exc:print('Telemetry error',exc,flush=True);break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    cmd=['python','-u','/opt/streetwalk/evaluate_tsdf_hybrid.py','--scene',str(root/'runs/e93973bb5b89/pano36-four-sam'),'--candidate',str(root/'runs/e93973bb5b89/hybrid-tsdf-v1/gaussians.ply'),'--cache',str(root/'preprocessed/pano36-four-sam-756-v2'),'--out',str(out)]
    try:subprocess.run(cmd,check=True,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
    finally:stop.set();thread.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('evaluate_tsdf_hybrid.py','/opt/streetwalk/evaluate_tsdf_hybrid.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1800)
def evaluate_shared_depth(run_id: str):
    import csv,os,re,subprocess,threading
    from pathlib import Path
    from datetime import datetime,timezone
    if not re.fullmatch(r'shared-[0-9a-f]{12}',run_id):raise ValueError('Invalid shared-depth run')
    root=Path('/vol/splatanything-v3');run=root/'runs'/run_id;out=run/'comparison';out.mkdir(exist_ok=False);stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration) as exc:print('Telemetry error:',exc,flush=True);break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    cmd=['python','-u','/opt/streetwalk/evaluate_tsdf_hybrid.py','--scene',str(root/'runs/e93973bb5b89/pano36-four-sam'),'--candidate',str(run/'pano36-four-sam/gaussians.ply'),'--hybrid',str(root/'runs/e93973bb5b89/hybrid-tsdf-v1/gaussians.ply'),'--cache',str(root/'preprocessed/pano36-four-sam-756-v2'),'--out',str(out)]
    try:subprocess.run(cmd,check=True,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
    finally:stop.set();thread.join(timeout=10);volume.commit()

@app.function(image=image,gpu='A100-80GB',volumes={'/vol':volume},timeout=2400)
def train_tsdf_hybrid(save_final: bool = False):
    import csv,os,subprocess,threading
    from pathlib import Path
    from datetime import datetime,timezone
    import numpy as np
    from PIL import Image
    root=Path('/vol/splatanything-v3');run=root/'runs/e93973bb5b89';cache=root/'preprocessed/pano36-four-sam-756-v2'
    scene=run/'pano36-four-sam';masks=run/'hybrid-tsdf-v1-training-masks';out=run/('hybrid-tsdf-v1-sharp-training-final' if save_final else 'hybrid-tsdf-v1-sharp-training')
    if out.exists():raise ValueError('Training output already exists')
    masks.mkdir(exist_ok=True);stop=threading.Event()
    def monitor():
        with (run/('hybrid-tsdf-v1-training-final-gpu.csv' if save_final else 'hybrid-tsdf-v1-training-gpu.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration) as exc:print('Telemetry error',exc,flush=True);break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        for src in sorted((cache/'valid').glob('*.png')):
            valid=np.asarray(Image.open(src).convert('L'))>127;sky=np.asarray(Image.open(cache/'sky'/src.name).convert('L'))>127
            Image.fromarray(((valid & ~sky)*255).astype(np.uint8)).save(masks/src.name)
        cmd=['python','-u','/opt/streetwalk/refine_v3_splat.py','--scene',str(scene),'--splats',str(run/'hybrid-tsdf-v1/gaussians.ply'),'--masks',str(masks),'--out',str(out),'--steps','50','--max-side','512','--headings','36','--holdout','2','--eval-every','25','--color-only','--allow-empty-views','--edge-weight','0.25']
        if save_final:cmd.append('--save-final')
        with (run/('hybrid-tsdf-v1-training-final.log' if save_final else 'hybrid-tsdf-v1-training.log')).open('w') as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
            for line in proc.stdout: print(line,end='',flush=True);log.write(line);log.flush()
            if proc.wait():raise RuntimeError('Hybrid training failed; see training log')
    finally:stop.set();thread.join(timeout=10);volume.commit()

@app.function(image=image,gpu='A100-80GB',volumes={'/vol':volume},timeout=3600)
def train(run_id: str, scene_name: str='rig-eight-pano', steps: int=300, color_only: bool=False, source_resolution: bool=False, headings: int=8, holdout: str="2,6", allow_empty_views: bool=False):
    import csv,os,re,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+',s) for s in (run_id,scene_name)) or not 1<=steps<=5000 or not 1<=headings<=128 or not re.fullmatch(r'[0-9,]+',holdout):
        raise ValueError('Invalid run, scene name or step count')
    run=Path('/vol/splatanything-v3/runs')/run_id;scene=run/scene_name;masks=run/('source_training_masks' if source_resolution else 'training_masks');out=run/('refined-hires-geometry' if source_resolution else ('refined-color' if color_only else 'refined'))
    if not (scene/'gaussians.ply').is_file() or not masks.is_dir():raise ValueError('Missing splats or training masks')
    if out.exists():raise ValueError('Refinement already exists')
    print(f'Refining {scene}; output {out}',flush=True)
    stop=threading.Event()
    def monitor():
        with (run/('training-hires-gpu-metrics.csv' if source_resolution else ('training-color-gpu-metrics.csv' if color_only else 'training_gpu_metrics.csv'))).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    sample=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
                    writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(sample.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration) as exc:
                    print(f'Telemetry error: {exc}',flush=True);break
                stop.wait(1)
    monitor_thread=threading.Thread(target=monitor,daemon=True);monitor_thread.start()
    cmd=['python','-u','/opt/streetwalk/refine_v3_splat.py','--scene',str(scene),'--masks',str(masks),'--out',str(out),'--steps',str(steps),'--headings',str(headings),'--holdout',holdout]
    if allow_empty_views: cmd.append('--allow-empty-views')
    if color_only: cmd.extend(['--color-only','--eval-every','25'])
    if source_resolution: cmd.extend(['--source',str(Path('/vol/splatanything-v3/inputs')/scene_name),'--max-side','1024','--eval-every','50'])
    try:
        with (run/('training-hires.log' if source_resolution else ('training-color.log' if color_only else 'training.log'))).open('w') as log:
            log.write(' '.join(cmd)+'\n');log.flush()
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            code=proc.wait()
            if code:raise RuntimeError(f'Refinement failed ({code}); inspect training.log')
    finally:
        stop.set();monitor_thread.join(timeout=10);volume.commit()
    print(f'Refinement results: {out}',flush=True)

@app.function(image=image.add_local_file('evaluate_fusion_splats.py','/opt/streetwalk/evaluate_fusion_splats.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1200)
def evaluate_fusion(candidate_type: str = "selective"):
    if candidate_type not in ("selective", "consensus"):
        raise ValueError("Unknown candidate")
    import csv,os,subprocess,threading
    from pathlib import Path
    from datetime import datetime,timezone
    run=Path('/vol/splatanything-v3/runs/64bed58256d1');out=run/('fusion-consensus' if candidate_type=='consensus' else 'fusion-selective');stop=threading.Event()
    candidate=out/('rig-eight-pano/gaussians.ply' if candidate_type=='consensus' else 'selective/gaussians.ply')
    def monitor():
        with (out/'eval_gpu_metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration):break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    cmd=['python','-u','/opt/streetwalk/evaluate_fusion_splats.py','--scene',str(run/'rig-eight-pano'),'--source','/vol/splatanything-v3/inputs/rig-eight-pano','--masks',str(run/'source_training_masks'),'--candidate',str(candidate),'--out',str(out/'eval.json')]
    try:
        subprocess.run(cmd,check=True,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
    finally:
        stop.set();thread.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('compare_pano_layouts.py','/opt/streetwalk/compare_pano_layouts.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1200)
def compare_pano24(run_id: str):
    import csv,os,re,subprocess,threading
    from pathlib import Path
    from datetime import datetime,timezone
    if not re.fullmatch(r'[A-Za-z0-9_-]+',run_id):raise ValueError('Invalid run id')
    base=Path('/vol/splatanything-v3/runs');run=base/run_id;old=base/'f30200e348dc'/'rig-four-pano';new=run/'pano24-four';stop=threading.Event()
    if not (new/'gaussians.ply').is_file():raise ValueError('Missing new reconstruction')
    def monitor():
        with (run/'comparison_gpu_metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration):break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start();cmd=['python','-u','/opt/streetwalk/compare_pano_layouts.py','--old',str(old),'--new',str(new),'--source','/vol/splatanything-v3/inputs/rig-eight-pano','--masks',str(base/'64bed58256d1/source_training_masks'),'--out',str(run/'comparison.json')]
    try:subprocess.run(cmd,check=True,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
    finally:stop.set();thread.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('compare_splat_counts.py','/opt/streetwalk/compare_splat_counts.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1200)
def compare_six(run_id: str):
    import csv,re,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    if not re.fullmatch(r'[A-Za-z0-9_-]+',run_id):raise ValueError('Invalid run ID')
    base=Path('/vol/splatanything-v3/runs');old=base/'98bc69afa2be';new=base/run_id;stop=threading.Event()
    def monitor():
        with (new/'comparison-four-six-gpu.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:subprocess.run(['python','-u','/opt/streetwalk/compare_splat_counts.py','--old',str(old/'pano24-four'),'--new',str(new/'pano24-six'),'--source','/vol/splatanything-v3/inputs/pano24-six','--masks',str(old/'source_training_masks'),'--out',str(new/'comparison-four-six')],check=True)
    finally:stop.set();thread.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('render_lamp_provenance.py','/opt/streetwalk/render_lamp_provenance.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1200)
def render_lamp():
    import csv,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    out=Path('/vol/splatanything-v3/runs/98bc69afa2be/lamp-provenance');stop=threading.Event()
    def monitor():
        with (out/'render_gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    try:subprocess.run(['python','-u','/opt/streetwalk/render_lamp_provenance.py'],check=True)
    finally:stop.set();t.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('render_lamp_fix.py','/opt/streetwalk/render_lamp_fix.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1200)
def render_lamp_fix():
    import csv,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    out=Path('/vol/splatanything-v3/runs/98bc69afa2be/lamp-consensus');stop=threading.Event()
    def monitor():
        with (out/'render_gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    try:subprocess.run(['python','-u','/opt/streetwalk/render_lamp_fix.py'],check=True)
    finally:stop.set();t.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('refine_shared_mvs.py','/opt/streetwalk/refine_shared_mvs.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1800)
def refine_shared_mvs():
    import csv,os,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    root=Path('/vol/splatanything-v3/runs/98bc69afa2be');stop=threading.Event()
    def monitor():
        with (root/'shared-mvs-refine-gpu.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    try:subprocess.run(['python','-u','/opt/streetwalk/refine_shared_mvs.py'],check=True,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
    finally:stop.set();t.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('render_shared_mvs.py','/opt/streetwalk/render_shared_mvs.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1200)
def render_shared_mvs():
    import csv,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    out=Path('/vol/splatanything-v3/runs/98bc69afa2be/shared-mvs-refine-v2');stop=threading.Event()
    def monitor():
        with (out/'render_gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    try:subprocess.run(['python','-u','/opt/streetwalk/render_shared_mvs.py'],check=True)
    finally:stop.set();t.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('compare_pano36.py','/opt/streetwalk/compare_pano36.py'),gpu='A100-80GB',volumes={'/vol':volume},timeout=1200)
def compare_pano36(run_id: str):
    import csv,re,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    if not re.fullmatch(r'[A-Za-z0-9_-]+',run_id):raise ValueError('Invalid run ID')
    run=Path('/vol/splatanything-v3/runs')/run_id;stop=threading.Event()
    def monitor():
        with (run/'compare-original-gpu.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    try:subprocess.run(['python','-u','/opt/streetwalk/compare_pano36.py','--new-run',run_id],check=True)
    finally:stop.set();t.join(timeout=10);volume.commit()
