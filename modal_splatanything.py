"""Build a pinned SplatAnything v3 environment on Modal, without a GPU run.

Run: modal run modal_splatanything.py::check_image
This builds/tests the environment only; weights and inference are separate.
"""
import modal

REV = 'bf5d3b0a88d4385baaf419d8f9b433eb7a6f6fbf'
ROOT = '/opt/InfiniSplat/InfiniSplat_v3'
app = modal.App('streetwalk-splatanything')
image = (modal.Image.debian_slim(python_version='3.11')
         .apt_install('git','libgl1','libglib2.0-0')
         .run_commands(
             'git clone --filter=blob:none --no-checkout https://github.com/zju3dv/InfiniSplat.git /opt/InfiniSplat',
             f'git -C /opt/InfiniSplat checkout --detach {REV}',
             'pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchvision==0.22.1',
             f'pip install -r {ROOT}/requirements.txt',
             f'cd {ROOT} && python -c "import torch, cv2, omegaconf, safetensors, plyfile, inference; from src.models.models.gaussian_worldmirror import GaussianWorldMirror; from src.models.models.geometry_worldmirror import GeometryWorldMirror; from src.utils.scene_io import build_views; print(torch.__version__)"',
             f"cd {ROOT} && python -m unittest discover -s tests -p 'test_camera_conversion.py' -v",
             f"cd {ROOT} && python -m unittest discover -s tests -p 'test_panorama.py' -v",
         ))


@app.function(image=image,timeout=120)
def check_image():
    import torch, cv2
    return f'Image ready: torch={torch.__version__}; OpenCV={cv2.__version__}; no GPU or weights used'

volume = modal.Volume.from_name('streetwalk-data', create_if_missing=True)
volume_path = '/vol'


@app.function(image=modal.Image.debian_slim(python_version='3.11').pip_install('huggingface_hub'),
              volumes={volume_path: volume}, timeout=3600)
def fetch_v3_weights():
    from huggingface_hub import hf_hub_download
    from pathlib import Path
    folder = Path(volume_path) / 'splatanything-v3' / 'weights'
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('SplatAnything.ckpt', 'worldmirror2.safetensors', 'skyseg.onnx'):
        path = hf_hub_download('ritianyu/SplatAnything', filename=name, local_dir=folder)
        print(f'Downloaded {name}: {Path(path).stat().st_size} bytes', flush=True)
    volume.commit()


@app.function(image=image, gpu='A100-80GB', volumes={volume_path: volume}, timeout=3600)
def run_v3(scene_name: str = "rig-four-pano"):
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scene_name):
        raise ValueError("Invalid scene name")
    import csv
    import os
    import subprocess
    import threading
    import uuid
    from datetime import datetime, timezone
    from pathlib import Path

    scene = Path(volume_path) / 'splatanything-v3' / 'inputs' / scene_name
    weights = Path(volume_path) / 'splatanything-v3' / 'weights'
    for path in (scene / 'prior_camera.json', weights / 'SplatAnything.ckpt', weights / 'worldmirror2.safetensors', weights / 'skyseg.onnx'):
        if not path.is_file():
            raise FileNotFoundError(path)
    out = Path(volume_path) / 'splatanything-v3' / 'runs' / uuid.uuid4().hex[:12]
    out.mkdir(parents=True)
    print(f'Run directory: {out}', flush=True)
    stop = threading.Event()
    def monitor():
        fields = 'utilization.gpu,utilization.memory,memory.used,memory.total,power.draw'
        with (out/'gpu_metrics.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    result = subprocess.run(['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=5)
                    writer.writerow([datetime.now(timezone.utc).isoformat(), *next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))])
                    f.flush()
                except (OSError, subprocess.SubprocessError, StopIteration) as exc:
                    print(f'GPU telemetry unavailable: {exc}', flush=True)
                    break
                stop.wait(1)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    cmd = ['python', '-u', f'{ROOT}/inference.py', '--input_path', str(scene), '--output_path', str(out),
           '--mode', 'pose', '--resolution', '756', '434', '--sky_seg', '--sky_onnx_path', str(weights/'skyseg.onnx'),
           '--ckpt_path', str(weights/'SplatAnything.ckpt'), '--geometry_ckpt_path', str(weights/'worldmirror2.safetensors')]
    env = {**os.environ, 'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
    try:
        with (out/'log.txt').open('w') as log:
            log.write(' '.join(cmd)+'\n');log.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                print(line, end='', flush=True);log.write(line);log.flush()
            code = proc.wait()
            if code:
                raise RuntimeError(f'Inference exited with status {code}; logs at {out}/log.txt')
    finally:
        stop.set();thread.join(timeout=10);volume.commit()
    print(f'Results: {out}', flush=True)
    return str(out)


@app.function(image=image, volumes={volume_path: volume}, cpu=8, timeout=1800)
def prepare_training_masks(run_id: str, scene_name: str = 'rig-eight-pano'):
    import json
    import re
    import sys
    from pathlib import Path
    import cv2
    import numpy as np
    from PIL import Image
    sys.path.insert(0, ROOT)
    from src.utils.sky_segmentation import SkySegmenter
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+', x) for x in (run_id, scene_name)):
        raise ValueError('Invalid run or scene name')
    run = Path(volume_path)/'splatanything-v3'/'runs'/run_id
    scene = run/scene_name
    inputs = Path(volume_path)/'splatanything-v3'/'inputs'/scene_name
    def intrinsics(path):
        data=json.loads(path.read_text())
        return {x['camera_id']:np.array(x['matrix']) for x in data['intrinsics']}
    orig=intrinsics(inputs/'prior_camera.json');processed=intrinsics(scene/'cameras.json')
    paths=sorted((scene/'rgb').glob('*.png'))
    if not paths or {x.stem for x in paths} != set(orig) or set(orig)!=set(processed):
        raise ValueError('Input and output cameras/RGB do not match')
    dst=run/'training_masks';dst.mkdir()
    sky=SkySegmenter(str(Path(volume_path)/'splatanything-v3'/'weights'/'skyseg.onnx'),device='cpu')
    for i,path in enumerate(paths):
        rgb=np.asarray(Image.open(path).convert('RGB'));h,w=rgb.shape[:2]
        validity=np.asarray(Image.open(inputs/'valid_masks'/path.name).convert('L'))
        k0,k1=orig[path.stem],processed[path.stem]
        yy,xx=np.indices((h,w),dtype=np.float32)
        x=((xx-k1[0,2])*(k0[0,0]/k1[0,0])+k0[0,2]).astype(np.float32)
        y=((yy-k1[1,2])*(k0[1,1]/k1[1,1])+k0[1,2]).astype(np.float32)
        valid=cv2.remap(validity,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>127
        sky_mask=sky.sky_mask(rgb)
        if sky_mask.mean()>.95: sky_mask[:]=False
        valid &= ~sky_mask
        Image.fromarray((valid*255).astype(np.uint8)).save(dst/path.name)
        if (i+1)%8==0:print(f'Prepared {i+1}/{len(paths)} RGB masks',flush=True)
    volume.commit();print(f'Masks ready: {dst}',flush=True)


@app.function(image=image, volumes={volume_path: volume}, cpu=8, timeout=1800)
def prepare_source_masks(run_id: str, scene_name: str = 'rig-eight-pano'):
    """Compute training masks at source resolution, without occupying a GPU."""
    import re,sys
    from pathlib import Path
    import numpy as np
    from PIL import Image
    sys.path.insert(0, ROOT)
    from src.utils.sky_segmentation import SkySegmenter
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+',x) for x in (run_id,scene_name)):
        raise ValueError('Invalid run or scene name')
    run=Path(volume_path)/'splatanything-v3'/'runs'/run_id
    inputs=Path(volume_path)/'splatanything-v3'/'inputs'/scene_name
    paths=sorted((inputs/'images').glob('*.png'))
    if not paths:raise ValueError('No source images')
    dst=run/'source_training_masks';dst.mkdir()
    sky=SkySegmenter(str(Path(volume_path)/'splatanything-v3'/'weights'/'skyseg.onnx'),device='cpu')
    for i,path in enumerate(paths):
        rgb=np.asarray(Image.open(path).convert('RGB'))
        valid=np.asarray(Image.open(inputs/'valid_masks'/path.name).convert('L'))>127
        if valid.shape!=rgb.shape[:2]:raise ValueError(f'Mask dimensions differ for {path.name}')
        sky_mask=sky.sky_mask(rgb)
        if sky_mask.mean()>.95 and scene_name != 'pano24-four':sky_mask[:]=False
        Image.fromarray(((valid & ~sky_mask)*255).astype(np.uint8)).save(dst/path.name)
        if (i+1)%8==0:print(f'Prepared {i+1}/{len(paths)} source masks',flush=True)
    volume.commit();print(f'Source masks ready: {dst}',flush=True)


@app.function(image=image.add_local_file('probe_v3_fusion.py','/opt/streetwalk/probe_v3_fusion.py'),
              gpu='A100-80GB', volumes={volume_path: volume}, timeout=3600)
def probe_fusion():
    import csv,os,subprocess,threading
    from pathlib import Path
    from datetime import datetime,timezone
    run=Path(volume_path)/'splatanything-v3'/'runs'/'64bed58256d1'
    scene=Path(volume_path)/'splatanything-v3'/'inputs'/'rig-eight-pano'
    weights=Path(volume_path)/'splatanything-v3'/'weights';out=run/'fusion-probe'
    if out.exists():raise ValueError('Fusion probe output already exists')
    out.mkdir();stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
                    writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(p.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration):break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    cmd=['python','-u','/opt/streetwalk/probe_v3_fusion.py','--scene',str(scene),'--out',str(out),'--weights',str(weights),'--valid-masks',str(run/'training_masks'),'--metric-scale','25.09541459660969']
    try:
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            code=proc.wait()
            if code:raise RuntimeError(f'Fusion probe failed with exit code {code}; see {out}/log.txt')
    finally:
        stop.set();thread.join(timeout=10);volume.commit()
    print(f'Fusion comparison ready: {out}',flush=True)


@app.function(image=image.add_local_file('probe_v3_selective.py','/opt/streetwalk/probe_v3_selective.py'),
              gpu='A100-80GB', volumes={volume_path: volume}, timeout=3600)
def probe_selective_fusion():
    import csv,os,subprocess,threading
    from pathlib import Path
    from datetime import datetime,timezone
    run=Path(volume_path)/'splatanything-v3'/'runs'/'64bed58256d1'
    scene=Path(volume_path)/'splatanything-v3'/'inputs'/'rig-eight-pano'
    weights=Path(volume_path)/'splatanything-v3'/'weights';out=run/'fusion-selective'
    if out.exists():raise ValueError('Selective fusion output already exists')
    out.mkdir();stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
                    writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(p.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration):break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    cmd=['python','-u','/opt/streetwalk/probe_v3_selective.py','--scene',str(scene),'--out',str(out),'--weights',str(weights),'--valid-masks',str(run/'training_masks'),'--metric-scale','25.09541459660969']
    try:
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            code=proc.wait()
            if code:raise RuntimeError(f'Selective fusion failed with exit code {code}; see {out}/log.txt')
    finally:
        stop.set();thread.join(timeout=10);volume.commit()
    print(f'Selective fusion ready: {out}',flush=True)


@app.function(image=image.add_local_file('probe_v3_consensus.py','/opt/streetwalk/probe_v3_consensus.py'),
              gpu='A100-80GB', volumes={volume_path: volume}, timeout=3600)
def probe_depth_consensus():
    import csv,os,subprocess,threading
    from pathlib import Path
    from datetime import datetime,timezone
    run=Path(volume_path)/'splatanything-v3'/'runs'/'64bed58256d1'
    scene=Path(volume_path)/'splatanything-v3'/'inputs'/'rig-eight-pano'
    weights=Path(volume_path)/'splatanything-v3'/'weights';out=run/'fusion-consensus'
    if out.exists():raise ValueError('Depth consensus output already exists')
    out.mkdir();stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
                    writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(p.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration):break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    cmd=['python','-u','/opt/streetwalk/probe_v3_consensus.py','--scene',str(scene),'--out',str(out),'--weights',str(weights),'--valid-masks',str(run/'training_masks'),'--metric-scale','25.09541459660969']
    try:
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            code=proc.wait()
            if code:raise RuntimeError(f'Depth consensus failed with exit code {code}; see {out}/log.txt')
    finally:
        stop.set();thread.join(timeout=10);volume.commit()
    print(f'Depth consensus ready: {out}',flush=True)


@app.function(image=image, volumes={volume_path:volume}, cpu=8, timeout=1800)
def prepare_pano24_masks_v2(scene_name: str = "pano24-four", expected_views: int = 96):
    """Precompute sky and nadir masks on CPU using the exact v3 crop geometry."""
    import json,sys,re
    from pathlib import Path
    import numpy as np
    from PIL import Image
    if not re.fullmatch(r'[A-Za-z0-9_-]+',scene_name) or expected_views < 1: raise ValueError('Invalid scene or view count')
    sys.path.insert(0,ROOT)
    from src.utils.scene_io import preprocess_view
    from src.utils.sky_segmentation import SkySegmenter
    src=Path(volume_path)/'splatanything-v3/inputs'/scene_name;dst=Path(volume_path)/'splatanything-v3/preprocessed'/(scene_name+'-756-v2')
    if dst.exists():raise ValueError('Mask cache already exists')
    (dst/'sky').mkdir(parents=True);(dst/'valid').mkdir()
    ks={x['camera_id']:np.array(x['matrix']) for x in json.loads((src/'prior_camera.json').read_text())['intrinsics']}
    paths=sorted((src/'images').glob('*.png'))
    if len(paths)!=expected_views or set(ks)!={p.stem for p in paths}:raise ValueError('Unexpected number of matched views')
    segmenter=SkySegmenter(str(Path(volume_path)/'splatanything-v3/weights/skyseg.onnx'),device='cpu')
    for i,path in enumerate(paths):
        with Image.open(src/'valid_masks'/path.name) as m:valid=np.asarray(m.convert('L'),dtype=np.float32)/255
        with Image.open(path) as im:img,k,mask=preprocess_view(im,ks[path.stem],(756,756),depthmap=valid)
        rgb=(img.permute(1,2,0).numpy()*255).astype(np.uint8)
        sky=segmenter.sky_mask(rgb)
        Image.fromarray((sky*255).astype(np.uint8)).save(dst/'sky'/path.name)
        Image.fromarray(((mask.numpy()>.5)*255).astype(np.uint8)).save(dst/'valid'/path.name)
        if (i+1)%8==0:print(f'Masks prepared: {i+1}/{len(paths)}',flush=True)
    volume.commit();print(f'Mask cache: {dst}',flush=True)


@app.function(image=image.add_local_file('run_pano24_v3.py','/opt/streetwalk/run_pano24_v3.py'),gpu='A100-80GB',volumes={volume_path:volume},timeout=3600)
def run_pano24(scene_name: str = 'pano24-four'):
    import csv,os,re,subprocess,threading,uuid
    if not re.fullmatch(r'[A-Za-z0-9_-]+',scene_name):raise ValueError('Invalid scene name')
    from pathlib import Path
    from datetime import datetime,timezone
    root=Path(volume_path)/'splatanything-v3';scene=root/'inputs'/scene_name;cache=root/'preprocessed'/(scene_name+'-756-v2');weights=root/'weights';out=root/'runs'/uuid.uuid4().hex[:12]
    for p in [scene/'prior_camera.json',cache/'sky',cache/'valid',weights/'SplatAnything.ckpt',weights/'worldmirror2.safetensors']:
        if not p.exists():raise FileNotFoundError(p)
    out.mkdir();print(f'Run directory: {out}',flush=True);stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);writer.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except (OSError,subprocess.SubprocessError,StopIteration) as exc:print(f'Telemetry error: {exc}',flush=True);break
                stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    cmd=['python','-u','/opt/streetwalk/run_pano24_v3.py','--scene',str(scene),'--cache',str(cache),'--out',str(out),'--weights',str(weights)]
    try:
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            if proc.wait()!=0:raise RuntimeError(f'Inference failed; inspect {out}/log.txt')
    finally:
        stop.set();thread.join(timeout=10);volume.commit()
    print(f'Results: {out}',flush=True)

@app.function(image=image.add_local_file('probe_pano24_lamp.py','/opt/streetwalk/probe_pano24_lamp.py').add_local_file('run_pano24_v3.py','/opt/streetwalk/run_pano24_v3.py'),gpu='A100-80GB',volumes={volume_path:volume},timeout=3600)
def probe_lamp():
    import csv,os,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    root=Path(volume_path)/'splatanything-v3';out=root/'runs/98bc69afa2be/lamp-provenance'
    if out.exists():raise ValueError('Output already exists')
    out.mkdir();stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    cmd=['python','-u','/opt/streetwalk/probe_pano24_lamp.py','--scene',str(root/'inputs/pano24-four'),'--cache',str(root/'preprocessed/pano24-four-756-v2'),'--weights',str(root/'weights'),'--out',str(out)]
    try:
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
            for line in proc.stdout: print(line,end='',flush=True);log.write(line);log.flush()
            if proc.wait():raise RuntimeError('Lamp provenance probe failed')
    finally:stop.set();t.join(timeout=10);volume.commit()

@app.function(image=image.add_local_file('probe_lamp_consensus.py','/opt/streetwalk/probe_lamp_consensus.py').add_local_file('run_pano24_v3.py','/opt/streetwalk/run_pano24_v3.py'),gpu='A100-80GB',volumes={volume_path:volume},timeout=3600)
def lamp_consensus():
    import csv,os,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    root=Path(volume_path)/'splatanything-v3';out=root/'runs/98bc69afa2be/lamp-consensus'
    if out.exists():raise ValueError('Output already exists')
    out.mkdir();stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    cmd=['python','-u','/opt/streetwalk/probe_lamp_consensus.py','--scene',str(root/'inputs/pano24-four'),'--cache',str(root/'preprocessed/pano24-four-756-v2'),'--weights',str(root/'weights'),'--out',str(out)]
    try:
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
            for line in proc.stdout: print(line,end='',flush=True);log.write(line);log.flush()
            if proc.wait():raise RuntimeError('Lamp consensus probe failed')
    finally:stop.set();t.join(timeout=10);volume.commit()
