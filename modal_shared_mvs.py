"""COLMAP dense stereo on Modal using saved Streetwalk fixed-rig cameras."""
import modal
app=modal.App('streetwalk-shared-mvs');vol=modal.Volume.from_name('streetwalk-data',create_if_missing=True)
image=(modal.Image.from_registry('nvidia/cuda:12.6.3-runtime-ubuntu22.04',add_python='3.11')
 .apt_install('libgl1','libglib2.0-0','libsm6','libxext6','libxrender1')
 .pip_install('pycolmap-cuda12==4.2.1','numpy<2')
 .add_local_file('shared_mvs.py','/opt/streetwalk/shared_mvs.py'))
@app.function(image=image,gpu='A100-80GB',volumes={'/vol':vol},cpu=8,memory=32768,timeout=3600)
def run():
    import csv,os,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    out=Path('/vol/shared-mvs/eight-pano-lamp-v2')
    if out.exists():raise ValueError('Output already exists')
    out.mkdir(parents=True);stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error:',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    cmd=['python','-u','/opt/streetwalk/shared_mvs.py','--input','/vol/shared-mvs/eight-pano-input','--output',str(out/'dense')]
    try:
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'QT_QPA_PLATFORM':'offscreen'})
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            if proc.wait():raise RuntimeError('Dense stereo failed; see log')
    finally:stop.set();t.join(timeout=10);vol.commit()

@app.function(image=image,volumes={'/vol':vol},cpu=8,memory=32768,timeout=1200)
def fuse():
    import pycolmap as pc
    from pathlib import Path
    path=Path('/vol/shared-mvs/eight-pano-lamp-v2/dense');opt=pc.StereoFusionOptions();opt.num_threads=8;opt.min_num_pixels=3
    try:pc.stereo_fusion(path/'fused.ply',path,input_type='geometric',options=opt,output_type='ply')
    finally:vol.commit()

@app.function(image=image,gpu='A100-80GB',volumes={'/vol':vol},cpu=8,memory=32768,timeout=3600)
def run_rig12():
    import csv,os,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    out=Path('/vol/shared-mvs/sam-rig12-dense-v1')
    if out.exists():raise ValueError('Output already exists')
    out.mkdir(parents=True);stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error:',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    cmd=['python','-u','/opt/streetwalk/shared_mvs.py','--input','/vol/shared-mvs/sam-rig12-input','--output',str(out/'dense'),'--headings','02,03,04,05,06','--max-size','1022','--min-sources','1','--mask-path','/vol/shared-mvs/sam-rig12-input/masks']
    try:
        with (out/'log.txt').open('w') as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'QT_QPA_PLATFORM':'offscreen'})
            for line in proc.stdout:
                log.write(line);log.flush()
                if any(x in line for x in ('Processing view','Configured reference','Running PatchMatch','Running geometric fusion','Number of fused points','Finished','Error','Traceback')):print(line,end='',flush=True)
            if proc.wait():raise RuntimeError('Dense stereo failed; see log')
    finally:stop.set();t.join(timeout=10);vol.commit()

@app.function(image=image,gpu='A100-80GB',volumes={'/vol':vol},cpu=8,memory=32768,timeout=1200)
def rerun_lamp_pair():
    import csv,shutil,subprocess,threading
    from datetime import datetime,timezone
    from pathlib import Path
    import pycolmap as pc
    src=Path('/vol/shared-mvs/sam-rig12-dense-v1/dense');out=Path('/vol/shared-mvs/sam-rig12-lamp-pair-v1')
    if out.exists():raise ValueError('Output already exists')
    out.mkdir();stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error:',e,flush=True);break
                stop.wait(1)
    t=threading.Thread(target=monitor,daemon=True);t.start()
    try:
        dense=out/'dense';shutil.copytree(src,dense)
        ref='cam03/frame0002.png';source='cam05/frame0003.png'
        for folder in ['depth_maps','normal_maps','consistency_graphs']:
            for suffix in ['photometric.bin','geometric.bin']:
                p=dense/'stereo'/folder/(ref+'.'+suffix)
                if p.exists():p.unlink()
        cfg=out/'lamp-patch-match.cfg';cfg.write_text(ref+'\n'+source+'\n')
        opts=pc.PatchMatchOptions();opts.max_image_size=1022;opts.gpu_index='0';opts.geom_consistency=True;opts.filter_min_num_consistent=1;opts.num_threads=8
        print('Stereo reference',ref,'source',source,flush=True)
        pc.patch_match_stereo(dense,options=opts,config_path=cfg)
        print('Lamp-pair depth complete',flush=True)
    finally:stop.set();t.join(timeout=10);vol.commit()
