"""Use the project's SAM 3 pipeline to create panorama validity masks on Modal."""
import os
import modal
if modal.is_local():
    from dotenv import load_dotenv
    load_dotenv('.env')
    from modal_difix import difix_image
    token=os.getenv('HF_TOKEN') or os.getenv('HUGGING_FACE_HUB_TOKEN')
    if not token:raise RuntimeError('Project Hugging Face token is missing')
    auth=modal.Secret.from_dict({'HF_TOKEN':token})
else:
    difix_image=modal.Image.debian_slim()
    auth=modal.Secret.from_dict({'HF_TOKEN':'runtime-placeholder'})
app=modal.App('streetwalk-sam-masks');vol=modal.Volume.from_name('streetwalk-data',create_if_missing=True)
fetch_image=modal.Image.debian_slim(python_version='3.11').pip_install('huggingface_hub>=0.34')
sam_image=(difix_image.pip_install('transformers==5.2.0','opencv-python-headless<4.12','python-dotenv')
           .add_local_file('remove_distractors.py','/opt/streetwalk/remove_distractors.py'))
@app.function(image=fetch_image,volumes={'/vol':vol},secrets=[auth],timeout=3600)
def fetch():
    import os
    from huggingface_hub import snapshot_download
    snapshot_download('facebook/sam3',revision='3c879f39826c281e95690f02c7821c4de09afae7',local_dir='/vol/sam-masks/sam3',token=os.environ['HF_TOKEN'],ignore_patterns=['sam3.pt','*.bin'])
    vol.commit();print('SAM 3 weights ready',flush=True)
@app.function(image=sam_image,gpu='A100-80GB',volumes={'/vol':vol},secrets=[auth],timeout=1800)
def segment():
    import csv,json,os,subprocess,sys,threading
    from datetime import datetime,timezone
    from pathlib import Path
    from PIL import Image
    import numpy as np
    sys.path.insert(0,'/opt/streetwalk');os.environ['SAM_MODEL']='/vol/sam-masks/sam3'
    from remove_distractors import dynamic_validity_mask
    root=Path('/vol/sam-masks');src=root/'input-four';out=root/'output-four'
    if out.exists():raise ValueError('SAM output already exists')
    out.mkdir();stop=threading.Event()
    def monitor():
        with (out/'gpu_metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_utc','gpu_util_pct','memory_controller_util_pct','memory_used_mib','memory_total_mib','power_w'])
            while not stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True);w.writerow([datetime.now(timezone.utc).isoformat(),*next(csv.reader(r.stdout.splitlines(),skipinitialspace=True))]);f.flush()
                except Exception as e:print('Telemetry error',e,flush=True);break
                stop.wait(1)
    th=threading.Thread(target=monitor,daemon=True);th.start();report=[]
    try:
        for row in json.loads((src/'manifest.json').read_text()):
            path=src/row['name'];im=Image.open(path).convert('RGB');mask=dynamic_validity_mask(im);frac=float((np.asarray(mask)<128).mean());mask.save(out/(path.stem+'.png'));report.append({'image':path.name,'masked_fraction':frac});print('Segmented',path.name,'masked fraction',round(frac,4),flush=True)
        (out/'report.json').write_text(json.dumps(report,indent=2))
    finally:stop.set();th.join(timeout=10);vol.commit()
