import json,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0,'/opt/Difix3D/src')
from pipeline_difix import DifixPipeline
out=Path('/vol/splatanything-v3/runs/98bc69afa2be/difix-experiment')
records=json.loads((out/'views.json').read_text())
for model in ('difix','difix_ref'):
    print('Loading',model,flush=True)
    pipe=DifixPipeline.from_pretrained('/vol/difix-models/'+model,trust_remote_code=True,torch_dtype=torch.float32).to('cuda')
    for rec in records:
        name=rec['name']
        if (out/(name+'_'+model+'.png')).exists():
            print('Already finished',name,model,flush=True);continue
        inp=Image.open(out/(name+'_render.png')).convert('RGB'); ref=Image.open(out/(name+'_reference.png')).convert('RGB')
        torch.manual_seed(42); start=time.monotonic()
        with torch.inference_mode():
            kwargs={'ref_image':ref} if model=='difix_ref' else {}
            image=pipe('remove degradation',image=inp,num_inference_steps=1,timesteps=[199],guidance_scale=0.0,**kwargs).images[0]
        image.save(out/(name+'_'+model+'.png'))
        if rec['kind']=='source':
            target=np.asarray(ref,dtype=np.float32)/255
            a=np.asarray(inp,dtype=np.float32)/255;b=np.asarray(image.resize(ref.size),dtype=np.float32)/255
            mask=np.asarray(Image.open(out/(name+'_alpha.png'))) > 230
            rec[model+'_source_l1']={'input':float(np.abs(a-target)[mask].mean()),'output':float(np.abs(b-target)[mask].mean()),'coverage':float(mask.mean())}
        print(name,model,'seconds',round(time.monotonic()-start,2),flush=True)
        (out/'views.json').write_text(json.dumps(records,indent=2))
    del pipe;torch.cuda.empty_cache()
