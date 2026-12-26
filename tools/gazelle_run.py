"""Optional comparison: Gaze-LLE on the same frames. Runs after gaze.json is locked and never writes to it.
usage (own venv): gazelle_run.py <gazelle repo> <dinov2 repo> <gazelle.pt> <dinov2.pth>"""
import sys, json, time, numpy as np, cv2, torch
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parent.parent; gz,dn,ck,bk=sys.argv[1:5]; torch.set_num_threads(4)
load=torch.hub.load
def local(repo,name,*a,**k):                 # backbone from the local clone instead of a second download
    assert repo=='facebookresearch/dinov2'; m=load(dn,name,source='local',pretrained=False); m.load_state_dict(torch.load(bk,map_location='cpu',weights_only=True)); return m
torch.hub.load=local; torch.hub.load_state_dict_from_url=lambda u,*a,**k:torch.load(ck,map_location='cpu',weights_only=True)
sys.path.insert(0,gz)
from gazelle.model import get_gazelle_model
model,tf=get_gazelle_model('gazelle_dinov2_vitb14_inout'); model.load_gazelle_state_dict(torch.hub.load_state_dict_from_url('')); model.eval()
box=json.load(open(R/'work/head_boxes.json')); out=[]; t0=time.time()
with torch.inference_mode():
    for i in range(0,375,5):
        ids=list(range(i,min(375,i+5))); ims=torch.stack([tf(Image.fromarray(cv2.cvtColor(cv2.imread(str(R/f'work/dense/{j:04d}.jpg'),cv2.IMREAD_REDUCED_COLOR_2),cv2.COLOR_BGR2RGB))) for j in ids])
        o=model({'images':ims,'bboxes':[[tuple(box[j])] for j in ids]})
        for j,h,io in zip(ids,o['heatmap'],o['inout']):
            h=h[0].numpy(); y,x=np.unravel_index(h.argmax(),h.shape); ys,xs=np.mgrid[max(0,y-2):min(64,y+3),max(0,x-2):min(64,x+3)]; w=h[ys,xs]**2
            out.append({'i':j,'x':float((w*(xs+.5)).sum()/w.sum()/64),'y':float((w*(ys+.5)).sum()/w.sum()/64),'peak':float(h.max()),'inout':float(io[0])})
        if i%50==0: print(i,round(time.time()-t0,1),out[-1],flush=True)
json.dump(out,open(R/'work/gazelle_raw.json','w'))
