"""Track the point between the man's eyes on every frame, only so the target marker can stick to him."""
import cv2, json, numpy as np, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from pathlib import Path
R=Path(__file__).resolve().parent.parent
def run(chunk):
    lm=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(R/'work/face_landmarker.task')),num_faces=1,min_face_detection_confidence=.25,min_face_presence_confidence=.25))
    out=[]
    for i in chunk:
        im=cv2.imread(str(R/f'work/dense/{i:04d}.jpg')); H,W=im.shape[:2]; a=int(W*.62); b=0; c=im[b:int(H*.62),a:]
        c=cv2.copyMakeBorder(c,0,0,0,500,cv2.BORDER_CONSTANT); c=cv2.convertScaleAbs(c,alpha=1.4,beta=8)
        r=lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(c,cv2.COLOR_BGR2RGB).copy()))
        if r.face_landmarks:
            L=r.face_landmarks[0]; h,w=c.shape[:2]; p=np.mean([[(L[k].x*w+a)/W,(L[k].y*h+b)/H] for k in (168,33,133)],0); out.append((i,*np.round(p,5).tolist()))
    return out
if __name__=='__main__':
    from multiprocessing import get_context
    n=375
    with get_context('spawn').Pool(4) as p: o=sum(p.map(run,[list(range(j,min(n,j+94))) for j in range(0,n,94)]),[])
    json.dump(o,open(R/'work/him_raw.json','w')); g=json.load(open(R/'work/gaze.json')); d={i:(x,y) for i,x,y in o}
    print(len(o),'of',n,'missing',[i for i in range(n) if i not in d])
    for f in g['frames']:
        if f['target']=='his face':
            k=round(f['t']*24000/1001); print(k,f['point'],[round(v,3) for v in d[k]] if k in d else None)
