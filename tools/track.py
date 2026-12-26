"""MediaPipe Face Landmarker on every frame, inside a rough ROI around the tracked person. Raw output -> work/track_raw.json"""
import cv2, json, sys, numpy as np, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from pathlib import Path
R=Path(__file__).resolve().parent.parent
FPS=24000/1001
def run(chunk):
    opt=vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(R/'work/face_landmarker.task')),
        running_mode=vision.RunningMode.IMAGE,num_faces=1,min_face_detection_confidence=.3,min_face_presence_confidence=.3,
        output_facial_transformation_matrixes=True,output_face_blendshapes=True)
    lm=vision.FaceLandmarker.create_from_options(opt)
    out=[]; prev=None
    for i,f in chunk:
        im=cv2.imread(str(f)); H,W=im.shape[:2]; t=i/FPS
        rois=[]
        if prev is not None:
            cx,cy,s=prev; rois.append((cx-s,cy-s,cx+s,cy+s))
        x0=1520+32*t; rois.append((x0,560,x0+1000,1260))
        got=None
        for r in rois:
            a,b,c,d=[int(max(0,v)) for v in r]; crop=im[b:d,a:c]
            res=lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).copy()))
            if res.face_landmarks:
                h,w=crop.shape[:2]
                p=np.array([[(q.x*w+a)/W,(q.y*h+b)/H] for q in res.face_landmarks[0]])
                bs={c.category_name:round(c.score,3) for c in res.face_blendshapes[0] if 'eye' in c.category_name}
                got=(p,bs,res.facial_transformation_matrixes[0].tolist()); break
        if got:
            p=got[0]; px=p*[W,H]; mn,mx=px.min(0),px.max(0); c=(mn+mx)/2; prev=(c[0],c[1],max(mx-mn)*1.0)
            out.append(dict(i=i,t=round(t,4),ok=True,pts=np.round(p,5).tolist(),bs=got[1],mat=got[2]))
        else:
            prev=None; out.append(dict(i=i,t=round(t,4),ok=False))
    return out

if __name__=='__main__':
    from multiprocessing import get_context
    files=list(enumerate(sorted((R/'work/dense').glob('*.jpg'))))
    n=4; k=-(-len(files)//n)
    with get_context('spawn').Pool(n) as p: out=sum(p.map(run,[files[j:j+k] for j in range(0,len(files),k)]),[])
    json.dump(out,open(R/'work/track_raw.json','w'))
    print(len(out),'frames; lost:',[o['i'] for o in out if not o['ok']])
