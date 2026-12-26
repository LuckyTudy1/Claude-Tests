import cv2, json, sys, numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent.parent
raw=json.load(open(R/'work/track_raw.json')); n=len(raw); ok=[o['i'] for o in raw if o['ok']]
e=np.array([np.mean([o['pts'][k] for k in (33,133,362,263)],0) for o in raw if o['ok']])*[3840,2160]
E=np.stack([np.interp(range(n),ok,e[:,k]) for k in (0,1)],1)
g=(np.linspace(0,1,256)**(1/1.5)*255).astype('uint8'); out=sys.argv[1]; z=float(sys.argv[2]); ids=list(map(int,sys.argv[3:])); W,H=820,600; cs=[]
for i in ids:
    x,y=E[i]; M=np.array([[z,0,W/2-x*z],[0,z,H*.4-y*z]]); c=cv2.LUT(cv2.warpAffine(cv2.imread(str(R/f'work/dense/{i:04d}.jpg')),M,(W,H),flags=cv2.INTER_LANCZOS4),g)
    cv2.putText(c,f'f{i} {i*1001/24000:.2f}s',(8,28),0,.8,(0,255,255),2,16); cs.append(c)
if len(cs)%2: cs.append(np.zeros_like(cs[0]))
cv2.imwrite(str(R/f'work/sheets/{out}.jpg'),np.vstack([np.hstack(cs[j:j+2]) for j in range(0,len(cs),2)]),[1,92])
