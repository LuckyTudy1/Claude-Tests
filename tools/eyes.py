"""Viewing aid: enlarged eye strip for every source frame, 24 per sheet."""
import cv2, json, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent.parent; FPS=24000/1001
raw=json.load(open(R/'work/track_raw.json')); n=len(raw); ok=[o['i'] for o in raw if o['ok']]
e=np.array([np.mean([o['pts'][k] for k in (33,133,362,263)],0) for o in raw if o['ok']])*[3840,2160]
E=np.stack([np.interp(range(n),ok,e[:,k]) for k in (0,1)],1)
g=(np.linspace(0,1,256)**(1/1.6)*255).astype('uint8'); W,H=560,230; z=1.9
def cell(i):
    im=cv2.imread(str(R/f'work/dense/{i:04d}.jpg')); x,y=E[i]
    M=np.array([[z,0,W/2-x*z],[0,z,H/2-y*z]]); c=cv2.LUT(cv2.warpAffine(im,M,(W,H),flags=cv2.INTER_CUBIC),g)
    s=f'f{i} {i/FPS:.2f}'; cv2.putText(c,s,(6,22),0,.65,(0,0,0),5,16); cv2.putText(c,s,(6,22),0,.65,(0,255,255),2,16)
    cv2.rectangle(c,(0,0),(W-1,H-1),(60,60,60),1); return c
with ThreadPoolExecutor(4) as p: cs=list(p.map(cell,range(n)))
while len(cs)%24: cs.append(np.zeros((H,W,3),'uint8'))
for s in range(0,len(cs),24): cv2.imwrite(str(R/f'work/sheets/e{s//24:02d}.jpg'),np.vstack([np.hstack(cs[s+j:s+j+3]) for j in range(0,24,3)]),[1,90])
print(len(cs)//24)
