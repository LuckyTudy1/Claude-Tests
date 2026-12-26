"""Viewing aids only: timestamped full frame (with 0-1 rulers) + enlarged face crop. No gaze info is computed or shown.
usage: sheets.py 4fps | sheets.py dense START END [STEP]"""
import cv2, json, sys, numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent.parent; FPS=24000/1001
raw=json.load(open(R/'work/track_raw.json')); n=len(raw)
ok=[o['i'] for o in raw if o['ok']]
box=np.array([[*(np.min(o['pts'],0)),*(np.max(o['pts'],0))] for o in raw if o['ok']])
B=np.stack([np.interp(range(n),ok,box[:,k]) for k in range(4)],1)*[3840,2160,3840,2160]
def load(i): return cv2.imread(str(R/f'work/dense/{i:04d}.jpg'))
def txt(im,s,p,sc=.8,c=(0,255,255)):
    cv2.putText(im,s,p,0,sc,(0,0,0),5,cv2.LINE_AA); cv2.putText(im,s,p,0,sc,c,2,cv2.LINE_AA)
g=(np.linspace(0,1,256)**(1/1.4)*255).astype('uint8')
def crop(im,i,k,w,h,dy=0):
    x0,y0,x1,y1=B[i]; cx,cy=(x0+x1)/2,(y0+y1)/2+dy*(y1-y0); s=(y1-y0)*k; a=s*w/h
    M=np.array([[w/a,0,w/2-cx*w/a],[0,h/s,h/2-cy*h/s]]); return cv2.LUT(cv2.warpAffine(im,M,(w,h),flags=cv2.INTER_CUBIC),g)
def full(im,w,h):
    f=cv2.LUT(cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA),g)
    for k in range(1,10):
        x=int(w*k/10); y=int(h*k/10)
        cv2.line(f,(x,h-12),(x,h),(255,255,0),1); cv2.line(f,(0,y),(12,y),(255,255,0),1)
        cv2.putText(f,f'.{k}',(x-8,h-16),0,.45,(255,255,0),1,cv2.LINE_AA); cv2.putText(f,f'.{k}',(15,y+5),0,.45,(255,255,0),1,cv2.LINE_AA)
    return f
if sys.argv[1]=='4fps':
    D=R/'work/frames_4fps'; rows=[]; S=0
    ts=[k*.25 for k in range(63)]
    for k,t in enumerate(ts):
        i=min(n-1,round(t*FPS)); im=load(i)
        a=full(im,1060,596); c=crop(im,i,1.45,596,596)
        txt(a,f't={t:.2f}  f{i}',(30,34)); cv2.imwrite(str(D/f't{t:05.2f}_full.jpg'),a); cv2.imwrite(str(D/f't{t:05.2f}_face.jpg'),c)
        rows.append(np.hstack([a,c]))
        if len(rows)==3 or k==len(ts)-1:
            cv2.imwrite(str(R/f'work/sheets/s{S:02d}.jpg'),np.vstack(rows),[1,90]); rows=[]; S+=1
    print(S,'sheets')
else:
    a,b=int(sys.argv[2]),int(sys.argv[3]); st=int(sys.argv[4]) if len(sys.argv)>4 else 1
    cells=[]
    for i in range(a,b+1,st):
        c=crop(load(i),i,.62,560,330,-.18); txt(c,f'f{i} {i/FPS:.3f}',(8,28)); cells.append(c)
    while len(cells)%3: cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(R/f'work/sheets/d_{a:04d}.jpg'),np.vstack([np.hstack(cells[j:j+3]) for j in range(0,len(cells),3)]),[1,92])
