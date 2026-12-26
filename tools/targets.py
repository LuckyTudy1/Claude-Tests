"""Per-frame target tracks. Motion comes from landmarks / optical flow; position is fitted to the hand-marked points in gaze.json."""
import json, numpy as np, cv2
from pathlib import Path
from scipy.signal import savgol_filter
R=Path(__file__).resolve().parent.parent; N=375; FPS=24000/1001
g=json.load(open(R/'work/gaze.json')); V=np.memmap(R/'work/src4k.raw',np.uint8,'r',shape=(N,2160,3840,3))
gray={}
def G(i):
    if i not in gray: gray[i]=cv2.cvtColor(cv2.resize(V[i],(1920,1080),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    return gray[i]
def step(a,b,p,r):
    m=np.zeros((1080,1920),np.uint8); cv2.ellipse(m,(int(p[0]),int(p[1])),r,0,0,360,255,-1)
    q=cv2.goodFeaturesToTrack(G(a),60,.01,4,mask=m)
    if q is None: return np.zeros(2)
    q2,s,_=cv2.calcOpticalFlowPyrLK(G(a),G(b),q,None,winSize=(25,25),maxLevel=3)
    q3,s2,_=cv2.calcOpticalFlowPyrLK(G(b),G(a),q2,None,winSize=(25,25),maxLevel=3)
    ok=(s.ravel()==1)&(s2.ravel()==1)&(np.linalg.norm(q3-q,axis=2).ravel()<1)
    return np.median((q2-q)[ok].reshape(-1,2),0) if ok.sum()>4 else np.zeros(2)
def walk(i0,p0,i1,r):
    P={i0:np.array(p0,float)}; d=1 if i1>i0 else -1
    for i in range(i0,i1,d): P[i+d]=P[i]+step(i,i+d,P[i],r)
    return P
S2=np.array([1920,1080.])
# his face
him={i:np.array([x,y])*S2 for i,x,y in json.load(open(R/'work/him_raw.json'))}
ks=sorted(him)
for a,b in zip(ks,ks[1:]):
    if b-a>1:
        F=walk(a,him[a],b,(55,70)); B=walk(b,him[b],a,(55,70))
        for i in range(a+1,b): w=(i-a)/(b-a); him[i]=F[i]*(1-w)+B[i]*w
for i in range(ks[-1]+1,N): him[i]=him[ks[-1]]
him=savgol_filter(np.array([him[i] for i in range(N)]),11,2,axis=0)
marks=[(min(N-1,round(f['t']*FPS)),f['target'],np.array(f['point'])*S2) for f in g['frames'] if f['point']]
T=np.full((N,2),np.nan)
for s in g['segments']:
    if s['state']!='visible': continue
    a,b=s['from'],s['to']; near=[(k,p) for k,t,p in marks if t==s['target'] and a-4<=k<=b+4]
    if s['target']=='his face': D={i:him[i] for i in range(max(0,a-4),min(N,b+5))}
    else:
        r=(75,45) if s['target']=='his plate' else (42,48); k0,p0=near[len(near)//2]
        D={**walk(k0,p0,a,r),**walk(k0,p0,b,r)}
    if s['target']=='his face': near=[(k,p) for k,t,p in marks if t=='his face' and a-30<=k<=b+30]; res=np.array([p-him[k] for k,p in near]); D={i:D[i]+res.mean(0) for i in D}
    else:
        near=[(k,p) for k,p in near if k in D]; res=np.array([p-D[k] for k,p in near]); K=np.array([k for k,_ in near],float)
        deg=min(2 if b-a>20 else 0,len(near)-1); c=[np.polyfit(K-a,res[:,j],deg) for j in (0,1)]
        D={i:D[i]+np.array([np.polyval(c[0],i-a),np.polyval(c[1],i-a)]) for i in D}
    X=np.array([D[i] for i in range(a,b+1)])
    if len(X)>=9: X=savgol_filter(X,9,2,axis=0)
    T[a:b+1]=X
    e=[np.linalg.norm(T[k]-p) for k,p in near if a<=k<=b]; print(s['target'],a,b,'max dist to my marks px',np.round(max(e),1) if e else '-')
json.dump(np.where(np.isnan(T),None,np.round(T/S2,5)).tolist(),open(R/'work/targets.json','w'))
