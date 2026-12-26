"""Layout checks over every output frame: chip over her face or his face, points out of panel, jitter."""
import sys, numpy as np; sys.path.insert(0,'tools'); import hud
from collections import defaultdict
rec=[]; ch=hud.chip
def spy(im,s,num,x,y,c,al,k,align='l'):
    b=ch(im,s,num,x,y,c,al,k,align); rec.append((s,b,al)); return b
hud.chip=spy
def runs(a):
    o=[]; 
    for v in a:
        if o and v-o[-1][1]<=1: o[-1][1]=v
        else: o.append([v,v])
    return o
for mode in 'hv':
    size=(1920,1080) if mode=='h' else (1080,hud.SHH); bad=defaultdict(list); pos=[]
    for n,(f,rep) in enumerate(hud.SEQ):
        got={}
        # take the real view from the frame function, but skip pixel work
        def fake(f_,view,out,interp=None): got.setdefault('v',view); return np.zeros((out[1],out[0],3),np.uint8)
        g,hud.grab=hud.grab,fake; gl,hud.glow=hud.glow,lambda *a:None; rec.clear(); hud.FR[mode](n); hud.grab=g; hud.glow=gl
        v=got['v']; s=size[0]/v[2]; q=lambda p:(np.asarray(p,float)-v[:2])*s; i=int(round(f)); e0,e1=q(hud.at(hud.E0,f)),q(hud.at(hud.E1,f)); b=hud.at(hud.BOX,f); a,d=q(b[:2]),q(b[2:])
        for e,nm in((e0,'eyeL'),(e1,'eyeR')):
            if not(10<e[0]<size[0]-10 and 10<e[1]<size[1]-10): bad[nm+' out'].append(n)
        if not np.isnan(hud.P[i,0]):
            t=q(hud.at(hud.P,f))
            if not(38<t[0]<size[0]-38 and 38<t[1]<size[1]-38): bad['reticle out'].append(n)
        for nm,(x,y,w,h),al in rec:
            if min(x+w,d[0])-max(x,a[0])>0 and min(y+h,d[1])-max(y,a[1])>0: bad[nm+' over her face'].append(n)
            for e in(e0,e1):
                if x-8<e[0]<x+w+8 and y-8<e[1]<y+h+8: bad[nm+' over eye'].append(n)
            if mode=='h' and x<545 and y<245: bad[nm+' over inset'].append(n)
            pos.append((n,nm,x,y))
    print(mode,{k:runs(v) for k,v in bad.items()})
    j=[(n1,nm,round(float(np.hypot(x1-x0,y1-y0)))) for (n0,m0,x0,y0),(n1,nm,x1,y1) in zip(pos,pos[1:]) if nm==m0 and n1-n0==1 and np.hypot(x1-x0,y1-y0)>12]; print(' chip jumps >12px',j[:20])
for nm,a in(('eyeL',hud.E0),('eyeR',hud.E1),('target',hud.T),('P',hud.P)):
    acc=np.linalg.norm(a[2:]-2*a[1:-1]+a[:-2],axis=1); w=np.argsort(np.where(np.isnan(acc),-1,acc))[::-1][:6]; print(nm,'2nd diff px @1080: median %.2f p99 %.2f'%(np.nanmedian(acc),np.nanpercentile(acc,99)),[(int(i)+1,round(float(acc[i]),1)) for i in w])
