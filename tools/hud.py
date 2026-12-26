"""Gaze HUD renderer.  hud.py h|v            -> renders the video
                       hud.py h|v still N..  -> renders output-frame stills to work/check/ """
import cv2, json, sys, subprocess, numpy as np
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import savgol_filter
cv2.setNumThreads(1)
R=Path(__file__).resolve().parent.parent; N=375; FPS=24000/1001
V=np.memmap(R/'work/src4k.raw',np.uint8,'r',shape=(N,2160,3840,3))
gz=json.load(open(R/'work/gaze.json')); SEG=gz['segments']
hexc=lambda h:tuple(int(h[k:k+2],16) for k in (4,2,0))
COL={'his face':hexc('36DDFF'),'her glass':hexc('8CFF9E'),'his plate':hexc('FFC24A'),'offscreen':hexc('B49CFF'),'unknown':hexc('AEB6BF'),'blink':hexc('59636E')}
WHITE=(255,255,255)
key=lambda s:s['target'] if s['state']=='visible' else s['state']
# ---------- per-frame data
raw=json.load(open(R/'work/track_raw.json')); okf=np.array([o['ok'] for o in raw]); ki=np.flatnonzero(okf)
def series(fn,win):
    a=np.array([fn(np.array(raw[i]['pts'])) for i in ki],float); a=a.reshape(len(ki),-1)
    a=np.stack([np.interp(range(N),ki,a[:,j]) for j in range(a.shape[1])],1); return savgol_filter(a,win,2,axis=0)
S=np.array([1920,1080.])
E0=series(lambda p:p[468]*S,7); E1=series(lambda p:p[473]*S,7)
if E0[0,0]>E1[0,0]: E0,E1=E1,E0
RAD=series(lambda p:[np.mean([np.linalg.norm((p[a]-p[b])*S) for a,b in((469,471),(470,472),(474,476),(475,477))])/2],31)[:,0]
BOX=series(lambda p:[*(p.min(0)*S),*(p.max(0)*S)],15)
EC=savgol_filter((E0+E1)/2,15,2,axis=0)
segof=np.zeros(N,int)
for k,s in enumerate(SEG): segof[s['from']:s['to']+1]=k
vis=np.array([SEG[k]['state']=='visible' for k in segof]); blink=np.array([SEG[k]['state']=='blink' for k in segof])
def env(on,up,down):
    a=np.zeros(N); v=float(on[0])
    for i in range(N): v=min(1,v+1/up) if on[i] else max(0,v-1/down); a[i]=v
    return a
FACE=env(okf,3,4)
for a in range(N):                                    # short tracking gaps are bridged: dip instead of vanishing
    if not okf[a] and okf[max(0,a-5)] and okf[min(N-1,a+5)] and okf[max(0,a-5):a+6].sum()>=7: FACE[max(0,a-1):a+4]=np.maximum(FACE[max(0,a-1):a+4],.55)
LINE=env(vis,2,2)*np.minimum(1,FACE+.0); OPEN=env(~blink,2,2)
hideL=np.ones(N,bool); hideL[99:229]=False           # image-left eye: squeezed shut, then behind the wine glass
RL=OPEN*env(hideL,2,2)*FACE; RR=OPEN*FACE
T=np.array([[np.nan,np.nan] if t[0] is None else t for t in json.load(open(R/'work/targets.json'))],float)*S
SNAP=3; P=T.copy(); POP=np.zeros(N); last=None; lastb=-99; FRESH=np.zeros(N,bool)
for s in SEG:                                         # hold on target, then jump in SNAP frames
    if s['state']!='visible': continue
    a,b=s['from'],s['to']
    if last is not None:
        far=np.linalg.norm(T[a]-last)>60; fresh=a-lastb>6    # long gap: the line grows out of the eye
        for j in range(SNAP):
            if a+j<=b and far: u=(j+1)/(SNAP+1); u=u*u*(3-2*u); P[a+j]=(((E1 if T[a+j][0]>EC[a+j][0] else E0)[a+j] if fresh else last)*(1-u)+T[a+j]*u); FRESH[a+j]=fresh
        if far:
            for j in range(7):
                if a+j<=b: POP[a+j]=1-j/7
    last=T[b]; lastb=b
CONF=np.zeros(N)
for f in gz['frames']:
    k=round(f['t']*FPS); CONF[max(0,k-3):k+3]=f['confidence']
for k,s in enumerate(SEG):                            # confidence of the nearest call inside the same segment
    c=[(round(f['t']*FPS),f['confidence']) for f in gz['frames'] if s['from']<=round(f['t']*FPS)<=s['to']]
    if not c: c=[(round(f['t']*FPS),f['confidence']) for f in gz['frames'] if f['target']==s.get('target') and abs(round(f['t']*FPS)-s['from'])<14] or [(0,.5)]
    for i in range(s['from'],s['to']+1): CONF[i]=min(c,key=lambda q:abs(q[0]-i))[1]
lead=np.zeros(N,int)                                  # eye nearest the target starts the line, unless it is hidden
for k,s in enumerate(SEG):
    if s['state']=='visible':
        a,b=s['from'],s['to']; m=(a+b)//2; right=T[m,0]>EC[m,0]; lead[a:b+1]=1 if (right or RL[m]<.5) else 0
        for j in range(a,min(a+SNAP,b+1)):             # mid-jump: the eye on the side the point is on, so the line never crosses her face
            if RL[m]>=.5: lead[j]=int(P[j,0]>EC[j,0])
# ---------- drawing
F='/usr/share/fonts/opentype/inter/'
@lru_cache(None)
def font(kind,size):
    if kind=='mono':
        return ImageFont.truetype('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-SemiBold.ttf',size)
    return ImageFont.truetype(F+f'Inter-{kind}.otf',size)
@lru_cache(4096)
def tmask(s,kind,size,track=0):
    f=font(kind,size); w=int(sum(f.getlength(c)+track for c in s) if track else f.getlength(s))+6; a,d=f.getmetrics()
    im=Image.new('L',(w,a+d),0); dr=ImageDraw.Draw(im)
    if track:
        x=0
        for c in s: dr.text((x,0),c,font=f,fill=255); x+=f.getlength(c)+track
    else: dr.text((0,0),s,font=f,fill=255)
    return np.array(im)
def paint(im,m,x,y,c,al=1.):
    x,y=int(round(x)),int(round(y)); h,w=m.shape; X0,Y0=max(0,x),max(0,y); X1,Y1=min(im.shape[1],x+w),min(im.shape[0],y+h)
    if X1<=X0 or Y1<=Y0 or al<=0: return
    q=m[Y0-y:Y1-y,X0-x:X1-x,None].astype(np.float32)*(al/255); r=im[Y0:Y1,X0:X1]; r[:]=(r*(1-q)+np.array(c,np.float32)*q+.5).astype(np.uint8)
def text(im,s,x,y,kind,size,c=WHITE,al=1.,track=0): m=tmask(s,kind,size,track); paint(im,m,x,y,c,al); return m.shape[1]-6
SH=16; fx=lambda p:(int(round(p[0]*SH)),int(round(p[1]*SH)))
def shape(im,fn,box,c,al):
    x0,y0,x1,y1=[int(v) for v in box]; x0,y0=max(0,x0),max(0,y0); x1,y1=min(im.shape[1],x1),min(im.shape[0],y1)
    if x1<=x0 or y1<=y0 or al<=0: return
    m=np.zeros((y1-y0,x1-x0),np.uint8); fn(m,np.array([x0,y0])); paint(im,m,x0,y0,c,al)
def ring(im,p,r,c,al,th): p=np.array(p); shape(im,lambda m,o:cv2.circle(m,fx(p-o),int(r*SH),255,th,cv2.LINE_AA,4),(p[0]-r-6,p[1]-r-6,p[0]+r+7,p[1]+r+7),c,al)
def dot(im,p,r,c,al): ring(im,p,r,c,al,-1)
def line(im,a,b,c,al,th):
    a,b=np.array(a,float),np.array(b,float); lo,hi=np.minimum(a,b)-8,np.maximum(a,b)+9
    shape(im,lambda m,o:cv2.line(m,fx(a-o),fx(b-o),255,th,cv2.LINE_AA,4),(*lo,*hi),c,al)
@lru_cache(256)
def rrect(w,h,r):
    m=np.zeros((h*4,w*4),np.uint8); r*=4; W,H=w*4,h*4
    cv2.rectangle(m,(r,0),(W-r-1,H-1),255,-1); cv2.rectangle(m,(0,r),(W-1,H-r-1),255,-1)
    for x in (r,W-r-1):
        for y in (r,H-r-1): cv2.circle(m,(x,y),r,255,-1)
    return cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA)
def chip(im,s,num,x,y,c,al,k,align='l'):
    """dark pill: colour bar, label, confidence. returns its box"""
    z=int(25*k); pad=int(13*k); tw=tmask(s,'SemiBold',z,1.2*k).shape[1]-6; nw=(tmask(num,'mono',z).shape[1]-6+int(12*k)) if num else 0
    w=int(tw+nw+pad*2+7*k); h=int(44*k); x=x-w if align=='r' else x-w/2 if align=='c' else x
    x=min(max(x,10*k),im.shape[1]-w-10*k); y=min(max(y,10*k),im.shape[0]-h-10*k)
    paint(im,rrect(w,h,int(7*k)),x,y,(20,15,11),.78*al); paint(im,rrect(int(5*k),int(24*k),int(2*k)),x+8*k,y+10*k,c,al)
    ty=y+(h-tmask(s,'SemiBold',z,1.2*k).shape[0])/2; text(im,s,x+pad+7*k,ty,'SemiBold',z,WHITE,al,1.2*k)
    if num: text(im,num,x+pad+7*k+tw+12*k,y+(h-tmask(num,'mono',z).shape[0])/2,'mono',z,c,al)
    return x,y,w,h
def glow(im,strokes,k):
    """strokes: (fn, colour, strength) drawn on quarter-size layer, blurred, screened on"""
    h,w=im.shape[:2]; L=np.zeros((h//4,w//4,3),np.float32)
    for fn,c,al in strokes:
        m=np.zeros(L.shape[:2],np.uint8); fn(m); L+=m[...,None]*(np.array(c,np.float32)*al/255)
    if not strokes: return
    L=cv2.GaussianBlur(L,(0,0),2.2*k)*1.1+cv2.GaussianBlur(L,(0,0),6*k)*1.3; L=cv2.resize(np.minimum(L,255),(w,h))
    im[:]=(255-(255-im.astype(np.float32))*(1-L/255)).astype(np.uint8)
# ---------- source access (fractional frames for the slow-motion replay)
@lru_cache(3)
def flows(i):
    g=[cv2.cvtColor(cv2.resize(V[j],(1280,720),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY) for j in (i,i+1)]
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); return [cv2.GaussianBlur(d.calc(a,b,None),(0,0),2) for a,b in (g,g[::-1])]
def grab(f,view,out,interp=None):
    """view=(x0,y0,w,h) in 1920x1080 units -> image of size out"""
    x,y,w,h=view; s=out[0]/w; i=int(f); u=f-i
    def cut(j):
        M=np.array([[2/s,0,(x+.5/s)*2-.5],[0,2/s,(y+.5/s)*2-.5]])
        if interp is None and 2/s>1.35:
            z=max(1,(2/s)/1.0); W2,H2=int(out[0]*2/s+.5),int(out[1]*2/s+.5)
            c=cv2.warpAffine(V[j],np.array([[1,0,x*2],[0,1,y*2]],float),(W2,H2),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE); return cv2.resize(c,out,interpolation=cv2.INTER_AREA)
        return cv2.warpAffine(V[j],M,out,flags=(interp or cv2.INTER_CUBIC)|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    if u<1e-3 or i+1>=N: return cut(i)
    A,B=cut(i),cut(i+1); f01,f10=flows(i)
    M=np.array([[1/s/1.5,0,x/1.5],[0,1/s/1.5,y/1.5]]); g=lambda q:cv2.warpAffine(q,M,out,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)*(1.5*s)
    gx,gy=np.meshgrid(np.arange(out[0],dtype=np.float32),np.arange(out[1],dtype=np.float32)); a,b=g(f01),g(f10)
    A=cv2.remap(A,gx-u*a[...,0],gy-u*a[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); B=cv2.remap(B,gx-(1-u)*b[...,0],gy-(1-u)*b[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(A,1-u,B,u,0)
def at(a,f):
    i=int(f); u=f-i
    if i+1>=N or u<1e-3: return a[i]
    v=a[i]*(1-u)+a[i+1]*u; return a[int(round(f))] if np.any(np.isnan(v)) else v
# ---------- output timeline: whole clip, then the replay of the 9.6 s side glance
RA,RB,XF=225,246,6
SEQ=[(float(i),False) for i in range(N)]+[(RA+j/4,True) for j in range((RB-RA)*4+1)]
LAB={'h':{0:(-70,-125,'r')},'v':{}}
def label_pos(mode,k,tgt,i,k_):
    s=SEG[k]; t=s['target']; x,y=tgt
    if t=='his face': return (x-46*k_,y-118*k_,'r')
    if t=='his plate': return (x+44*k_,y-96*k_,'l') if mode=='h' else (x-50*k_,y-22*k_,'r')
    if mode=='h': return (x-(205 if s['from']<90 else 118 if s['from']<220 else 62)*k_,y-(4 if s['from']<90 else -46 if s['from']<220 else 22)*k_,'r')
    return (x+20*k_,y+64*k_,'c') if s['from']<220 else (x+14*k_,y+58*k_,'l')
def scene(im,f,view,mode,k,mini=1.):
    """draw the tracking overlay on a scene panel"""
    s=im.shape[1]/view[2]; q=lambda p:(np.asarray(p,float)-view[:2])*s; i=int(round(f)); sg=SEG[segof[i]]; st=key(sg); c=COL[st]
    eL,eR=q(at(E0,f)),q(at(E1,f)); r=max(at(RAD,f)*s,3.5)*1.12; aL,aR,af,al=at(RL,f),at(RR,f),at(FACE,f),at(LINE,f)
    b=at(BOX,f); bx=q(b[:2])-np.array([10,14])*s; by=q(b[2:])+np.array([10,8])*s
    lc=COL['his face'] if st in('blink',) else c
    p=q(at(P,f)) if not np.isnan(P[i,0]) else None; G=[]; e=eR if lead[i] else eL
    if p is not None and al>0:
        d=p-e; L=np.linalg.norm(d); d=d/max(L,1); rr=(19+13*at(POP,f))*k; a0,a1=e+d*(r+2*k),p-d*(rr+2*k)
        if L>r+rr+8*k: G.append((lambda m:cv2.line(m,fx(a0/4),fx(a1/4),255,max(1,int(1.2*k)),cv2.LINE_AA,4),c,al))
        G.append((lambda m:cv2.circle(m,fx(p/4),int(rr/4*SH),255,1,cv2.LINE_AA,4),c,al*.8))
    for ee,aa in((eL,aL),(eR,aR)):
        if aa>0: G.append((lambda m,ee=ee:cv2.circle(m,fx(ee/4),int(r/4*SH),255,1,cv2.LINE_AA,4),lc,aa*.35))
    glow(im,G,k)
    # trail of recent gaze points
    tr=[]; j0=max(0,int(f)-22)
    for j in range(j0,int(f)+1):
        if vis[j] and not FRESH[j]: tr.append((j,q(P[j])))
    for (ja,pa),(jb,pb) in zip(tr,tr[1:]):
        n=np.linalg.norm(pb-pa); age=1-(f-jb)/24
        if n>3 and jb-ja<=9:
            m=max(1,int(n/(9*k)))
            for h in range(1,m+1):
                w=pa+(pb-pa)*h/m
                if bx[0]<w[0]<by[0] and bx[1]<w[1]<by[1]: continue
                dot(im,w,2.3*k,COL[key(SEG[segof[jb]])],.75*max(0,age)**1.5*max(al,.25))
    # face bracket
    n=16*k
    for cx,cy,sx,sy in((bx[0],bx[1],1,1),(by[0],bx[1],-1,1),(bx[0],by[1],1,-1),(by[0],by[1],-1,-1)):
        line(im,(cx,cy),(cx+sx*n,cy),WHITE,.8*af,max(1,round(1.6*k))); line(im,(cx,cy),(cx,cy+sy*n),WHITE,.8*af,max(1,round(1.6*k)))
    for ee,aa in((eL,aL),(eR,aR)): ring(im,ee,r,lc,aa*.95,max(1,round(1.25*k)))
    if p is not None and al>0:
        if L>r+rr+8*k: line(im,a0,a1,tuple(int(v*.45+255*.55) for v in c),al*.95,max(1,round(1.7*k)))
        ring(im,p,rr,c,al,max(1,round(1.8*k))); dot(im,p,2.6*k,WHITE,al)
        for ax in((1,0),(-1,0),(0,1),(0,-1)): v=np.array(ax,float); line(im,p+v*(rr-5*k),p+v*(rr+6*k),c,al,max(1,round(1.8*k)))
        ks=segof[i]; x,y,ag=label_pos(mode,ks,q(at(T,f)),i,k); chip(im,sg['target'].upper(),f'{CONF[i]*100:.0f}%',x,y,c,al,k,ag)
    if sg['state']!='visible':
        long=sg['to']-sg['from']>5; nme={'blink':'EYES CLOSED' if long else 'BLINK','offscreen':'OFF SCREEN','unknown':'UNSURE'}[sg['state']]
        num=f'{CONF[i]*100:.0f}%' if sg['state']=='offscreen' else None
        chip(im,nme,num,(bx[0]+by[0])/2,bx[1]-62*k,c,min(1,(f-sg['from']+1)/2),k,'c')
def eyes_panel(f,out,k,wsrc):
    """zoomed eyes cut from the 4K source"""
    w=wsrc; h=w*out[1]/out[0]; c=at(EC,f); v=(c[0]-w/2,c[1]-h/2,w,h); im=grab(f,v,out,cv2.INTER_LANCZOS4); im=cv2.LUT(im,LUT); s=out[0]/w; i=int(round(f)); st=key(SEG[segof[i]])
    col=COL['his face'] if st=='blink' else COL[st]
    for e,a in((E0,RL),(E1,RR)):
        p=(at(e,f)-np.array(v[:2]))*s; r=at(RAD,f)*s*1.05; ring(im,p,r,col,at(a,f)*.95,max(1,round(1.7*k))); 
    return im
LUT=(np.linspace(0,1,256)**(1/1.25)*255).astype(np.uint8)
def timeline(im,f,x0,x1,y,hh,k,rep):
    X=lambda i:x0+(x1-x0)*i/N
    for s in SEG:
        a,b=X(s['from']),X(s['to']+1); c=COL[key(s)]
        for lo,hi,al in((a,min(b,max(a,X(f+.5))),1.),(max(a,min(b,X(f+.5))),b,.34)):
            if hi-lo>.4:
                th=hh if s['state']!='blink' else hh*.45
                shape(im,lambda m,o:cv2.rectangle(m,fx((lo-o[0],y+(hh-th)/2-o[1])),fx((hi-1.2-o[0],y+(hh+th)/2-o[1])),255,-1,cv2.LINE_AA,4),(lo-2,y-2,hi+3,y+hh+4),c,al if s['state']!='blink' else al*.8)
    if rep: 
        a,b=X(RA),X(RB+1)
        for p,q_ in(((a,y-6*k),(b,y-6*k)),((a,y-6*k),(a,y+hh+5*k)),((b,y-6*k),(b,y+hh+5*k)),((a,y+hh+5*k),(b,y+hh+5*k))): line(im,p,q_,WHITE,.8,max(1,round(1.3*k)))
    px=X(f+.5); line(im,(px,y-9*k),(px,y+hh+7*k),WHITE,1,max(2,round(2.4*k))); dot(im,(px,y-10*k),4.6*k,WHITE,1)
def legend(im,x,y,k,gap):
    for t in('his face','her glass','his plate','offscreen','unknown','blink'):
        n={'offscreen':'off screen','unknown':'unsure','blink':'eyes closed'}.get(t,t).upper(); dot(im,(x+5*k,y+9.5*k),4.6*k,COL[t],1); x+=16*k; x+=text(im,n,x,y,'Medium',int(15*k),WHITE,.85,.5*k)+gap
    return x
CAP='Gaze: Claude Opus 5.6 estimate | Eye points: MediaPipe'
def badge(im,x,y,k,f):
    w,h=int(196*k),int(44*k); paint(im,rrect(w,h,int(7*k)),x,y,(58,46,232),.95); t=np.array([[x+15*k,y+13*k],[x+15*k,y+31*k],[x+30*k,y+22*k]]); 
    shape(im,lambda m,o:cv2.fillPoly(m,[np.round((t-o)*SH).astype(np.int32)],255,cv2.LINE_AA,4),(x,y,x+w,y+h),WHITE,1); text(im,'REPLAY',x+40*k,y+7*k,'Bold',int(24*k),WHITE,1,1*k); text(im,'25%',x+146*k,y+9*k,'mono',int(20*k),WHITE,.9)
ease=lambda u:(lambda v:v*v*(3-2*v))(min(1,max(0,u)))
def rzoom(f): return ease((f-RA)/(RB-RA)/.75)
def frame_h(n):
    f,rep=SEQ[n]; k=1.; view=(0.,0.,1920.,1080.)
    if rep: z=1+.38*rzoom(f); w=1920/z; cx=.5*(1-rzoom(f))+.735*rzoom(f); cy=.5*(1-rzoom(f))+.40*rzoom(f); x=min(max(cx*1920-w/2,0),1920-w); y=min(max(cy*1080-w*.28125,0),1080-w*.5625); view=(x,y,w,w*.5625)
    im=grab(f,view,(1920,1080)); im=np.ascontiguousarray(im)
    g=np.clip((np.arange(1080)-965)/115,0,1)[:,None,None]*.72; im[960:]=(im[960:]*(1-g[960:])).astype(np.uint8)
    scene(im,f,view,'h',k)
    W,H,ix,iy=500,200,40,40; e=eyes_panel(f,(W,H),k,155); m=rrect(W,H,10)[...,None]/255.; im[iy:iy+H,ix:ix+W]=(im[iy:iy+H,ix:ix+W]*(1-m)+e*m).astype(np.uint8)
    B=rrect(W+4,H+4,12).astype(int); inn=np.zeros_like(B); inn[2:-2,2:-2]=rrect(W,H,10); paint(im,np.clip(B-inn,0,255).astype(np.uint8),ix-2,iy-2,WHITE,.75)
    paint(im,rrect(104,26,5),ix+10,iy+H-36,(20,15,11),.7); text(im,'EYE ZOOM',ix+20,iy+H-33,'SemiBold',15,WHITE,.95,.8)
    if rep: badge(im,ix+W+22,iy,k,f)
    timeline(im,f,48,1872,1022,9,k,rep); legend(im,48,1046,k,22); c=tmask(CAP,'Medium',16); paint(im,c,1872-c.shape[1]+6,1045,WHITE,.85)
    return im
# vertical camera path: centre x (fraction of width) keyed on frames so eyes and target both fit
VK=np.array([(0,.640),(48,.632),(75,.645),(92,.668),(112,.68),(150,.69),(200,.70),(222,.765),(240,.772),(276,.782),(300,.792),(314,.757),(331,.748),(344,.628),(356,.606),(374,.600)])
VX=np.interp(range(N),VK[:,0],VK[:,1]); VX=cv2.GaussianBlur(VX.reshape(1,-1).astype(np.float64),(0,0),5,borderType=cv2.BORDER_REPLICATE).ravel()
EH,SHH=372,1246
def frame_v(n):
    f,rep=SEQ[n]; k=1.42; z=rzoom(f) if rep else 0; w=.4*1920/(1+.10*z); h=w*SHH/1080; cx=at(VX,f)*1920+0*z; x=min(max(cx-w/2,0),1920-w); y=.075*1080+(.4*1920*SHH/1080-h)*.30; view=(x,y,w,h)
    sc=np.ascontiguousarray(grab(f,view,(1080,SHH))); im=np.empty((1920,1080,3),np.uint8); bot=1920-EH-SHH
    bg=cv2.GaussianBlur(cv2.resize(sc[-bot:],(108,bot//10)),(0,0),6); im[-bot:]=(cv2.resize(bg,(1080,bot))*.30).astype(np.uint8)
    scene(sc,f,view,'v',k); im[EH:EH+SHH]=sc; im[:EH]=eyes_panel(f,(1080,EH),k*1.2,205); im[EH-3:EH+1]=(235,235,235); im[EH+SHH:EH+SHH+2]=(90,90,90)
    paint(im,rrect(158,40,8),24,EH-58,(20,15,11),.72); text(im,'EYE ZOOM',38,EH-53,'SemiBold',23,WHITE,.95,1.2)
    if rep: badge(im,1080-24-int(196*1.5),24,1.5,f)
    Y=EH+SHH+36; timeline(im,f,40,1040,Y,14,1.5,rep)
    x=40; y=Y+44
    for a in(('his face','her glass','his plate'),('offscreen','unknown','blink')):
        x=40
        for t in a: nme={'offscreen':'off screen','unknown':'unsure','blink':'eyes closed'}.get(t,t).upper(); dot(im,(x+9,y+16),8,COL[t],1); text(im,nme,x+28,y,'Medium',25,WHITE,.92,1); x+=300
        y+=42
    text(im,CAP,40,y+8,'Medium',25,WHITE,.85); return im
FR={'h':frame_h,'v':frame_v}
def produce(a):
    mode,n=a; im=FR[mode](n); j=n-N
    if 0<=j<XF: im=cv2.addWeighted(im,(j+1)/(XF+1),FR[mode](N-1),1-(j+1)/(XF+1),0)
    return im
def job(a): return produce(a).tobytes()
if __name__=='__main__':
    from multiprocessing import get_context
    mode=sys.argv[1]; size={'h':(1920,1080),'v':(1080,1920)}[mode]
    if len(sys.argv)>2:
        (R/'work/check').mkdir(exist_ok=True)
        with get_context('fork').Pool(4) as p:
            ids=list(map(int,sys.argv[3:]))
            for n,b in zip(ids,p.imap(job,[(mode,n) for n in ids])): cv2.imwrite(str(R/f'work/check/{mode}_{n:04d}.png'),np.frombuffer(b,np.uint8).reshape(size[1],size[0],3))
        sys.exit()
    out=R/'output'/{'h':'gaze_tracked.mp4','v':'gaze_tracked_vertical.mp4'}[mode]
    ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{size[0]}x{size[1]}','-r','24000/1001','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p,setsar=1','-c:v','libx264','-preset','medium','-crf','16','-threads','2','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    with get_context('fork').Pool(int(sys.argv[0]!='' and 3)) as p:
        for b in p.imap(job,[(mode,n) for n in range(len(SEQ))],chunksize=2): ff.stdin.write(b)
    ff.stdin.close(); print(out.name,len(SEQ),'frames, exit',ff.wait())
