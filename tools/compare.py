"""opus_vs_gazelle.mp4: the locked calls (cyan) and Gaze-LLE (orange) on the same frames.  compare.py [still N..]"""
import sys, json, subprocess, numpy as np
from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parent))
import cv2, hud
from hud import *
from scipy.ndimage import median_filter
CY,OR=hexc('36DDFF'),hexc('FF9A2E')
g=sorted(json.load(open(R/'work/gazelle_raw.json')),key=lambda o:o['i']); assert [o['i'] for o in g]==list(range(N))
GP=np.array([[o['x'],o['y']] for o in g])*S; GI=median_filter(np.array([o["inout"] for o in g]),9); RAW=GP.copy()
for i in range(N):                                    # light smoothing: the most central of 5 neighbouring raw points, so it is always a point the model gave
    w=RAW[max(0,i-2):i+3]; GP[i]=w[np.linalg.norm(w[:,None]-w[None],axis=2).sum(1).argmin()]
GIN=GI>=.5; GL=env(GIN,2,2)*np.minimum(1,FACE+.35)
def mark(im,G,e,p,c,al,sq):
    d=p-e; L=np.linalg.norm(d); d=d/max(L,1); r=max(RAD.mean(),3.5)*1.2; rr=17 if not sq else 27
    a0,a1=e+d*(r+2),p-d*(rr+3); show=L>r+rr+8
    if show: G.append((lambda m:cv2.line(m,fx(a0/4),fx(a1/4),255,1,cv2.LINE_AA,4),c,al))
    G.append((lambda m:cv2.circle(m,fx(p/4),int(rr/4*SH),255,1,cv2.LINE_AA,4),c,al*.8))
    def top():
        if show: line(im,a0,a1,tuple(int(v*.6+255*.4) for v in c),al*.95,2)
        if sq:
            q=[p+np.array(v)*rr*1.18 for v in((0,-1),(1,0),(0,1),(-1,0))]
            for a,b in zip(q,q[1:]+q[:1]): line(im,a,b,c,al,2)
        else:
            ring(im,p,rr,c,al,2)
            for v in((1,0),(-1,0),(0,1),(0,-1)): v=np.array(v,float); line(im,p+v*(rr-5),p+v*(rr+6),c,al,2)
        dot(im,p,2.6,WHITE,al)
    return top
def row(im,y,c,name,val,num,sq):
    paint(im,rrect(452,46,7),562,y,(20,15,11),.78); p=np.array([586.,y+23.])
    if sq:
        q=[p+np.array(v)*9 for v in((0,-1),(1,0),(0,1),(-1,0))]
        for a,b in zip(q,q[1:]+q[:1]): line(im,a,b,c,1,2)
    else: ring(im,p,7.5,c,1,2)
    text(im,name,606,y+9,'Bold',22,c,1,.6); x=752; x+=text(im,val,x,y+9,'SemiBold',22,WHITE,1,.8)+12
    if num: text(im,num,x,y+9,'mono',22,c)
def bar(im,f,y,on,c):
    x0,x1=150,1872; X=lambda i:x0+(x1-x0)*i/N; a=0
    while a<N:
        b=a
        while b<N and on[b]==on[a]: b+=1
        for lo,hi,al in((X(a),min(X(b),max(X(a),X(f+.5))),1.),(max(X(a),min(X(b),X(f+.5))),X(b),.32)):
            if hi-lo>.4:
                h=8 if on[a] else 3; col=c if on[a] else COL['blink']
                shape(im,lambda m,o:cv2.rectangle(m,fx((lo-o[0],y+(8-h)/2-o[1])),fx((hi-1.2-o[0],y+(8+h)/2-o[1])),255,-1,cv2.LINE_AA,4),(lo-2,y-2,hi+3,y+12),col,al)
        a=b
    return X(f+.5)
def frame(i):
    im=np.ascontiguousarray(grab(float(i),(0.,0.,1920.,1080.),(1920,1080))); w=np.clip((np.arange(1080)-950)/120,0,1)[:,None,None]*.74; im[945:]=(im[945:]*(1-w[945:])).astype(np.uint8)
    G=[]; tops=[]; sg=SEG[segof[i]]
    eye=lambda p:E1[i] if (p[0]>EC[i,0] or RL[i]<.5) else E0[i]
    if GL[i]>0: tops.append(mark(im,G,eye(GP[i]),GP[i],OR,GL[i],True))
    if not np.isnan(P[i,0]) and LINE[i]>0: tops.append(mark(im,G,(E1 if lead[i] else E0)[i],P[i],CY,LINE[i],False))
    glow(im,G,1.)
    b=BOX[i]; bx=b[:2]-np.array([10,14]); by=b[2:]+np.array([10,8])
    for cx,cy,sx,sy in((bx[0],bx[1],1,1),(by[0],bx[1],-1,1),(bx[0],by[1],1,-1),(by[0],by[1],-1,-1)): line(im,(cx,cy),(cx+sx*16,cy),WHITE,.8*FACE[i],2); line(im,(cx,cy),(cx,cy+sy*16),WHITE,.8*FACE[i],2)
    for e,a in((E0,RL),(E1,RR)): ring(im,e[i],max(RAD[i],3.5)*1.12,WHITE,a[i]*.9,1)
    for t in tops: t()
    W,H,ix,iy=500,200,40,40; w=155; v=(EC[i,0]-w/2,EC[i,1]-w*H/W/2,w,w*H/W); e=cv2.LUT(grab(float(i),v,(W,H),cv2.INTER_LANCZOS4),LUT)
    for q,a in((E0,RL),(E1,RR)): ring(e,(q[i]-np.array(v[:2]))*W/w,RAD[i]*W/w*1.05,WHITE,a[i]*.9,2)
    m=rrect(W,H,10)[...,None]/255.; im[iy:iy+H,ix:ix+W]=(im[iy:iy+H,ix:ix+W]*(1-m)+e*m).astype(np.uint8)
    B=rrect(W+4,H+4,12).astype(int); inn=np.zeros_like(B); inn[2:-2,2:-2]=rrect(W,H,10); paint(im,np.clip(B-inn,0,255).astype(np.uint8),ix-2,iy-2,WHITE,.75)
    paint(im,rrect(104,26,5),ix+10,iy+H-36,(20,15,11),.7); text(im,'EYE ZOOM',ix+20,iy+H-33,'SemiBold',15,WHITE,.95,.8)
    st=sg['state']; nm=sg['target'].upper() if st=='visible' else {'blink':'EYES CLOSED','offscreen':'OFF SCREEN','unknown':'UNSURE'}[st]
    row(im,40,CY,'OPUS 5.6',nm,f'{CONF[i]*100:.0f}%' if st in('visible','offscreen') else None,False)
    row(im,94,OR,'GAZE-LLE','IN FRAME' if GIN[i] else 'OUT OF FRAME',f'{(GI[i] if GIN[i] else 1-GI[i])*100:.0f}%',True)
    text(im,'OPUS 5.6',48,1005,'SemiBold',15,CY,1,.5); text(im,'GAZE-LLE',48,1025,'SemiBold',15,OR,1,.5)
    px=bar(im,i,1010,vis,CY); bar(im,i,1030,GIN,OR); line(im,(px,1003),(px,1044),WHITE,1,2); dot(im,(px,1002),4.6,WHITE,1)
    text(im,'Bars light up where each one gives an on-screen point',48,1050,'Medium',15,WHITE,.8)
    c=tmask('Gaze: Claude Opus 5.6 estimate (cyan), Gaze-LLE (orange) | Eye points: MediaPipe','Medium',16); paint(im,c,1872-c.shape[1]+6,1049,WHITE,.85)
    return im
def job(i): return frame(i).tobytes()
if __name__=='__main__':
    from multiprocessing import get_context
    if len(sys.argv)>1:
        ids=list(map(int,sys.argv[2:]))
        with get_context('fork').Pool(4) as p:
            for n,b in zip(ids,p.imap(job,ids)): cv2.imwrite(str(R/f'work/check/c_{n:04d}.png'),np.frombuffer(b,np.uint8).reshape(1080,1920,3))
        sys.exit()
    out=R/'output/opus_vs_gazelle.mp4'
    ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','24000/1001','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p,setsar=1','-c:v','libx264','-preset','medium','-crf','16','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    with get_context('fork').Pool(4) as p:
        for b in p.imap(job,range(N),chunksize=2): ff.stdin.write(b)
    ff.stdin.close(); print(out.name,N,'frames, exit',ff.wait())
