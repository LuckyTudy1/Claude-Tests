import cv2,sys,numpy as np
m,out,cols,w=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); I=[]
for n in map(int,sys.argv[5:]):
    a=cv2.imread(f'work/check/fin/{m}/{n:04d}.jpg'); a=cv2.resize(a,(w,round(w*a.shape[0]/a.shape[1])),interpolation=cv2.INTER_AREA); cv2.putText(a,str(n),(w-70,24),0,.7,(0,255,255),2,cv2.LINE_AA); I.append(a)
while len(I)%cols: I.append(np.zeros_like(I[0]))
cv2.imwrite(out,np.vstack([np.hstack(I[i:i+cols]) for i in range(0,len(I),cols)]),[1,90])
