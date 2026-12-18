"""Appearance and repeated header descriptors."""
import cv2 as cv
import numpy as np
cv.setNumThreads(1)

def describe(a):
    f=[]
    b=cv.morphologyEx(a,cv.MORPH_BLACKHAT,np.ones((7,7),np.uint8))
    # Pool ink density and rule responses across the spread.
    for m in (a,b,cv.morphologyEx(b,cv.MORPH_OPEN,np.ones((17,1),np.uint8)),
              cv.morphologyEx(b,cv.MORPH_OPEN,np.ones((1,17),np.uint8))):
        small=cv.resize(m.astype('float32'),(12,12),interpolation=cv.INTER_AREA)
        f.extend(small.ravel())
        for part in (small,small[:4]):
            left,right=np.hsplit(part,2)
            f.extend([left.mean(),right.mean(),np.abs(left-right).mean(),part.std()])
    for h in (125,240):
        top=cv.resize(b[:h],(240,h//2),interpolation=cv.INTER_AREA)
        for k in (3,9):
            z=cv.blur(top,(k,k))
            for x in (20,40,60):
                template=z[10:-5,x:100]
                f.append(cv.matchTemplate(z[:,105:],template,cv.TM_CCOEFF_NORMED).max())
    return f

if __name__=='__main__':
    import sys,zipfile
    with zipfile.ZipFile(sys.argv[1]) as z:
        def read(i):
            if len(sys.argv)>2:
                return cv.imread(f'{sys.argv[2]}/{i}.png',0)
            a=cv.imdecode(np.frombuffer(z.read(files[i]),np.uint8),0)
            return cv.resize(a,(480,600),interpolation=cv.INTER_AREA)
        files=[n for n in z.namelist() if not n.endswith('/')]
        np.save('cache/layout.npy',[describe(read(i)) for i in range(len(files))])
