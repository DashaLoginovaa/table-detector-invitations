"""Adaptive stroke descriptors and local skew estimation."""
import numpy as np
import cv2 as cv
import sys,zipfile
cv.setNumThreads(1)

def describe(a):
    mask=cv.adaptiveThreshold(a,255,cv.ADAPTIVE_THRESH_MEAN_C,cv.THRESH_BINARY_INV,31,9)
    f=[]
    for im in [mask,mask.T.copy()]:
        for n in (25,70):
            lines=cv.morphologyEx(cv.dilate(im,np.ones((3,2),np.uint8)),cv.MORPH_OPEN,np.ones((n,1),np.uint8))
            for part in (lines,lines[:150],lines[150:]):
                p=part.mean(0)
                f.extend([p.mean(),p.std(),(p>60).sum(),(p>150).sum()])
                f.extend(cv.resize(part,(10,1),interpolation=cv.INTER_AREA).ravel())
    # Gradient directions on the header and body
    for part in (a[:160],a[160:]):
        x=cv.Sobel(part,cv.CV_32F,1,0)
        y=cv.Sobel(part,cv.CV_32F,0,1)
        mag,angle=cv.cartToPolar(x,y,angleInDegrees=True)
        for low in (12,60):
            hist=cv.calcHist([angle], [0], (mag>low).astype('uint8'),[36],[0,360]).ravel()
            f.extend(hist[:18]+hist[18:])
    return f

def skew(a):
    small=cv.resize(a,(240,300),interpolation=cv.INTER_AREA)
    lines=cv.HoughLinesP(cv.Canny(small,35,110),1,np.pi/360,40,minLineLength=65,maxLineGap=4)
    if lines is None:return 0.
    x,y,u,v=lines.reshape(-1,4).T
    angles=(np.degrees(np.arctan2(v-y,u-x))+45)%90-45
    good=angles[abs(angles)<6]
    return np.median(good) if len(good)>=4 else 0.

if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as z:
        def read(i,n):
            if len(sys.argv)>2:return cv.imread(f'{sys.argv[2]}/{i}.png',0)
            a=cv.imdecode(np.frombuffer(z.read(n),np.uint8),0)
            return cv.resize(a,(480,600),interpolation=cv.INTER_AREA)
        data=[]
        for i,n in enumerate(n for n in z.namelist() if not n.endswith('/')):
            a=read(i,n)
            data.append([skew(a),*describe(a)])
        np.save('cache/strokes.npy',data)
