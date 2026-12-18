"""Refine two table boxes using local dark rule strength."""
import numpy as np
import cv2 as cv

def pair(a):
    def peak(im,lo,hi,prior):
        m=cv.morphologyEx(im,cv.MORPH_BLACKHAT,np.ones((1,13),np.uint8))
        r=cv.morphologyEx(cv.dilate(m,np.ones((3,3),np.uint8)),cv.MORPH_OPEN,np.ones((40,1),np.uint8))
        score=np.minimum(r,45).mean(0)
        x=np.arange(len(score))/len(score)
        score=score-65*abs(x-prior)
        score[(x<lo)|(x>hi)]=-100
        return float(.75*x[score.argmax()]+.25*prior) if score.max()>2 else prior
    v=a[120:490]
    left=peak(v,.035,.23,.12)
    mid=peak(v,.46,.54,.50)
    right=peak(v,.77,.965,.88)
    result=[]
    for l,r in [(left,mid-.012),(mid+.012,right)]:
        row=a[:,int(l*480)+8:int(r*480)-8].T.copy()
        top=peak(row,.045,.19,.12)
        result.append([l,top,r,.9])
    return result
