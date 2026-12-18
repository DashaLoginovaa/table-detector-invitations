"""Line features and grid localisation in 480 x 600 coordinates."""
import cv2 as cv
import numpy as np
cv.setNumThreads(1)

def analyse(a):
    features=[]
    masks=[]
    for im in (a,a.T.copy()):
        # Dark thin vertical structures, including faint rules
        contrast=cv.morphologyEx(im,cv.MORPH_BLACKHAT,np.ones((1,11),np.uint8))
        for t in (6,20):
            m=((contrast>t)&(im>15)).astype('uint8')
            m=cv.dilate(m,np.ones((5,3),np.uint8))
            for length in (40,90,160):
                b=cv.morphologyEx(m,cv.MORPH_OPEN,np.ones((length,1),np.uint8))
                b[:,:10]=b[:,-10:]=0
                p=b.sum(0)
                features.extend([p.sum(),p.max(),(p>length).sum(),p[len(p)//10:9*len(p)//10].sum()])
                if length==90 and t==6:
                    masks.append(b)
    v,h=masks[0],masks[1].T.copy()
    for k in (3,15):
        cross=cv.dilate(v,np.ones((k,k),np.uint8)) & cv.dilate(h,np.ones((k,k),np.uint8))
        features.extend([cross.sum(),cv.connectedComponents(cross)[0]-1])
    # Join neighbouring strokes. Reject single isolated borders.
    combined=cv.dilate(v|h,np.ones((23,23),np.uint8))
    _,lab,stats,_=cv.connectedComponentsWithStats(combined)
    boxes=[]
    for i,(x,y,w,d,s) in enumerate(stats[1:],1):
        if w<55 or d<90: continue
        region=lab==i
        if (v&region).sum()<240: continue
        boxes.append([int(x+8),int(y+8),int(x+w-8),int(y+d-8)])
    features.append(len(boxes))
    return features,boxes
