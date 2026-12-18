"""One-to-one matching of convex quadrilaterals in normalized coordinates."""
import csv
from collections import defaultdict
import cv2 as cv
import numpy as np
from improve import refs

def rectangle(b):
    l,u,r,d=b
    return np.array([[l,u],[r,u],[r,d],[l,d]],np.float32)

def polygons(folder):
    pages=list(csv.DictReader(open(folder+'/pages.csv')))
    boxes=defaultdict(list)
    for r in csv.DictReader(open(folder+'/tables.csv')):
        i=int(r['id'])
        p=pages[i]
        pts=np.array([[int(r[f'x{k}']),int(r[f'y{k}'])] for k in range(1,5)],np.float32)
        assert r['file']==p['file'] and cv.isContourConvex(pts)
        pts/=[int(p['width']),int(p['height'])]
        assert pts.min()>=0 and pts.max()<1
        boxes[i].append(pts)
    assert len(pages)==5000 and all(int(p['count'])==len(boxes[i]) for i,p in enumerate(pages))
    return boxes

def overlap(a,b):
    area=cv.intersectConvexConvex(a,b)[0]
    return area/(cv.contourArea(a)+cv.contourArea(b)-area)

def metrics3(ref,boxes):
    hits=[0,0,0]
    for i,truth in ref.items():
        pred=boxes[i]
        hits[0]+=int(len(truth)>0 and len(pred)>0)
        pairs=sorted([(overlap(a,rectangle(b)),j,k) for j,a in enumerate(pred) for k,b in enumerate(truth)],reverse=True)
        used,matched=set(),set()
        for score,j,k in pairs:
            if score>=.5 and j not in used and k not in matched:
                used.add(j)
                matched.add(k)
                hits[1]+=1
                hits[2]+=int(score>=.75)
    for k,tp in enumerate(hits):
        count=len if k else lambda a:int(len(a)>0)
        n=sum(count(boxes[i]) for i in ref)
        m=sum(count(ref[i]) for i in ref)
        yield [['page','IoU50','IoU75'][k],tp,n-tp,m-tp,round(tp/max(1,n),4),round(tp/m,4),round(2*tp/(n+m),4)]

if __name__=='__main__':
    with open('results/metrics.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow('split version task TP FP FN precision recall F1'.split())
        for folder in ('results',):
            boxes=polygons(folder)
            for key in ('dev','test','holdout','fresh','audit'):
                rows=list(metrics3(refs(key),boxes))
                print(folder,key,[r[-1] for r in rows])
                for row in rows:writer.writerow([key,'v3',*row])
