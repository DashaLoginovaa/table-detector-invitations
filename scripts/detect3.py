"""Generate quadrilaterals in pixel coordinates."""
from train3 import inputs,score,np,json
from improve import locate,refs
from evaluate3 import rectangle
from borders import cv,pair
from pathlib import Path
import csv,sys,zipfile

def grids(a):
    mask=cv.adaptiveThreshold(a,255,cv.ADAPTIVE_THRESH_MEAN_C,cv.THRESH_BINARY_INV,31,9)
    v=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((32,1),np.uint8))
    h=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((1,32),np.uint8))
    cross=cv.dilate(v,np.ones((5,5),np.uint8))&cv.dilate(h,np.ones((5,5),np.uint8))
    _,labels,stats,_=cv.connectedComponentsWithStats(cv.dilate(v|h,np.ones((9,9),np.uint8)))
    found=[]
    for j,(x,y,w,d,s) in enumerate(stats[1:],1):
        if w<80 or d<75 or w*d<11000:continue
        own=(labels[y:y+d,x:x+w]==j)
        if cv.connectedComponents(cross[y:y+d,x:x+w]*own)[0]>=7:
            found.append(np.array([x,y,x+w,y+d])/[480,600,480,600])
    for j,b in enumerate(found):
        for other in found[:j]:
            if np.all(np.minimum(b[2:],other[2:])>np.maximum(b[:2],other[:2])):
                return []
    return found

def quad(box,angle,w,h):
    pts=rectangle(box)*[480,600]
    if abs(angle)>=.45:
        pts=cv.transform(pts[None],cv.getRotationMatrix2D(tuple(pts.mean(0)),-angle,1))[0]
    return np.rint(np.clip(pts/[480,600],0,1)*[w-1,h-1]).astype(int)

if __name__=='__main__':
    opt=json.load(open('configs/v3.json'))
    features,bb,angles=inputs()
    p,q=score(features)
    scores=np.average(p,axis=0,weights=opt['page_weights'])
    dual=np.average(q,axis=0,weights=opt['pair_weights'])
    names=Path('cache/names').read_text().splitlines()
    out=Path('results')
    out.mkdir(exist_ok=True)
    split={i:key for key in ('dev','test','holdout','fresh','audit') for i in refs(key)}
    train=set(range(200))|set(np.loadtxt('annotations/layout_labels.txt',dtype=int)[:160,0])|set(np.loadtxt('annotations/extra.txt',dtype=int)[:,0])
    assert len(split)==320 and train.isdisjoint(split)
    with zipfile.ZipFile(sys.argv[1]) as z,open(out/'pages.csv','w') as f,open(out/'tables.csv','w') as g:
        pages,tables=csv.writer(f),csv.writer(g)
        pages.writerow('id file width height score count split pair_score angle'.split())
        tables.writerow('id file table x1 y1 x2 y2 x3 y3 x4 y4 method'.split())
        for i,row in enumerate(names):
            name,h,w=row.rsplit(' ',2)
            h,w=int(h),int(w)
            boxes=[]
            if scores[i]>=opt['page']:
                if len(sys.argv)>2:a=cv.imread(f'{sys.argv[2]}/{i}.png',0)
                else:a=cv.resize(cv.imdecode(np.frombuffer(z.read(name),np.uint8),0),(480,600),interpolation=cv.INTER_AREA)
                boxes=grids(a)
                method='grids'
                if len(boxes)<3:
                    if dual[i]>=opt['pair']:
                        boxes=pair(a)
                        method='pair'
                    else:
                        boxes=locate(bb[i])
                        method='single' if bb[i] else 'fallback'
            pages.writerow([i,name,w,h,round(scores[i],5),len(boxes),split.get(i,'train' if i in train else 'other'),round(dual[i],5),round(angles[i],3)])
            for j,b in enumerate(boxes,1):
                tables.writerow([i,name,j,*quad(b,angles[i],w,h).ravel(),method])
