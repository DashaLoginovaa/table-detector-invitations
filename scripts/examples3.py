"""Draw predictions (red) and reference (green) for the final model."""
from evaluate3 import polygons,rectangle,refs,cv,np,csv
import sys,zipfile
boxes=polygons('results')
pages=list(csv.DictReader(open('results/pages.csv')))
with zipfile.ZipFile(sys.argv[1]) as z:
    for arg in sys.argv[2:]:
        i=int(arg)
        row=pages[i]
        a=cv.imdecode(np.frombuffer(z.read(row['file']),np.uint8),1)
        w,h=540,round(540*a.shape[0]/a.shape[1])
        a=cv.resize(a,(w,h),interpolation=cv.INTER_AREA)
        for b in refs(row['split'])[i]:
            cv.polylines(a,[np.int32(rectangle(b)*[w,h])],True,(40,165,25),3)
        for b in boxes[i]:
            pts=np.int32(b*[w,h])
            cv.polylines(a,[pts],True,(40,40,230),2)
            for p in pts:cv.circle(a,p,5,(40,40,230),-1)
        cv.imwrite(f'examples/{i}.jpg',a)
