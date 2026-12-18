"""Run from repository root with Python 3.12."""
import json, zipfile, sys, hashlib
from pathlib import Path
from detector import cv,np,analyse

cfg=json.loads(Path('configs/config.json').read_text())
cache=Path('cache')

def prepare(path):
    cache.mkdir(exist_ok=True)
    with open(path,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='85c01d8773561351916321c95d0be32786af76e5ca664835e48b910bf810b3d3'
    with zipfile.ZipFile(path) as z, open(cache/'names','w') as names, open(cache/'features','w') as dst:
        for info in z.infolist():
            if info.is_dir(): continue
            a=cv.imdecode(np.frombuffer(z.read(info),np.uint8),cv.IMREAD_GRAYSCALE)
            print(info.filename,*a.shape,file=names)
            im=cv.resize(a,(480,600),interpolation=cv.INTER_AREA)
            print(json.dumps(analyse(im),default=int),file=dst)

def load():
    x,boxes=zip(*(json.loads(line) for line in open(cache/'features')))
    return np.array(x),boxes

def regions(boxes):
    if not boxes: return [[10,15,470,585]]
    # Suppress small fragments next to a large grid.
    area=lambda b:(b[2]-b[0])*(b[3]-b[1])
    good=[b for b in boxes if area(b)>=max(map(area,boxes))*.18]
    return good

test=range(cfg['test_start'],cfg['count'],cfg['test_step'])

if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='prepare':raise SystemExit('python scripts/pipeline.py prepare data.zip')
    prepare(sys.argv[2])
