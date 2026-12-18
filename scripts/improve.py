from pipeline import regions,test,np

def refs(name):
    if name=='test':
        data={i:[] for i in test}
        for i,*b in np.loadtxt('annotations/test.txt',dtype=int):
            data[i].append(np.array(b)/[110,135,110,135])
        return data
    data={}
    for line in open('annotations/'+name+'.txt'):
        i,*coords=map(int,line.split())
        data[i]=np.array(coords).reshape(-1,4)/[180,155,180,155]
    return data

def locate(bb):
    if not bb:return [[.05,.08,.95,.94]]
    b=np.array(regions(bb))/[480,600,480,600]
    l,u=b[:,:2].min(0)
    r,d=b[:,2:].max(0)
    return [[max(l,.05),max(u,.08),min(r,.95),min(d,.94)]]

