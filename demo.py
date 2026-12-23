"""Qualitative review on one validation sequence and the 12 annotated training photos."""
from detect import ROOT, YOLO, WEIGHTS, draw, overlap, np, Path, Image
from prepare import FOCUS, DS
import json,os

if __name__=="__main__":
    os.chdir(ROOT)
    paths=[Path(x) for x in Path('local_data/val.txt').read_text(encoding="utf8").splitlines() if 'photo_' in x][:8]
    paths += [DS/'images/train'/f'{n}.jpg' for n in sorted(FOCUS)]
    model=YOLO(WEIGHTS/'last.pt')
    output=Path("runs/detect/demo")
    output.mkdir(parents=True,exist_ok=True)
    review=[]
    for p,r in zip(paths,model.predict([str(p) for p in paths],imgsz=416,device=0,conf=.25,iou=.7,verbose=False)):
        gt=np.loadtxt(DS/'labels/train'/(p.stem+'.txt'),ndmin=2)
        h,w=r.orig_shape
        truth=np.array([[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h,c] for c,x,y,bw,bh in gt])
        pred=r.boxes.data.cpu().numpy()[:,[0,1,2,3,5,4]].astype(float)
        ious=[max([overlap(a[:4],b[:4]) for b in pred if a[4]==b[4]] or [0]) for a in truth]
        split='train' if p.stem in FOCUS else 'val'
        row=dict(name=p.name,split=split,correct=sum(x>=.5 for x in ious),predicted=len(pred),ious=ious)
        review.append(row)
        draw(Image.open(p),truth,pred,output/p.name)
        print(p.name,split,row['correct'],len(pred))
    (output/'review.json').write_text(json.dumps(review,indent=2))
