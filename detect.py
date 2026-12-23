"""Save all held-out detections as pixel coordinates and draw representative examples."""
import os, json, csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from val import YOLO, ROOT, MODELS, WEIGHTS

def overlap(a,b):
    w,h = np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0)
    return float(w*h/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-w*h+1e-9))

def draw(im,truth,pred,save):
    im=im.convert("RGB")
    w,h=im.size
    view=Image.new("RGB",(2*w,h+42),"#152538")
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",17)
    tiny=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",14)
    d=ImageDraw.Draw(view)
    for side,boxes in enumerate((truth,pred)):
        off=side*w
        view.paste(im,(off,42))
        col=("#32ffca","#ffbc55")[side]
        d.text((off+16,8),("参考标签","模型预测   /   置信度 ≥ 0.25")[side],font=font,fill=col)
        for row in boxes:
            x,y,u,v,c=row[:5]
            label=str(int(c+1)) if side==0 else f"{int(c+1)}  {row[5]:.2f}"
            d.rectangle((x+off,y+42,u+off,v+42),outline=col,width=2)
            x=max(0,min(x,w-64)); y=max(0,y-21)
            d.rectangle((x+off,y+42,x+off+d.textlength(label,font=tiny)+8,y+62),fill=col)
            d.text((x+off+4,y+43),label,font=tiny,fill="#102136")
    view.save(save,quality=94)

def run(name,file):
    paths=Path("local_data/test.txt").read_text(encoding="utf8").splitlines()
    model=YOLO(WEIGHTS/file)
    dest=Path("runs/detect")/name
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]; errors=[]; pairs=[]; predictions={}; examples={}; counts=np.zeros((7,7),int)
    for j in range(0,len(paths),32):
        batch=paths[j:j+32]
        for f,res in zip(batch,model.predict(batch,conf=.25,iou=.7,imgsz=416,device=0,verbose=False)):
            p=Path(f); h,w=res.orig_shape
            gt=np.loadtxt(p.parents[2]/"labels/test"/(p.stem+".txt"),ndmin=2)
            truth=np.array([[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h,c] for c,x,y,bw,bh in gt])
            pred=res.boxes.data.cpu().numpy()[:,[0,1,2,3,5,4]].astype(float)
            predictions[p.name]=pred.tolist()
            candidates=sorted(((overlap(a[:4],b[:4]),k,l) for k,a in enumerate(truth) for l,b in enumerate(pred)),reverse=True)
            used=set();found=set(); good=wrong=0; offsets=[]
            for iou,k,l in candidates:
                if iou < .5: break
                if k in used or l in found: continue
                used.add(k);found.add(l)
                a,b=truth[k],pred[l];c=int(a[4]);q=int(b[4])
                counts[c,q]+=1
                if c!=q: wrong+=1
                else: good+=1
                dx,dy=(b[:2]+b[2:4]-a[:2]-a[2:4])/2
                err=float(np.hypot(dx,dy));errors.append(err);offsets.append(err)
                pairs.append((p.name,c+1,q+1,iou,dx,dy,err,b[5]))
            for k,a in enumerate(truth):
                if k not in used: counts[int(a[4]),6]+=1
            for l,b in enumerate(pred):
                if l not in found: counts[6,int(b[4])]+=1
            miss=len(truth)-len(used); extra=len(pred)-len(found)
            rows.append((p.name,good,wrong,miss,extra,max(offsets,default=0)))
            for tag,score in (("correct", -sum(offsets) if good==6 and extra==0 else None),
                              ("wrong", wrong if wrong else None),
                              ("miss", -abs(miss-1)-extra if miss else None),
                              ("offset", max(offsets) if offsets else None)):
                if score is not None and (tag not in examples or score>examples[tag][0]):
                    examples[tag]=(score,p,truth,pred,rows[-1])
    assert len(rows)==len(paths)==len(predictions)
    for k,(_,p,t,b,r) in examples.items():
        draw(Image.open(p),t,b,dest/(k+".jpg"))
    for filename,hdr,data in [("images","image,correct,wrong,miss,extra,max_error_px",rows),
                              ("matches","image,truth,pred,iou,dx,dy,error_px,confidence",pairs)]:
        with (dest/(filename+".csv")).open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(hdr.split(","));writer.writerows(data)
    (dest/"predictions.json").write_text(json.dumps(predictions))
    np.savetxt(dest/"matrix.csv",counts,fmt="%d",delimiter=",")
    summary=dict(total=len(paths)*6,correct=int(np.trace(counts)),matched=len(errors),
                 miss=int(counts[:6,6].sum()),extra=int(counts[6,:6].sum()),
                 mean=float(np.mean(errors)) if errors else None,
                 p95=float(np.percentile(errors,95)) if errors else None,
                 examples={k:e[-1] for k,e in examples.items()})
    print(name,summary)
    (dest/"summary.json").write_text(json.dumps(summary,indent=2))

if __name__=="__main__":
    os.chdir(ROOT)
    for key,weight in MODELS.items():
        run(key,weight)
