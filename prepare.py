"""Build reproducible lists without modifying the original test set."""
from pathlib import Path
import json, hashlib, random, csv
from collections import Counter, defaultdict
import yaml

ROOT = Path(__file__).resolve().parent
DS = ROOT.parent / "num1to6dataset"
OUT = ROOT / "local_data"
FOCUS = set(["photo_20250616_214238_010","photo_20250616_220535_020","photo_20250616_222648_030","photo_20250616_224120_010","photo_20250616_230404_030","photo_20250616_233131_016","photo_20250617_000812_021","photo_20250617_003506_001","photo_20250712_155748_004","photo_20250712_155840_010","photo_20250712_155949_002","photo_20250712_160049_024"])

def inspect(path):
    if not path.exists():
        return "missing"
    raw = path.read_text(encoding="utf-8-sig")
    if "<<<<<<<" in raw:
        return "merge_conflict"
    ids = []
    for row in raw.strip().splitlines():
        try:
            cls, x, y, w, h = map(float, row.split())
        except ValueError:
            return "invalid_row"
        if cls not in range(6):
            return "invalid_class"
        if not (0 < w <= 1 and 0 < h <= 1 and w/2-1e-5 <= x <= 1-w/2+1e-5 and h/2-1e-5 <= y <= 1-h/2+1e-5):
            return "invalid_box"
        ids.append(int(cls))
    if path.stem.startswith("huoxiang"):
        return "ok" if len(ids) == 1 else "unexpected_count"
    return "ok" if sorted(ids) == list(range(6)) else "incomplete_classes"

def prepare():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(884)
    test = sorted((DS/"images/test").glob("*.jpg"))
    train = sorted((DS/"images/train").glob("*.jpg"))
    test_days = {p.name.split("_")[1] for p in test}
    groups = defaultdict(list)
    audit = []
    selected = dict(train=[], val=[], test=[])
    for p in test:
        reason = inspect(DS/"labels/test"/(p.stem+".txt"))
        if reason == "ok":
            selected["test"].append(p)
        else:
            audit.append(("test",p.name,reason))
    stems = {p.stem for p in test}
    for x in sorted((DS/"labels/test").glob("*.txt")):
        if x.stem not in stems:
            audit.append(("test",x.name,"orphan_label"))
    seq = 0
    for p in train:
        if p.stem.startswith("photo_"):
            _, day, tm, idx = p.stem.split("_")
            if day in test_days:
                audit.append(("train",p.name,"held_out_day"))
                continue
            if int(idx) == 1:
                seq += 1
            group = (day,seq)
        elif p.stem.startswith("huoxiang"):
            group = ("closeup",p.stem)
        else:
            audit.append(("train",p.name,"unknown_session"))
            continue
        reason = inspect(DS/"labels/train"/(p.stem+".txt"))
        if reason != "ok":
            audit.append(("train",p.name,reason))
            continue
        groups[group].append(p)
    val = set()
    for day in sorted({g[0] for g in groups}):
        keys = [g for g in groups if g[0]==day]
        choices = [g for g in keys if not any(p.stem in FOCUS for p in groups[g])]
        val.update(rng.sample(choices,min(len(choices),max(1,round(.15*len(keys))))))
    for group,items in groups.items():
        selected["val" if group in val else "train"].extend(items)
    assert FOCUS <= {p.stem for p in selected["train"]}
    seen = set()
    result = {}
    for k in ("test","val","train"):
        final = []
        for p in selected[k]:
            digest = hashlib.sha256(p.read_bytes()).digest()
            if digest in seen:
                audit.append((k,p.name,"duplicate"))
                continue
            seen.add(digest)
            final.append(p)
        if k=="train":
            assert FOCUS <= {p.stem for p in final}
        result[k]=len(final)
        (OUT/f"{k}.txt").write_text("".join(str(p.resolve())+"\n" for p in final), encoding="utf8")
    with (OUT/"exclusions.csv").open("w",newline="",encoding="utf8") as f:
        csv.writer(f).writerows([("split","file","reason"),*audit])
    result["excluded"]=dict(Counter(s+"/"+r for s,_,r in audit))
    print(result)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2))
    cfg=dict(path=OUT.as_posix(),train="train.txt",val="val.txt",test="test.txt",nc=6,names=[str(i) for i in range(1,7)])
    # The bundled trainer reads "test" at every epoch. Never expose the final split to it.
    (OUT/"fit.yaml").write_text(yaml.safe_dump(dict(cfg,test="val.txt")),encoding="utf8")
    (OUT/"data.yaml").write_text(yaml.safe_dump(cfg),encoding="utf8")

if __name__=="__main__":
    prepare()
