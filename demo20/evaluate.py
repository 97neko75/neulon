"""Measure held-out NEULM020 tasks. Usage: python evaluate.py PATH_TO_LIBRARY [MODEL_DIR]."""
import ctypes as C
import json, math, struct, sys, tempfile, unicodedata, wave, zlib
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from binding import Library, Options
root=Path(__file__).resolve().parent
lib=Library(sys.argv[1]);l=lib.lib
model=lib.open(Path(sys.argv[2]) if len(sys.argv)>2 else root/"model/best")
dataset=Path(sys.argv[3]).resolve() if len(sys.argv)>3 else root/"valid.jsonl"
rows=[json.loads(s) for s in dataset.read_text(encoding="utf8").splitlines()]
def norm(s):
    return "".join(unicodedata.normalize("NFKC",s).split())
def filename(row,key):
    return str((dataset.parent/row[key]).resolve()) if row.get(key) else ""
def image_class(path):
    b=Path(path).read_bytes();p=8;data=b"";w=h=None
    while p<len(b):
        n=struct.unpack_from(">I",b,p)[0];tag=b[p+4:p+8];v=b[p+8:p+8+n]
        if tag==b"IHDR":
            w,h,depth,typ,_,_,inter=struct.unpack(">IIBBBBB",v)
            assert (depth,typ,inter)==(8,2,0)
        if tag==b"IDAT": data+=v
        p+=12+n
    raw=zlib.decompress(data);pts=[]
    for y in range(h):
        off=y*(1+3*w);assert raw[off]==0
        for x in range(w):
            rgb=tuple(raw[off+1+3*x:off+4+3*x])
            if max(rgb)>100: pts.append((x,y,rgb))
    if not pts:return "unknown"
    palette=[(225,38,42),(38,210,65),(40,68,229),(225,205,35)]
    avg=[sum(q[2][i] for q in pts)/len(pts) for i in range(3)]
    color=min(range(4),key=lambda c:sum((avg[i]-palette[c][i])**2 for i in range(3)))
    mx=sum(x for x,y,r in pts)/len(pts);my=sum(y for x,y,r in pts)/len(pts)
    return color,int(sum((y-my)**2 for x,y,r in pts)>sum((x-mx)**2 for x,y,r in pts))
def audio_class(path):
    with wave.open(str(path)) as f:
        n=f.getnframes();a=struct.unpack("<"+"h"*n,f.readframes(n))
    def hz(x):
        x=x[len(x)//8:7*len(x)//8]
        return sum((u<0)!=(v<0) for u,v in zip(x,x[1:]))*16000/(2*len(x))
    lo,hi=hz(a[:n//2]),hz(a[n//2:])
    return 0 if lo<600 and hi>700 else 1 if lo>700 and hi<600 else -1
counts=defaultdict(lambda:[0,0])
def record(kind,ok):
    counts[kind][0]+=bool(ok);counts[kind][1]+=1
try:
    with tempfile.TemporaryDirectory(prefix="neulon20-eval-") as tmp:
        for i,row in enumerate(rows):
            if "messages" in row:
                ms=row["messages"];image=filename(row,"image");audio=filename(row,"audio")
                kind=("image_audio_qa" if image and audio else "image_qa" if image else
                      "audio_qa" if audio else "multi_turn" if len(ms)>2 else "text")
                text,rc=lib.complete(model,ms[:-1],image,audio)
                record(kind,rc==0 and norm(text)==norm(ms[-1]["content"]))
                if kind=="multi_turn":
                    l.nl20_reset(model)
                    status=-1
                    for msg in ms:
                        if msg["role"]=="user":
                            status=l.nl20_chat(model,msg["content"].encode(),b"",b"",None,None,None)
                    live=l.nl20_text(model).decode("utf8")
                    record("multi_turn_live",status==0 and norm(live)==norm(ms[-1]["content"]))
            else:
                audio="output_audio" in row
                out=Path(tmp)/(str(i)+(".wav" if audio else ".png"))
                opt=Options(2 if audio else 64,24,0,.9,1.08,97)
                rc=l.nl20_render(model,int(audio),row["prompt"].encode(),filename(row,"image").encode(),
                                 filename(row,"audio").encode(),str(out).encode(),C.byref(opt))
                if rc<0: raise RuntimeError(l.nl_error().decode())
                parts=Path(row["output_audio" if audio else "output_image"]).stem.split("-")
                if audio: ok=audio_class(out)==int(parts[2])
                else: ok=image_class(out)==(int(parts[0]),int(parts[1]))
                record(("cross_" if row.get("image") or row.get("audio") else "text_to_")+
                       ("audio" if audio else "image"),ok)
                # The training corpus defines only two cross-modal associations.
                # The raw cross scores above also include unspecified combinations.
                if row.get("image") or row.get("audio"):
                    if audio:
                        img=Path(row["image"]).stem.split("-")
                        wav=Path(row["output_audio"]).stem.split("-")
                        triple=(int(img[0]),int(img[1]),int(wav[2]))
                    else:
                        img=Path(row["output_image"]).stem.split("-")
                        wav=Path(row["audio"]).stem.split("-")
                        triple=(int(img[0]),int(img[1]),int(wav[2]))
                    if triple in ((0,0,0),(2,1,1)):
                        record("cross_audio_supported" if audio else "cross_image_supported",ok)
    print(json.dumps({k:{"correct":a,"total":b} for k,(a,b) in sorted(counts.items())},indent=2))
finally:
    l.nl20_close(model)
