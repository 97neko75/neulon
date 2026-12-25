"""Evaluate generated media on the synthetic AV17 domain using only Python stdlib."""
import json, math, struct, subprocess, sys, tempfile, wave, zlib
from pathlib import Path
root=Path(__file__).resolve().parent
cli=Path(sys.argv[1]).resolve()
model=root/"model"
colors={"红":(225,38,42),"绿":(38,210,65),"蓝":(40,68,229),"黄":(225,205,35)}
def run(*args):
    p=subprocess.run([str(cli),*map(str,args),"--model",str(model)],capture_output=True,
                     text=True,encoding="utf8",check=True,timeout=90)
    return p.stdout
def png(path):
    b=path.read_bytes(); assert b[:8]==b"\x89PNG\r\n\x1a\n"
    p=8; data=b""; w=h=None
    while p<len(b):
        n=struct.unpack_from(">I",b,p)[0]; tag=b[p+4:p+8]; v=b[p+8:p+8+n]
        assert zlib.crc32(tag+v)&0xffffffff==struct.unpack_from(">I",b,p+8+n)[0]
        if tag==b"IHDR":
            w,h,depth,typ,_,_,inter=struct.unpack(">IIBBBBB",v)
            assert depth==8 and typ==2 and inter==0
        if tag==b"IDAT": data+=v
        p+=12+n
    raw=zlib.decompress(data); stride=3*w; pixels=[]; prev=[0]*stride
    for y in range(h):
        at=y*(stride+1); filt=raw[at]; row=list(raw[at+1:at+1+stride])
        for x in range(stride):
            a=row[x-3] if x>=3 else 0; c=prev[x-3] if x>=3 else 0; u=prev[x]
            if filt==1: v=a
            elif filt==2: v=u
            elif filt==3: v=(a+u)//2
            elif filt==4:
                p0=a+u-c; pa,pb,pc=abs(p0-a),abs(p0-u),abs(p0-c)
                v=a if pa<=pb and pa<=pc else u if pb<=pc else c
            else: assert filt==0; v=0
            row[x]=(row[x]+v)&255
        pixels.extend(tuple(row[x:x+3]) for x in range(0,stride,3)); prev=row
    return w,h,pixels
def classify_image(path):
    w,h,p=png(path)
    points=[(i%w,i//w,rgb) for i,rgb in enumerate(p) if max(rgb)>100]
    assert points,"empty generated image"
    avg=tuple(sum(q[2][c] for q in points)/len(points) for c in range(3))
    color=min(colors,key=lambda k:sum((a-b)**2 for a,b in zip(avg,colors[k])))
    mx=sum(q[0] for q in points)/len(points); my=sum(q[1] for q in points)/len(points)
    vx=sum((q[0]-mx)**2 for q in points); vy=sum((q[1]-my)**2 for q in points)
    return color+("横条" if vx>vy else "竖条")
def classify_audio(path):
    with wave.open(str(path)) as f:
        assert f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==16000
        n=f.getnframes(); raw=f.readframes(n); a=struct.unpack("<"+"h"*n,raw)
    assert n>=1600
    def hz(x):
        x=x[len(x)//8:7*len(x)//8]
        return sum((u<0)!=(v<0) for u,v in zip(x,x[1:]))*16000/(2*len(x))
    lo,hi=hz(a[:n//2]),hz(a[n//2:])
    return "先低后高" if lo<600 and hi>700 else "先高后低" if lo>700 and hi<600 else "未知"
with tempfile.TemporaryDirectory(prefix="neulon17-") as tmp:
    d=Path(tmp); hits=0
    for color in colors:
        for shape in ["横条","竖条"]:
            out=d/(color+shape+".png")
            run("render-image","生成"+color+"色"+shape,"--output",out)
            hits+=classify_image(out)==color+shape
    print("text-to-image synthetic classes",hits,"/8")
    assert hits==8
    hits=0
    for i,word in enumerate(["先低后高","先高后低"]):
        out=d/(str(i)+".wav")
        run("render-audio","生成"+word+"的声音","--output",out,"--limit","2")
        hits+=classify_audio(out)==word
    print("text-to-audio synthetic classes",hits,"/2")
    assert hits==2
    hits=0
    for i,ci in enumerate([0,2]):
        image=root.parent/"demo16"/"assets"/f"{ci}-{i}-{i}-4.png"
        audio=root.parent/"demo16"/"assets"/f"{ci}-0-{i}-4.wav"
        out=d/f"cross{i}.wav"
        run("render-audio","根据图像生成声音","--image",image,"--output",out,"--limit","2")
        hits+=classify_audio(out)==["先低后高","先高后低"][i]
        out=d/f"cross{i}.png"
        run("render-image","根据声音生成图像","--audio",audio,"--output",out)
        hits+=classify_image(out)==["红横条","蓝竖条"][i]
    print("cross-modal synthetic classes",hits,"/4")
    assert hits==4
    src=root.parent/"demo16"/"assets"/"3-0-0-4.png"
    out=d/"recon.png"; run("codec-image",src,"--output",out)
    _,_,a=png(src); _,_,b=png(out)
    mse=sum((x-y)**2 for p,q in zip(a,b) for x,y in zip(p,q))/(len(a)*3)
    print("held-out yellow image codec PSNR",round(10*math.log10(255**2/max(mse,1e-12)),2),"dB")
    out=d/"recon.wav"; run("codec-audio",root.parent/"demo16"/"assets"/"0-0-0-4.wav","--output",out)
    assert classify_audio(out)=="先低后高"
    print("held-out audio codec direction passed")
