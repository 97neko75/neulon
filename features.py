"""Generate N2 training rows using only Python's standard library."""
import math, wave, struct, cmath, sys
from pathlib import Path

def image(path):
    raw = path.read_bytes()
    offset, header, w, h, planes, bits, compression = struct.unpack_from('<IIiiHHI',raw,10)
    step = bits//8
    stride = (step*w+3)&~3
    if (raw[:2]!=b'BM' or header<40 or offset<14+header or w<1 or not h or
            planes!=1 or bits not in (24,32) or compression or offset+abs(h)*stride>len(raw)):
        raise ValueError('Expected uncompressed 24/32 bit BMP')
    out = []
    for y in range(16):
        r = (2*y+1)*abs(h)//32
        row = offset+(h-1-r if h>0 else r)*stride
        for x in range(16):
            b,g,r = struct.unpack_from('BBB', raw, row+step*((2*x+1)*w//32))
            out.append((.299*r+.587*g+.114*b)/127.5-1)
    return out

def fft(x):
    if len(x)==1:
        return x
    a,b = fft(x[::2]),fft(x[1::2])
    z = [w*v for w,v in zip(roots[len(x)],b)]
    return [u+v for u,v in zip(a,z)]+[u-v for u,v in zip(a,z)]

roots = {n:[cmath.exp(-2j*math.pi*i/n) for i in range(n//2)] for n in (2,4,8,16,32,64,128)}
edges = [700*((1+4000/700)**(i/17)-1) for i in range(18)]
filters = [[max(0,min((f-a)/(b-a),(c-f)/(c-b))) for f in (k*62.5 for k in range(65))]
           for a,b,c in zip(edges,edges[1:],edges[2:])]
window = [.5-.5*math.cos(math.tau*i/127) for i in range(128)]

def audio(path):
    with wave.open(str(path),'rb') as f:
        ch, rate = f.getnchannels(), f.getframerate()
        if f.getsampwidth()!=2 or ch not in (1,2) or not 1000<=rate<=192000:
            raise ValueError('Expected mono/stereo PCM16 WAV')
        samples = [sum(t)/(32768*ch) for t in struct.iter_unpack('<'+'h'*ch,f.readframes(rate))]
    if not samples:
        raise ValueError('Empty audio')
    x = []
    for i in range(min(8000,len(samples)*8000//rate)):
        p,r = divmod(i*rate,8000)
        x.append(samples[p]+(samples[min(p+1,len(samples)-1)]-samples[p])*r/8000)
    x.extend([0.] * max(0,128-len(x)))
    out = []
    for i in range(16):
        start = (len(x)-128)*i//15
        power = [abs(z)**2 for z in fft([w*v for w,v in zip(window,x[start:])])[:65]]
        out.extend(math.log1p(sum(a*b for a,b in zip(f,power)))/5 for f in filters)
    return out

def pack(src,out):
    rows = []
    for line in src.read_text(encoding='utf-8-sig').splitlines():
        label,text,bmp,wav = line.split('\t')
        tokens = [b+1 for b in text.encode('utf-8')[:24]] if text!='-' else []
        vis = image(src.parent/bmp) if bmp!='-' else [0]*256
        snd = audio(src.parent/wav) if wav!='-' else [0]*256
        row = [int(label),*tokens,*([0]*(24-len(tokens))),*vis,*snd]
        rows.append(' '.join(format(v,'.8g') if isinstance(v,float) else str(v) for v in row))
    out.write_text('\n'.join(rows)+'\n',encoding='ascii')

if __name__=='__main__':
    if len(sys.argv)==1:
        for split in ('train','test'):
            pack(Path('demo',split+'.tsv'),Path('demo',split+'.n2'))
    else:
        pack(Path(sys.argv[1]),Path(sys.argv[2]))
