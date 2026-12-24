import sys, math, random, struct, wave, cmath
from pathlib import Path

def text_features(text):
    v = [0.] * 64
    for c in text.strip().lower():
        v[ord(c) % 64] += 1
    scale = math.sqrt(sum(x*x for x in v)) or 1
    return [x/scale for x in v]

def image_features(path):
    b = path.read_bytes()
    offset, header, w, h, planes, bits, compression = struct.unpack_from('<IIiiHHI', b, 10)
    stride = (3*w+3) & ~3
    if (b[:2] != b'BM' or header < 40 or offset < 14+header or
        min(w,abs(h)) < 1 or (planes,bits,compression) != (1,24,0)
        or offset+stride*abs(h) > len(b)):
        raise ValueError('Expected uncompressed 24-bit BMP')
    v = []
    for y in range(8):
        row = (2*y+1)*abs(h)//16
        if h > 0:
            row = h-1-row
        for x in range(8):
            p = offset+stride*row+3*((2*x+1)*w//16)
            v.append(sum(b[p:p+3])/382.5-1)
    return v

def audio_features(path):
    with wave.open(str(path),'rb') as f:
        if f.getsampwidth()!=2 or f.getnchannels()!=1:
            raise ValueError('Expected mono PCM16 WAV')
        rate = f.getframerate()
        raw = f.readframes(rate)
    x = [v[0]/32768 for v in struct.iter_unpack('<h',raw)]
    if not x:
        raise ValueError('Empty WAV')
    v = [0.]*32
    for k in range(32):
        z = cmath.exp(-2j*math.pi*(k+1)/64)
        for start in range(0,len(x),64):
            s = 0j
            for a in x[start:start+64]:
                s = s*z+a
            v[k] += abs(s)**2
    return [math.sqrt(a/(sum(v) or 1)) for a in v]

def pack(manifest,out):
    rows = []
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        label,text,img,wav = line.split('\t')
        features = text_features(text)+image_features(manifest.parent/img)+audio_features(manifest.parent/wav)
        rows.append(str(int(label))+' '+' '.join(format(x,'.8g') for x in features))
    out.write_text('\n'.join(rows)+'\n',encoding='ascii')

def demo(ordered=False):
    rng = random.Random(97)
    root = Path('order' if ordered else 'demo')
    root.mkdir(exist_ok=True)
    for split,count in [('train',16),('test',5)]:
        rows = []
        for i in range(count*8):
            name = split+str(i)
            a,b,c = i//4%2,i//2%2,i%2
            text = rng.choice(['请选','查看','识别'])+['猫','狗'][a]
            if ordered:
                text = ['猫追狗','狗追猫'][a]
            pixels = bytearray()
            for y in range(16):
                for x in range(16):
                    bright = (x if b else y) in range(5,11)
                    pixels.extend([rng.randint(200,255) if bright else rng.randint(0,55)]*3)
            header = struct.pack('<2sIHHIIiiHHIIiiII',b'BM',822,0,0,54,40,16,16,1,24,0,768,0,0,0,0)
            (root/(name+'.bmp')).write_bytes(header+pixels)
            freq = [500,1500][c]+rng.uniform(-25,25)
            if ordered:
                f1,f2 = freq, freq+(1000 if not c else -1000)
            phase = rng.random()*6
            samples = [int(5000*math.sin(phase+math.tau*((f1 if j<512 else f2) if ordered else freq)*j/8000)+rng.uniform(-500,500)) for j in range(1024)]
            with wave.open(str(root/(name+'.wav')),'wb') as f:
                f.setparams((1,2,8000,0,'NONE',''))
                f.writeframes(struct.pack('<1024h',*samples))
            rows.append(f'{i%8}\t{text}\t{name}.bmp\t{name}.wav')
        rng.shuffle(rows)
        manifest = root/(split+'.tsv')
        manifest.write_text('\n'.join(rows),encoding='utf-8')
        pack(manifest,root/(split+'.dat'))

if __name__=='__main__':
    if len(sys.argv)==1:
        demo()
    elif sys.argv[1]=='order':
        from features import pack as pack2
        demo(True)
        for split in ('train','test'):
            pack2(Path('order',split+'.tsv'),Path('order',split+'.n2'))
    else:
        pack(Path(sys.argv[1]),Path(sys.argv[2]))
