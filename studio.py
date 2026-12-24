"""Local inspection UI for neulon's bundled eight-class demonstrations."""
from pathlib import Path
import subprocess, tempfile, sys
import features
ROOT = Path(__file__).resolve().parent

def predict(exe, model, text, image, sound):
    if any(ch in text for ch in '\t\r\n'):
        raise ValueError('请使用单行文字')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)
        manifest = path/'one.tsv'
        manifest.write_text(f'0\t{text}\t{image}\t{sound}\n',encoding='utf-8')
        features.pack(manifest, path/'one.n2')
        p = subprocess.run([exe,'infer',model,path.relative_to(ROOT)/'one.n2'],cwd=ROOT,
                           capture_output=True,text=True,errors='replace')
        if p.returncode:
            raise RuntimeError(p.stderr or str(p.returncode))
        label,prob=p.stdout.split()
        return int(label),float(prob)

def samples(folder):
    images,sounds={},{}
    for line in (folder/'test.tsv').read_text(encoding='utf-8').splitlines():
        label,_,image,sound=line.split('\t')
        images.setdefault(int(label)//2%2,folder/image)
        sounds.setdefault(int(label)%2,folder/sound)
    return images,sounds

def probe(exe):
    imgs,wavs=samples(ROOT/'order')
    for i in range(8):
        result,prob=predict(exe,'order.model',['猫追狗','狗追猫'][i//4],imgs[i//2%2],wavs[i%2])
        print(i,result,prob)
        if result!=i:
            raise RuntimeError('Controlled input test failed')

def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    import winsound
    root=tk.Tk()
    root.title('neulon 0.1.3-alpha  ·  多模态实验')
    root.geometry('660x535')
    style=ttk.Style()
    style.configure('.',font=('Microsoft YaHei UI',10))
    panel=ttk.Frame(root,padding=22)
    panel.pack(fill='both',expand=True)
    ttk.Label(panel,text='neulon   /   顺序识别',font=('Microsoft YaHei UI',18,'bold')).pack(anchor='w')
    ttk.Label(panel,text='切换输入后点击预测。模型只训练过下列八种合成组合。').pack(anchor='w',pady=8)
    opts=[['猫追狗','狗追猫'],['横条','竖条'],['低音 → 高音','高音 → 低音']]
    fields=[tk.StringVar(value=v[0]) for v in opts]
    imgs,wavs=samples(ROOT/'order')
    def resolve(i):
        s=fields[i].get()
        if i and s in opts[i]:
            return (imgs if i==1 else wavs)[opts[i].index(s)]
        return s or '-'
    def pick(i):
        path=filedialog.askopenfilename(filetypes=[('BMP','*.bmp') if i==1 else ('WAV','*.wav')])
        if path:
            fields[i].set(path)
            preview()
    def play():
        try:
            winsound.PlaySound(str(resolve(2)),winsound.SND_FILENAME|winsound.SND_ASYNC)
        except Exception as exc:
            messagebox.showerror('播放失败',str(exc))
    def preview(*_):
        result.set('输入已改变，请重新预测')
        canvas.delete('all')
        try:
            data=features.image(Path(resolve(1)))
            for i,f in enumerate(data):
                x,y=(i%16)*8,(i//16)*8
                c='#%02x%02x%02x'%((round(127.5*(f+1)),)*3)
                canvas.create_rectangle(x,y,x+8,y+8,fill=c,outline='')
        except (OSError,ValueError,features.struct.error):
            pass
    def submit():
        try:
            label,prob=predict('build-014/neulon-cli.exe','order.model',*(resolve(i) for i in range(3)))
            result.set(f'类别 {label}    Softmax {prob:.2%}\n'+
                       '  ·  '.join((opts[0][label//4],opts[1][label//2%2],opts[2][label%2])))
        except Exception as exc:
            messagebox.showerror('推理失败',str(exc))
    for i,name in enumerate(['文字','图像','声音']):
        row=ttk.Frame(panel)
        row.pack(fill='x',pady=5)
        ttk.Label(row,text=name,width=6).pack(side='left')
        combo=ttk.Combobox(row,values=opts[i],textvariable=fields[i],width=36)
        combo.pack(side='left')
        if i:
            ttk.Button(row,text='选择文件',command=lambda i=i:pick(i)).pack(side='left',padx=4)
        if i==2:
            ttk.Button(row,text='播放',command=play).pack(side='left')
    view=ttk.Frame(panel)
    view.pack(fill='x',pady=14)
    canvas=tk.Canvas(view,width=128,height=128,highlightthickness=0)
    canvas.pack(side='left')
    result=tk.StringVar()
    ttk.Label(view,textvariable=result,font=('Microsoft YaHei UI',12)).pack(side='left',padx=18)
    for field in fields:
        field.trace_add('write',preview)
    ttk.Button(panel,text='预测这组输入',command=submit).pack(fill='x',ipady=6)
    ttk.Label(panel,text='预览为模型接收的 16×16 灰度图。分数仅表示八类中的相对概率。').pack(anchor='w',pady=12)
    preview()
    submit()
    root.mainloop()

if __name__=='__main__':
    if len(sys.argv)>1:
        probe(Path(sys.argv[1]).resolve())
    else:
        gui()
