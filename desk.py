"""Local multimodal demo. The GUI never computes the answers."""
import os, sys, tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import features, omni
from concurrent.futures import ThreadPoolExecutor

os.chdir(omni.ROOT)
root=tk.Tk()
root.title('neulon 0.1.3-alpha')
root.geometry('940x670')
root.minsize(810,590)
navy='#13283b'
ink='#183046'
muted='#52687a'
teal='#006c66'
bg='#edf2f5'
root.configure(bg=bg)
font=('Microsoft YaHei UI',11)
root.option_add('*Font',font)
style=ttk.Style()
style.configure('TButton',padding=(7,5))
top=tk.Frame(root,bg=navy,padx=20,pady=12)
top.pack(fill='x')
tk.Label(top,text='neulon',bg=navy,fg='#80ebce',font=('Segoe UI',20,'bold')).pack(side='left')
tk.Label(top,text='0.1.3-alpha   /   多模态实验室',bg=navy,fg='white').pack(side='right')
side=tk.Frame(root,bg='white',padx=14,pady=12,width=240)
side.pack(side='left',fill='y',padx=(16,8),pady=16)
main=tk.Frame(root,bg=bg)
main.pack(side='right',fill='both',expand=True,padx=(8,16),pady=16)
model=tk.StringVar(value='joint-1m')
paths=[tk.StringVar(value='order/test0.bmp'),tk.StringVar(value='order/test0.wav')]
labels=['图像','音频']
canvases=[]
worker=ThreadPoolExecutor(max_workers=1)
busy=False
session=None
loaded=None
def draw(i):
    canvas=canvases[i]
    canvas.delete('all')
    if not paths[i].get():
        canvas.create_text(107,48,text='未选择'+labels[i],fill=muted)
        return
    try:
        values=[features.image,features.audio][i](Path(paths[i].get()))
        for j,v in enumerate(values):
            if i==0:
                x=59+j%16*6
                y=j//16*6
                col='#%02x%02x%02x'%((max(0,min(255,round((v+1)*127.5))),)*3)
                canvas.create_rectangle(x,y,x+6,y+6,fill=col,outline='')
            else:
                x=3+j//16*13
                y=(15-j%16)*6
                t=min(1,max(0,v*2))
                col='#%02x%02x%02x'%(int(21+70*t),int(44+199*t),int(68+118*t))
                canvas.create_rectangle(x,y,x+13,y+6,fill=col,outline='')
    except Exception as e:
        paths[i].set('')
        messagebox.showerror('无法读取文件',str(e))
def attach(i,path):
    paths[i].set(str(path))
    draw(i)
def choose(i):
    path=filedialog.askopenfilename(filetypes=[('BMP','*.bmp') if not i else ('WAV','*.wav')])
    if path:
        attach(i,path)
def play():
    if sys.platform=='win32' and paths[1].get():
        import winsound
        try:
            winsound.PlaySound(paths[1].get(),winsound.SND_FILENAME|winsound.SND_ASYNC)
        except RuntimeError as e:
            messagebox.showerror('播放失败',str(e))
def title(text):
    tk.Label(side,text=text,bg='white',fg=ink,font=('Microsoft YaHei UI',10,'bold')).pack(anchor='w',pady=(5,4))
title('模型')
select=ttk.Combobox(side,textvariable=model,values=['joint-1m','joint'],state='readonly',width=20)
select.pack(fill='x')
for i in range(2):
    title(['图像  ·  灰度预览','音频  ·  Mel 频谱'][i])
    canvas=tk.Canvas(side,width=214,height=96,highlightthickness=0,bg=bg)
    canvas.pack()
    canvases.append(canvas)
    draw(i)
    row=tk.Frame(side,bg='white')
    row.pack(fill='x',pady=3)
    for name,fn in [('选择',lambda i=i:choose(i)),('移除',lambda i=i:attach(i,''))]+([('播放',play)] if i and sys.platform=='win32' else []):
        ttk.Button(row,text=name,width=5,command=fn).pack(side='left',padx=1)
title('切换示例')
for i,items in enumerate([('横条','竖条'),('低到高','高到低')]):
    line=tk.Frame(side,bg='white')
    line.pack(fill='x')
    for j,text in enumerate(items):
        path=['order/test0.bmp','order/test2.bmp','order/test0.wav','order/test1.wav'][i*2+j]
        ttk.Button(line,text=text,command=lambda i=i,p=path:attach(i,p)).pack(side='left',expand=True,fill='x')
status=tk.StringVar(value='就绪')
tk.Label(main,textvariable=status,bg=bg,fg=muted,anchor='w').pack(fill='x',pady=(0,8))
log=tk.Text(main,wrap='word',height=10,width=30,padx=16,pady=16,relief='flat',fg=ink,state='disabled',spacing3=6)
log.pack(fill='both',expand=True)
log.tag_config('ai',foreground=teal)
log.tag_config('hint',foreground=muted)
def write(text,tag=''):
    log.configure(state='normal')
    log.insert('end',text+'\n',tag)
    log.configure(state='disabled')
    log.see('end')
def clear(*_):
    if busy:
        return
    if session:
        session.history.clear()
    log.configure(state='normal')
    log.delete('1.0','end')
    log.configure(state='disabled')
    write('先发送下方问题，再切换一张图片或一段声音。','hint')
    write('演示模型训练过条纹和双音。自由聊天请先移除两个附件。','hint')
    status.set('就绪   /   '+model.get())
select.bind('<<ComboboxSelected>>',clear)
def query(folder,text,img,aud):
    global session,loaded
    if folder!=loaded or not session:
        if session:
            session.close()
        session=None
        session=omni.Chat(folder)
        loaded=folder
    answer=session.generate(text,img,aud)
    return answer,session.uncertain
def finish(task):
    global busy
    if not task.done():
        root.after(35,finish,task)
        return
    try:
        answer,uncertain=task.result()
        write('neulon    '+(answer or '（空输出）'),'ai')
        status.set('低置信度，未写入历史' if uncertain else '完成   /   '+model.get())
    except Exception as e:
        status.set('生成失败')
        write(str(e),'hint')
    busy=False
    select.configure(state='readonly')
    send.configure(state='normal')
    field.focus_set()
def submit(*_):
    global busy
    if busy or not field.get().strip():
        return
    text=field.get().strip()
    files=[x.get() for x in paths]
    busy=True
    send.configure(state='disabled')
    select.configure(state='disabled')
    status.set('本地生成中…')
    write('你    '+text)
    if any(files):
        write('  ·  '.join(Path(x).name for x in files if x),'hint')
    field.delete(0,'end')
    finish(worker.submit(query,model.get(),text,*files))
def set_text(t):
    field.delete(0,'end')
    field.insert(0,t)
bar=tk.Frame(main,bg=bg)
bar.pack(fill='x',pady=10)
for q in ('图里是什么？','声音怎么变？','描述图像和声音'):
    ttk.Button(bar,text=q,command=lambda t=q:set_text(t)).pack(side='left',padx=2)
ttk.Button(bar,text='重置',command=clear).pack(side='right')
row=tk.Frame(main,bg=bg)
row.pack(fill='x')
field=ttk.Entry(row,font=font)
field.pack(side='left',fill='x',expand=True,ipady=7)
field.bind('<Return>',submit)
send=tk.Button(row,text='发送',command=submit,bg=teal,fg='white',relief='flat',padx=20,pady=6)
send.pack(side='right',padx=(6,0))
def close():
    if busy:
        root.after(75,close)
        return
    worker.shutdown()
    if session:
        session.close()
    root.destroy()
root.protocol('WM_DELETE_WINDOW',close)
clear()
set_text('描述图像和声音')
field.focus_set()
if __name__=='__main__':
    root.mainloop()
