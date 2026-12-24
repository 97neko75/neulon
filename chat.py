import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import os
import lm

os.chdir(lm.ROOT)
app=tk.Tk()
app.title('neulon   /   0.1.2-alpha fix1')
app.geometry('790x590')
app.minsize(650,420)
app.configure(bg='#f2f5fa')
mode=tk.StringVar(value='多轮对话')
path=tk.StringVar(value='tiny')
temp=tk.DoubleVar(value=0)
font=('Microsoft YaHei UI',11)
top=tk.Frame(app,bg='#11283e',padx=20,pady=14)
top.pack(fill='x')
tk.Label(top,text='neulon',font=('Segoe UI',19,'bold'),fg='#7ce4cd',bg='#11283e').pack(side='left')
tk.Label(top,text='0.1.2-alpha fix1   /   本地语言实验',font=font,bg='#11283e',fg='white').pack(side='right')
bar=ttk.Frame(app,padding=10)
bar.pack(fill='x')
sel=ttk.Combobox(bar,values=['多轮对话','文本续写'],state='readonly',textvariable=mode,width=12)
sel.pack(side='left',padx=4)
box=tk.Text(app,wrap='word',font=font,relief='flat',padx=18,pady=15,spacing3=6,state='disabled')
box.pack(fill='both',expand=True,padx=15,pady=8)
box.tag_config('bot',foreground='#007569')
box.tag_config('user',foreground='#284899')
bottom=ttk.Frame(app,padding=12)
bottom.pack(fill='x')
field=ttk.Entry(bottom,font=font)
field.pack(side='left',fill='x',expand=True)
def write(msg,tag='bot'):
    box.configure(state='normal')
    box.insert('end',msg+'\n',tag)
    box.configure(state='disabled')
    box.see('end')
session=None
def reset(*_):
    global session
    if session:
        session.close()
        session=None
    box.configure(state='normal')
    box.delete('1.0','end')
    box.configure(state='disabled')
    hint='试试「我喜欢猫」，再问「我喜欢什么」。' if mode.get()=='多轮对话' else '试试「小猫走到窗边」。'
    write('模型目录  '+path.get()+'\n小语料演示，未见过的输入可能输出无意义文字。\n'+hint+'\n')
    field.focus_set()
def switch(*_):
    path.set('tiny' if mode.get()=='多轮对话' else 'story')
    reset()
def choose():
    folder=filedialog.askdirectory()
    if folder:
        path.set(os.path.relpath(folder) if Path(folder).drive==Path.cwd().drive else folder)
        reset()
def send(*_):
    global session
    prompt=field.get().strip()
    if not prompt:
        return
    field.delete(0,'end')
    write('你    '+prompt,'user')
    try:
        if session is None:
            session=lm.Chat(path.get())
        text=lm.reply(session,prompt,mode.get()=='文本续写',temp=temp.get())
        write('neulon    '+(text or '（生成结束）')+'\n')
    except Exception as e:
        messagebox.showerror('推理失败',str(e))
        session=None
def quit_app():
    if session:
        session.close()
    app.destroy()
sel.bind('<<ComboboxSelected>>',switch)
ttk.Button(bar,text='模型目录',command=choose).pack(side='left',padx=4)
ttk.Button(bar,text='清空上下文',command=reset).pack(side='left',padx=4)
tk.Scale(bar,variable=temp,from_=0,to=1.5,resolution=.05,orient='horizontal',length=130).pack(side='right')
ttk.Label(bar,text='温度').pack(side='right')
ttk.Button(bottom,text='发送',command=send).pack(side='right',padx=6)
field.bind('<Return>',send)
app.protocol('WM_DELETE_WINDOW',quit_app)
reset()
app.mainloop()
