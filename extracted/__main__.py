# SPDX-License-Identifier: Apache-2.0
"""Yuzu Pico desktop player and command line."""
import sys,runpy
if len(sys.argv)>1:
    runpy.run_module('yuzu_tts',run_name='__main__')
    raise SystemExit

import tkinter as tk
from tkinter import filedialog,messagebox
from pathlib import Path
import io,wave,threading,queue,os
if sys.platform=='win32':
    import winsound
ink='#173f31'
paper='#fbfaf1'
green='#215641'
lime='#ffcd89'
app=tk.Tk()
app.title('Yuzu Pico')
app.configure(bg=paper)
app.minsize(565,425)
app.geometry('620x462')
app.option_add('*Font','{Segoe UI} 11')
def row():
    f=tk.Frame(app,bg=paper)
    f.pack(fill='x',padx=30)
    return f
def label(f,s,size=11,color=ink,**opts):
    return tk.Label(f,text=s,bg=paper,fg=color,font=('Segoe UI',size,'bold' if size>=20 else 'normal'),**opts)
bar=row()
bar.pack_configure(pady=(23,10))
logo=tk.Canvas(bar,width=47,height=48,bg=paper,highlightthickness=0)
logo.pack(side='left',padx=(0,10))
logo.create_oval(4,12,42,46,fill='#ff9b31',outline='')
logo.create_oval(22,4,42,13,fill=green,outline='')
for x in (17,28):logo.create_oval(x,25,x+2,29,fill=ink,outline='')
label(bar,'Yuzu Pico',22).pack(side='left')
label(bar,'ENGLISH    /    24 KHZ',9).pack(side='right')
label(row(),'Write a sentence. Spell out numbers and symbols.',11).pack(side='left',pady=(4,9))
box=tk.Text(app,wrap='word',font=('Segoe UI',16),fg=ink,bg='white',insertbackground=ink,padx=17,pady=14,relief='flat',height=4,highlightthickness=1,highlightbackground='#c7d6ca',highlightcolor=green,undo=True)
box.pack(padx=30,fill='both',expand=True)
box.insert('1.0',"A little further along the road we saw the lights of the town.")
box.focus_set()
status=tk.StringVar(value='Loading voice…')
count=tk.StringVar()
info=row()
info.pack_configure(pady=(7,17))
label(info,'',10,textvariable=status).pack(side='left')
label(info,'',10,textvariable=count).pack(side='right')
actions=row()
actions.pack_configure(pady=(0,12))
def button(title,command,dark=False):
    b=tk.Button(actions,text=title,command=command,relief='flat',borderwidth=0,padx=18,pady=10,bg=green if dark else lime,fg='white' if dark else ink,activebackground='#f2ce4d',activeforeground=ink,cursor='hand2',state='disabled')
    b.pack(side='left',padx=(0,9))
    return b
msgs=queue.Queue()
record=None
engine=None
extra=os.getenv('YUZU_MINI_DICT')
use_full=tk.BooleanVar(value=False)
exact=tk.BooleanVar(value=False)
selected=None
busy=False
def worker(text=None,full=False,aligned=False):
    global engine,selected
    try:
        if engine is None or selected!=(full,aligned):
            import torch
            from yuzu_tts import YuzuPico,YuzuExact
            torch.set_num_threads(1)
            engine=(YuzuExact if aligned else YuzuPico)(extra if full else None)
            selected=full,aligned
        if text is None:
            msgs.put(('ready',None))
        else:
            import numpy as np
            audio=engine.say(text)
            stream=io.BytesIO()
            with wave.open(stream,'wb') as sink:
                sink.setparams((1,2,24000,0,'NONE',''))
                sink.writeframes(np.floor(audio*32768).clip(-32768,32767).astype('<i2').tobytes())
            msgs.put(('audio',(text,stream.getvalue(),len(audio)/24000,full,aligned)))
    except Exception as exc:
        msgs.put(('error',str(exc)))
def current():
    return box.get('1.0','end-1c').strip()
def update(event=None):
    text=current()
    count.set(f'{len(text)} / 500')
    go.configure(state='normal' if engine and not busy and 0<len(text)<=500 else 'disabled')
    save.configure(state='normal' if record and text==record[0] and record[3:]==(use_full.get(),exact.get()) and not busy else 'disabled')
def play():
    global busy
    if go['state']=='disabled':return
    busy=True
    status.set('Making speech…')
    update()
    threading.Thread(target=worker,args=(current(),use_full.get(),exact.get()),daemon=True).start()
def store():
    path=filedialog.asksaveasfilename(title='Save speech',defaultextension='.wav',filetypes=[('WAV audio','*.wav')],initialfile='Yuzu Pico.wav')
    if path:
        try:
            Path(path).write_bytes(record[1])
            status.set('WAV saved')
        except OSError as e:messagebox.showerror('Save failed',str(e))
def poll():
    global record,busy
    try:kind,val=msgs.get_nowait()
    except queue.Empty:pass
    else:
        busy=False
        if kind=='error':
            status.set('Could not generate speech')
            messagebox.showerror('Yuzu Pico',val)
        elif kind=='ready':status.set('Ready')
        else:
            record=val
            status.set(f'{val[2]:.2f} seconds  /  Mono WAV')
            if sys.platform=='win32':
                threading.Thread(target=winsound.PlaySound,args=(val[1],winsound.SND_MEMORY),daemon=True).start()
        update()
    app.after(60,poll)
go=button('Speak' if sys.platform=='win32' else 'Generate',play,True)
save=button('Save WAV',store)
tk.Checkbutton(actions,text='Original rounding',variable=exact,command=update,bg=paper,fg=ink,activebackground=paper,selectcolor=paper).pack(side='left')
if extra and Path(extra).is_file():
    tk.Checkbutton(actions,text='Mini dictionary',variable=use_full,command=update,bg=paper,fg=ink,activebackground=paper,selectcolor=paper).pack(side='right')
label(row(),'Ctrl + Enter to generate     /     Runs offline on your CPU',9).pack(side='left',pady=(0,20))
box.bind('<KeyRelease>',update)
box.bind('<<Modified>>',lambda e:(update(),box.edit_modified(False)))
box.bind('<Control-Return>',lambda e:(play(),'break')[1])
update()
threading.Thread(target=worker,daemon=True).start()
poll()
app.mainloop()
