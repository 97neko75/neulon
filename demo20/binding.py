"""Small ctypes binding used by the NEULM020 evaluation and integration tests."""
import ctypes as C
import os
from pathlib import Path

class Message(C.Structure):
    _fields_=[("role",C.c_char_p),("content",C.c_char_p)]
class Options(C.Structure):
    _fields_=[("max_tokens",C.c_int),("top_k",C.c_int),("temperature",C.c_float),
              ("top_p",C.c_float),("penalty",C.c_float),("seed",C.c_uint32)]
Callback=C.CFUNCTYPE(C.c_int,C.c_char_p,C.c_void_p)

class Library:
    def __init__(self,path):
        path=Path(path).resolve()
        self.dll_directory=os.add_dll_directory(str(path.parent)) if os.name=="nt" else None
        self.lib=C.CDLL(str(path)); l=self.lib
        def bind(name,args,result):
            fn=getattr(l,name);fn.argtypes=args;fn.restype=result
        p=C.c_void_p;s=C.c_char_p;i=C.c_int;op=C.POINTER(Options)
        bind("nl20_open",[s],p);bind("nl20_close",[p],None);bind("nl20_reset",[p],None)
        bind("nl20_info",[p],s);bind("nl20_integrity",[p],i)
        bind("nl20_text",[p],s);bind("nl_error",[],s)
        bind("nl20_complete",[p,C.POINTER(Message),i,s,s,op,p,p],i)
        bind("nl20_chat",[p,s,s,s,op,p,p],i)
        bind("nl20_render",[p,i,s,s,s,s,op],i)
    def open(self,path):
        h=self.lib.nl20_open(str(path).encode("utf8"))
        if not h: raise RuntimeError(self.lib.nl_error().decode("utf8","replace"))
        return h
    def complete(self,h,messages,image="",audio="",max_tokens=64):
        items=(Message*len(messages))(*(Message(m["role"].encode(),m["content"].encode())
                                        for m in messages))
        o=Options(max_tokens,24,0,.9,1.08,97)
        rc=self.lib.nl20_complete(h,items,len(items),str(image).encode(),str(audio).encode(),
                                  C.byref(o),None,None)
        if rc<0: raise RuntimeError(self.lib.nl_error().decode("utf8","replace"))
        return self.lib.nl20_text(h).decode("utf8"),rc

def library_beside(exe):
    d=Path(exe).resolve().parent
    for name in ("neulon.dll","libneulon.so","libneulon.dylib"):
        if (d/name).exists(): return d/name
    raise FileNotFoundError("neulon shared library")
