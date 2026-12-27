"""Integration tests for the optional attention and resident matvec paths."""
import json
import os
from pathlib import Path
import subprocess
import sys

cli=str(Path(sys.argv[1]).resolve())
model=str(Path(__file__).resolve().parent/"demo50"/"model-example")
env=os.environ.copy()
for key in list(env):
    if key.startswith("NEULON_") and key!="NEULON_VK_DEVICE":
        env.pop(key)

def run(args, settings, ok=True):
    p=subprocess.run([cli,*map(str,args)],env=env|settings,capture_output=True,
                     text=True,encoding="utf-8",timeout=300)
    if not ok:
        assert p.returncode!=0, (args,p.stdout)
        return None
    if p.returncode:
        raise AssertionError((args,p.returncode,p.stderr))
    return json.loads(p.stdout)

def infer(prompt,settings):
    return run(["infer-stats50",model,prompt,"--max-tokens",8],settings)

prompts=["你好","我是谁？","你喜欢什么？","Hello world","What is neulon?",
         "请介绍图像和音频","猫🐈与狗","é café","a\nb\tc"]
for prompt in prompts:
    a=infer(prompt,{"NEULON_BACKEND":"cpu","NEULON_CPU_ATTENTION":"reference"})
    b=infer(prompt,{"NEULON_BACKEND":"cpu","NEULON_CPU_ATTENTION":"auto"})
    assert a["text"]==b["text"], (prompt,a["text"],b["text"])
run(["infer-stats50",model,"你好","--max-tokens",2],
    {"NEULON_BACKEND":"cpu","NEULON_CPU_ATTENTION":"invalid"},False)
print("CPU attention output parity:",len(prompts),"prompts")

if "--vulkan" in sys.argv:
    info=run(["vk-info"],{"NEULON_BACKEND":"auto"})
    if not info.get("available"):
        print("Vulkan unavailable, skipped")
        sys.exit(77)
    base={"NEULON_BACKEND":"vulkan","NEULON_KV_REUSE":"1","NEULON_VK_RESIDENT":"1"}
    for prompt in prompts:
        a=infer(prompt,base|{"NEULON_VK_MATVEC":"legacy"})
        b=infer(prompt,base|{"NEULON_VK_MATVEC":"fused"})
        assert a["text"]==b["text"], (prompt,a["text"],b["text"])
        x,y=a["cache"]["gpu"],b["cache"]["gpu"]
        assert x["matvec"]=="legacy" and y["matvec"]=="fused", (x,y)
        assert y["fused_projections"]>0 and y["dispatches"]<x["dispatches"], (x,y)
    run(["infer-stats50",model,"你好","--max-tokens",2],
        base|{"NEULON_VK_MATVEC":"invalid"},False)
    print("Vulkan fused/legacy output parity and dispatch reduction passed")
