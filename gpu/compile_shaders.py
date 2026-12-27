"""Regenerate embedded SPIR-V using glslc from the Vulkan SDK."""
from pathlib import Path
import argparse, struct, subprocess, tempfile
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("--compiler",default="glslc")
args=p.parse_args()
for name in ("compute","gemm","matvec"):
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)/(name+".spv")
        subprocess.run([args.compiler,"--target-env=vulkan1.0","-O",str(root/(name+".comp")),"-o",str(out)],check=True)
        b=out.read_bytes()
        assert len(b)%4==0 and b[:4]==bytes.fromhex("03022307")
        words=struct.unpack("<"+"I"*(len(b)//4),b)
        (root/(name+".inc")).write_text("inline constexpr uint32_t "+name+"_spv[] = {\n"+
          "".join("  "+", ".join(f"0x{x:08x}u" for x in words[i:i+8])+",\n"
                  for i in range(0,len(words),8))+"};\n",encoding="utf8")
