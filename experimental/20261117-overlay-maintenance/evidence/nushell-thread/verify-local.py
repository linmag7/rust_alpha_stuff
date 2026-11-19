from pathlib import Path
import shutil,subprocess,hashlib,json
w=Path(__file__).resolve().parent
base=w/'rustix-compiler'; dest=w/'patch-check'
if dest.exists():shutil.rmtree(dest)
shutil.copytree(base,dest)
p=Path('rust_alpha_stuff/experimental/20261114-post-r4/overlay/eclass/alpha-rust/rustix-1.1.5.patch').resolve()
subprocess.run(['patch','-p1','--fuzz=0','--batch','-i',str(p)],cwd=dest,check=True)
for f in (w/'patched').rglob('*.rs'):
 assert f.read_bytes()==(dest/f.relative_to(w/'patched')).read_bytes(),f
print('PASS: full patch applies to exact installed SDK source with zero fuzz; matches candidate')
