from pathlib import Path
import hashlib,json,shutil,importlib.util
w=Path(__file__).resolve().parent
root=Path('rust_alpha_stuff/experimental/20261114-post-r4')
d=root/'overlay/eclass/alpha-rust'
shutil.copyfile(w/'rustix-1.1.5.patch',d/'rustix-1.1.5.patch')
files=['src/backend/libc/thread/'+n for n in ['alpha_uapi.rs','futex.rs','mod.rs','syscalls.rs']]+['src/thread/'+n for n in ['libcap.rs','prctl.rs','setns.rs']]
hashes={f:hashlib.sha256((w/'patched'/f).read_bytes()).hexdigest() for f in files}
(d/'rustix-1.1.5-thread-files.json').write_text(json.dumps(hashes,indent=2)+'\n')
f=d/'check-dependencies.py';s=Path('rust_alpha_stuff/experimental/20261114-r4/overlay/eclass/alpha-rust/check-dependencies.py').read_text().replace('import json\n','import json\nimport hashlib\n')
s=s.replace("'0.39.5'}", "'0.39.5', '0.39.6'}")
s=s.replace("{'process', 'runtime', 'io_uring'}","{'process', 'runtime', 'io_uring', 'thread'}")
anchor="        if name == 'nix':\n"
insert='''        if name == 'rustix' and version == '1.1.5' and 'thread' in features:
            # A private directory alone is insufficient: an older signal-only
            # patch still leaves 109 unresolved raw UAPI references in thread.
            crate_dir = Path(p['manifest_path']).parent
            manifest = Path(__file__).with_name('rustix-1.1.5-thread-files.json')
            expected_files = json.loads(manifest.read_text())
            for relative, digest in expected_files.items():
                source = crate_dir / relative
                if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                    errors.append('rustix 1.1.5 thread: apply the current Alpha libc threading patch; stale or missing ' + relative)
                    break
'''
assert anchor in s;s=s.replace(anchor,insert+anchor);f.write_text(s)
# Test the actual feature graph against corrected and stale paths.
spec=importlib.util.spec_from_file_location('preflight',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
meta=json.loads(Path('work/nushell-rust-es40/reference/metadata.json').read_text())
# Isolate Rustix so unrelated remote source paths do not pollute the fixture.
p=next(p for p in meta['packages'] if p['name']=='rustix' and p['version']=='1.1.5')
n=next(n for n in meta['resolve']['nodes'] if n['id']==p['id']);assert 'thread' in n['features']
meta={'packages':[p],'workspace_members':[p['id']],'resolve':{'root':p['id'],'nodes':[dict(n,deps=[])]}}
t=w/'preflight-work';t.mkdir(exist_ok=True)
dest=t/'alpha-rustix-1.1.5'
if dest.exists():shutil.rmtree(dest)
shutil.copytree(w/'patched',dest)
p['manifest_path']=str(dest/'Cargo.toml')
assert not m.check(meta,t),m.check(meta,t)
(dest/'src/backend/libc/thread/alpha_uapi.rs').unlink()
assert any('stale or missing' in e for e in m.check(meta,t))
p['manifest_path']=str(w/'rustix-compiler/Cargo.toml')
assert any('alpha-rust_patch_crate' in e for e in m.check(meta,t))
print('Preflight PASS: exact Nushell Rustix features; fixed accepted; stale private copy and unpatched SDK rejected')
