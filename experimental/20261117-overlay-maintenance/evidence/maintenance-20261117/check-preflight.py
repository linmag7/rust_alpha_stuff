from pathlib import Path
import importlib.util,tempfile,shutil
p=Path.cwd();r=p/'rust_alpha_stuff/experimental/20261117-overlay-maintenance';f=r/'overlay/eclass/alpha-rust/check-dependencies.py'
s=importlib.util.spec_from_file_location('checker',f);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
w=Path(tempfile.mkdtemp(prefix='checker-',dir=p/'work/overlay-maintenance-20261117'))
def graph(name,ver,path,features,dev=False):
 return {'packages':[{'id':'root','name':'app','version':'1','manifest_path':str(w/'Cargo.toml')},{'id':'dep','name':name,'version':ver,'manifest_path':str(path/'Cargo.toml')}],'resolve':{'root':'root','nodes':[{'id':'root','deps':[{'pkg':'dep','dep_kinds':[{'kind':'dev' if dev else None}]}]},{'id':'dep','features':features,'deps':[]}]}}
cb=w/'alpha-crossbeam-channel-0.5.17';shutil.copytree(p/'work/jj-rust-es40/private/crossbeam-channel-0.5.17',cb)
assert not m.check(graph('crossbeam-channel','0.5.17',cb,['std']),w)
(cb/'src/channel.rs').write_text('stale')
assert m.check(graph('crossbeam-channel','0.5.17',cb,['std']),w)
assert not m.check(graph('crossbeam-channel','0.5.17',cb,[]),w)
assert not m.check(graph('crossbeam-channel','0.5.17',cb,['std'],True),w)
assert not m.check(graph('crossbeam-channel','0.5.99',cb,['std']),w)
nix=w/'alpha-nix-0.29.0';nix.mkdir();(nix/'Cargo.toml').touch()
assert not m.check(graph('nix','0.29.0',nix,['fs']),w)
assert m.check(graph('nix','0.29.0',w/'vendor',['fs']),w)
assert not m.check(graph('nix','0.29.0',w/'vendor',['mman']),w)
assert not m.check(graph('nix','0.29.0',w/'vendor',['fs'],True),w)
print('PASS: correct version/path/hash; stale guard rejected; fs-only nix scope; inactive/dev/unaffected paths unchanged')
