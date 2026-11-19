from pathlib import Path
import importlib.util,tempfile,shutil,json
p=Path.cwd();b=p/'rust_alpha_stuff/experimental/20261116-post-maintenance';f=b/'overlay/eclass/alpha-rust/check-dependencies.py'
spec=importlib.util.spec_from_file_location('preflight',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
w=p/'work/crossbeam-guard-20261116';root=Path(tempfile.mkdtemp(prefix='preflight-',dir=w))
def graph(ver,path,features=['std'],dev=False):
 return {'packages':[{'id':'root','name':'app','version':'1','manifest_path':str(root/'Cargo.toml')},{'id':'cb','name':'crossbeam-channel','version':ver,'manifest_path':str(path/'Cargo.toml')}],'resolve':{'root':'root','nodes':[{'id':'root','deps':[{'pkg':'cb','dep_kinds':[{'kind':'dev' if dev else None}]}]},{'id':'cb','features':features,'deps':[]}]}}
for ver in ['0.5.15','0.5.16']:
 target=root/('alpha-crossbeam-channel-'+ver)
 shutil.copytree(w/'retry1/input'/('crossbeam-channel-'+ver),target)
 assert not m.check(graph(ver,target),root)
 assert m.check(graph(ver,w/'retry1/input'/('crossbeam-channel-'+ver)),root) # right content, wrong source
 shutil.copy2(w/'input'/('crossbeam-channel-'+ver)/'src/channel.rs',target/'src/channel.rs')
 assert any('stale' in e for e in m.check(graph(ver,target),root))
 assert not m.check(graph(ver,target,features=[]),root)
 assert not m.check(graph(ver,target,dev=True),root)
 assert not m.check(graph('0.5.99',target),root)
 print(ver+': correct patch accepted; stale/wrong path rejected; no-std/dev/other version unchanged')
