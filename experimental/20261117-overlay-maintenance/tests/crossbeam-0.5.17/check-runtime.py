import os, subprocess, tempfile, pathlib, json
base=pathlib.Path('/root/rust-alpha-maintenance-20261117')
fixture=pathlib.Path(tempfile.mkdtemp(prefix='runtime-',dir=base))
env=os.environ.copy()
for k in list(env):
 if k.startswith(('JJ_', 'GIT_')): del env[k]
env.update(HOME=str(fixture), XDG_CONFIG_HOME=str(fixture/'config'), JJ_CONFIG='', GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', TERM='dumb', NO_COLOR='1')
repo=fixture/'repo'
def run(*args, cwd=None):
 p=subprocess.run(args,cwd=cwd or fixture,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
 print('$', ' '.join(args), '\n',p.stdout,p.stderr,flush=True)
 assert p.returncode==0,(args,p.returncode)
 return p.stdout
print(run('jj','--version'))
run('jj','git','init',str(repo))
def jj(*args): return run('jj','--config','user.name="Alpha fixture"','--config','user.email="alpha-fixture@example.invalid"',*args,cwd=repo)
p=repo/'hello-λ.txt'; p.write_text('Alpha λ\n',encoding='utf8')
assert 'hello-λ.txt' in jj('status')
assert 'Alpha λ' in jj('diff','--git')
jj('describe','-m','Alpha Unicode initial')
jj('new','-m','Second change')
p.write_text('Alpha λ\nsecond line\n',encoding='utf8')
assert 'second line' in jj('diff','--git')
assert 'Alpha Unicode initial' in jj('log','--no-graph')
# Recover a metadata-only operation; do not modify repositories outside fixture.
jj('describe','-m','temporary description')
jj('undo')
assert 'Second change' in jj('log','-r','@','--no-graph')
assert 'temporary description' not in jj('log','-r','@','--no-graph')
assert p.read_text()=='Alpha λ\nsecond line\n'
jj('op','log','--limit','5')
jj('new','-m','Clean child')
assert 'no changes' in jj('status').lower()
result={'result':'PASS','fixture':str(fixture),'checks':['Git-backed init','Unicode filename/content','status','diff','describe/new','history','undo metadata operation','file preservation','clean child'], 'limits':'Smoke only; no remote Git, Watchman, full test suite or shell integration'}
(base/'runtime-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
