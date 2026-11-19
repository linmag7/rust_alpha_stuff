#!/usr/bin/env python3
import os,pathlib,re,socket,subprocess,tempfile,time
assert socket.gethostname()=='ansgar' and os.uname().machine=='alpha'
assert pathlib.Path('/etc/machine-id').read_text().strip()=='182a64e422855e1c38a75c516812d25b'
b=pathlib.Path('/root/rust-alpha-packages-r4-20261114');root=pathlib.Path(tempfile.mkdtemp(prefix='starship-smoke-',dir=b));repo=root/'Alpha-λ';repo.mkdir();cfg=root/'starship.toml'
env=os.environ.copy();env.update(PWD=str(repo),STARSHIP_CONFIG=str(cfg),STARSHIP_CACHE=str(root/'cache'),STARSHIP_SHELL='bash',TERM='xterm-256color',NO_COLOR='1',GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL='/dev/null',LC_ALL='C.UTF-8')
for key in ['GIT_DIR','GIT_WORK_TREE','GIT_INDEX_FILE']:env.pop(key,None)
def run(args,ok=True):
 r=subprocess.run(args,cwd=repo,env=env,text=True,capture_output=True,timeout=60)
 if ok:assert r.returncode==0,(args,r.stdout,r.stderr)
 return r

def star(*args):return re.sub(r'\x1b\[[0-9;]*m','',run(['/usr/bin/starship',*args]).stdout)
def git(*args):return run(['/usr/bin/git',*args]).stdout.strip()
git('init','-b','alpha-test');git('config','user.name','Alpha fixture');git('config','user.email','fixture@example.invalid');(repo/'tracked').write_text('original\n');git('add','tracked');git('commit','-m','disposable smoke fixture')
config='''add_newline = false
command_timeout = 10000
scan_timeout = 10000
format = "$directory|$git_branch|$git_status|$status|${custom.probe}"
[directory]
format = "$path"
truncation_length = 1
[git_branch]
format = "$branch"
[git_status]
format = "$all_status"
modified = "M"
untracked = "U"
staged = "S"
[status]
disabled = false
format = "$status"
[custom.probe]
when = true
command = "printf 'Alpha λ'"
shell = ["/bin/sh"]
format = "$output"
'''
cfg.write_text(config)
print(star('--version').strip(),flush=True)
assert star('module','git_branch')=='alpha-test';print('PASS Git branch (gix)',flush=True)
assert star('module','git_status')=='';print('PASS clean Git status',flush=True)
(repo/'tracked').write_text('modified\n');(repo/'untracked').write_text('new\n');s=star('module','git_status');assert 'M' in s and 'U' in s,s
print('PASS modified and untracked Git status',flush=True)
git('add','untracked');assert 'S' in star('module','git_status');print('PASS staged Git status',flush=True)
prompt=star('prompt','--status','7');assert 'Alpha-λ' in prompt and 'alpha-test' in prompt and '|7|' in prompt and 'Alpha λ' in prompt,prompt;print('PASS Unicode directory, exit status and custom command prompt',flush=True)
for shell in ['bash','fish','zsh']:
 text=star('completions',shell);assert len(text)>100
print('PASS completion generation (not activated)',flush=True)
# Deliberately bounded disposable child; verify timeout rather than hanging a prompt.
cfg.write_text(config.replace('command_timeout = 10000','command_timeout = 100').replace("printf 'Alpha λ'","sleep 2; printf SHOULD_NOT_APPEAR"))
start=time.monotonic();out=star('module','custom.probe');assert 'SHOULD_NOT_APPEAR' not in out and time.monotonic()-start<10,out
print('PASS custom-command timeout',flush=True)
print('Starship runtime smoke: PASS (not full suite)',flush=True)
