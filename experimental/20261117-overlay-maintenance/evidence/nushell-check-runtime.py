#!/usr/bin/env python3
import http.server,json,os,pathlib,socket,sqlite3,ssl,subprocess,tempfile,threading
assert socket.gethostname()=='ansgar' and os.uname().machine=='alpha'
assert pathlib.Path('/etc/machine-id').read_text().strip()=='182a64e422855e1c38a75c516812d25b'
base=pathlib.Path('/root/rust-alpha-packages-r4-20261114')
root=pathlib.Path(tempfile.mkdtemp(prefix='nushell-smoke-',dir=base))
env=os.environ.copy()
for name in ['http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','SSL_CERT_FILE','SSL_CERT_DIR']:env.pop(name,None)
env.update(NO_PROXY='*',no_proxy='*',NO_COLOR='1',TERM='dumb',XDG_CONFIG_HOME=str(root/'config'),XDG_CACHE_HOME=str(root/'cache'),XDG_DATA_HOME=str(root/'data'))
nu='/usr/bin/nu'
def run(code,extra=None,stdin=None,expect=0):
 e=env.copy();e.update(extra or {})
 cmd=[nu,'--no-config-file','--no-history']
 if stdin is not None:cmd+=['--stdin']
 r=subprocess.run(cmd+['-c',code],cwd=root,env=e,input=stdin,text=True,capture_output=True,timeout=120)
 assert (r.returncode==0) if expect==0 else (r.returncode!=0),(code,r.returncode,r.stdout,r.stderr)
 return r

def check(label,code,expected,**kwargs):
 r=run(code,**kwargs);value=json.loads(r.stdout);assert value==expected,(label,value,expected,r.stderr);print('PASS',label,flush=True)
print(subprocess.check_output([nu,'--version'],text=True).strip(),flush=True)
check('structured pipeline','[{name: "Ångström", n: 2} {name: "β", n: 3}] | get n | math sum | to json',5)
check('Unicode','"Alpha λ" | str upcase | to json','ALPHA Λ')
check('streamed JSON','from json | get items | math sum | to json',10,stdin='{"items":[1,2,3,4]}')
check('child exit status',"^/bin/sh -c 'exit 7' | complete | get exit_code | to json",7)
check('environment propagation',"with-env {RUST_ALPHA_PROBE: 'yes'} { ^/bin/sh -c 'printf %s \"$RUST_ALPHA_PROBE\"' } | to json",'yes')
(root/'fixture.txt').write_text('Alpha λ\n')
check('filesystem traversal/copy','mkdir nested; cp fixture.txt nested/copy.txt; open --raw nested/copy.txt | to json','Alpha λ\n')
run('{value: 42, label: "λ"} | save output.json');assert json.loads((root/'output.json').read_text())=={'value':42,'label':'λ'};print('PASS JSON file output',flush=True)
with sqlite3.connect(root/'fixture.db') as db:
 db.execute('create table items (name text, n integer)');db.executemany('insert into items values (?,?)',[('λ',2),('Alpha',1)])
check('SQLite','open fixture.db | query db "SELECT name,n FROM items ORDER BY n" | to json',[{'name':'Alpha','n':1},{'name':'λ','n':2}])
check('process listing','ps | where pid == $nu.pid | length | to json',1)
mem=int(next(l.split()[1] for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemTotal:')))*1024
check('memory statistics','sys mem | get total | into int | to json',mem)
st=os.statvfs('/')
check('filesystem block totals','sys disks | where mount == "/" | get total | each { into int } | to json',[st.f_blocks*st.f_frsize])
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  data=json.dumps({'message':'Alpha λ','value':42}).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def log_message(self,*args):pass
servers=[]
try:
 http_server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);servers.append(http_server);threading.Thread(target=http_server.serve_forever,daemon=True).start()
 check('local HTTP',f'http get http://127.0.0.1:{http_server.server_port}/ | to json',{'message':'Alpha λ','value':42})
 cert=root/'cert.pem';key=root/'key.pem'
 subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1','-subj','/CN=localhost','-addext','subjectAltName=DNS:localhost,IP:127.0.0.1','-addext','basicConstraints=critical,CA:TRUE','-keyout',str(key),'-out',str(cert)],check=True,capture_output=True)
 https=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(cert,key);https.socket=ctx.wrap_socket(https.socket,server_side=True);servers.append(https);threading.Thread(target=https.serve_forever,daemon=True).start()
 code=f'http get https://127.0.0.1:{https.server_port}/ | to json'
 rejected=run(code,expect=1);assert 'certificate verify failed' in rejected.stderr,rejected.stderr;print('PASS untrusted TLS certificate rejected',flush=True)
 # Nushell native-tls selects ureq WebPki roots; SSL_CERT_FILE is not a custom-root API.
 check('verified public HTTPS','http get --max-time 30sec https://example.com | str contains "Example Domain" | to json',True)
 print('LIMIT: custom local CA via SSL_CERT_FILE unsupported by selected upstream TLS configuration',flush=True)
finally:
 for server in servers:server.shutdown();server.server_close()
run('this-command-does-not-exist-alpha-probe',expect=1);print('PASS invalid command status',flush=True)
print('Nushell runtime smoke: PASS (not full suite)',flush=True)
