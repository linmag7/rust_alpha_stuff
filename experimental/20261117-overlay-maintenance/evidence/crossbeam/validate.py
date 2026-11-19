from pathlib import Path
import os,subprocess,json
b=Path('/root/rust-alpha-crossbeam-20261116-retry1');o=b/'channel-results';o.mkdir(exist_ok=False)
rust='/opt/rust-alpha-experimental/bin/rustc';env=os.environ.copy();env.update(TMPDIR=str(o),RUSTC_BOOTSTRAP='1')
crt=o/'crt';crt.mkdir()
for name in ['crtbegin.o','crtbeginS.o','crtbeginT.o','crtend.o','crtendS.o']:
 path=subprocess.check_output(['/usr/bin/gcc','-print-file-name='+name],text=True).strip()
 import shutil
 shutil.copy2(path,crt/name)
base=[rust,'--edition=2021','-Cpanic=abort','-Clto=off','-Ccodegen-units=3','-Clink-arg=-B'+str(crt)+'/', '-Cllvm-args=-mieee']
def run(args,tag,timeout=3600):
 with (o/(tag+'.log')).open('w') as log:subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=True)
 print(tag+' PASS',flush=True)
utils=b/'input/crossbeam-utils-0.8.22'
run(base+[str(utils/'src/lib.rs'),'--crate-name=crossbeam_utils','--crate-type=rlib','--cfg','feature="std"','-Copt-level=2','-o',str(o/'libcrossbeam_utils.rlib')],'utils')
summary=[]
for ver in ['0.5.15','0.5.16']:
 src=b/'input'/('crossbeam-channel-'+ver)
 lib=o/('libcrossbeam_channel_'+ver.replace('.','_')+'.rlib')
 deps=['--extern','crossbeam_utils='+str(o/'libcrossbeam_utils.rlib'),'-L','dependency='+str(o)]
 run(base+[str(src/'src/lib.rs'),'--crate-name=crossbeam_channel','--crate-type=rlib','--cfg','feature="std"','-Copt-level=2','-o',str(lib)]+deps,ver+'-channel')
 deps+=['--extern','crossbeam_channel='+str(lib)]
 for opt in [0,2,3]:
  binary=o/(ver+'-large-O'+str(opt))
  run(base+[str(b/'input/channel-runtime.rs'),'-Copt-level='+str(opt),'-o',str(binary)]+deps,ver+'-large-O'+str(opt)+'-compile')
  run([str(binary)],ver+'-large-O'+str(opt)+'-run',60)
  assert 'stringop-overread' not in (o/(ver+'-large-O'+str(opt)+'-compile.log')).read_text()
 for test in ['after','tick','select','same_channel','never','iter','ready']:
  binary=o/(ver+'-'+test)
  run(base+[str(src/'tests'/(test+'.rs')),'--test','-Zpanic-abort-tests','-Copt-level=2','-o',str(binary)]+deps,ver+'-'+test+'-compile')
  run([str(binary),'--test-threads=3'],ver+'-'+test+'-run',1800)
  summary.append(ver+' '+test)
(o/'PASS.json').write_text(json.dumps(summary,indent=2)+'\n')
