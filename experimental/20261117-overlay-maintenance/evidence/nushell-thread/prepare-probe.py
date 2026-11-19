from pathlib import Path
import re
w=Path(__file__).resolve().parent
s=w/'rustix-compiler/src'
files=['thread/setns.rs','thread/prctl.rs','thread/libcap.rs','backend/libc/thread/futex.rs','backend/libc/thread/syscalls.rs']
names=set()
for f in files:
 text=(s/f).read_text()
 names.update(re.findall(r'linux_raw_sys::general::([A-Z][A-Z0-9_]*|_LINUX_CAPABILITY_VERSION_3)\b',text))
names.update(re.findall(r'\bCLONE_[A-Z]+\b',(s/'thread/setns.rs').read_text()))
names=sorted(names)
(w/'constants.txt').write_text('\n'.join(names)+'\n')
c='#define _GNU_SOURCE\n#include <stdio.h>\n#include <stddef.h>\n#include <linux/capability.h>\n#include <linux/futex.h>\n#include <linux/sched.h>\n#include <linux/types.h>\n#include <linux/time_types.h>\nint main(void) {\n'
for n in names:
 c+=f'printf("{n}=%llu\\n", (unsigned long long)({n}));\n'
for t,fields in [('__user_cap_header_struct',['version','pid']),('__user_cap_data_struct',['effective','permitted','inheritable'])]:
 c+=f'printf("sizeof_{t}=%zu\\nalignof_{t}=%zu\\n",sizeof(struct {t}),_Alignof(struct {t}));\n'
 for f in fields:c+=f'printf("offset_{t}_{f}=%zu\\n",offsetof(struct {t},{f}));\n'
c+='printf("sizeof_clockid=%zu\\n", sizeof(__kernel_clockid_t));\nreturn 0;\n}\n'
(w/'check-uapi.c').write_text(c)
