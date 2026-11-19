#define _GNU_SOURCE
#include <stdio.h>
#include <stddef.h>
#include <linux/capability.h>
#include <linux/futex.h>
#include <linux/sched.h>
#include <linux/types.h>
#include <linux/time_types.h>
int main(void) {
printf("CAP_AUDIT_CONTROL=%llu\n", (unsigned long long)(CAP_AUDIT_CONTROL));
printf("CAP_AUDIT_READ=%llu\n", (unsigned long long)(CAP_AUDIT_READ));
printf("CAP_AUDIT_WRITE=%llu\n", (unsigned long long)(CAP_AUDIT_WRITE));
printf("CAP_BLOCK_SUSPEND=%llu\n", (unsigned long long)(CAP_BLOCK_SUSPEND));
printf("CAP_BPF=%llu\n", (unsigned long long)(CAP_BPF));
printf("CAP_CHECKPOINT_RESTORE=%llu\n", (unsigned long long)(CAP_CHECKPOINT_RESTORE));
printf("CAP_CHOWN=%llu\n", (unsigned long long)(CAP_CHOWN));
printf("CAP_DAC_OVERRIDE=%llu\n", (unsigned long long)(CAP_DAC_OVERRIDE));
printf("CAP_DAC_READ_SEARCH=%llu\n", (unsigned long long)(CAP_DAC_READ_SEARCH));
printf("CAP_FOWNER=%llu\n", (unsigned long long)(CAP_FOWNER));
printf("CAP_FSETID=%llu\n", (unsigned long long)(CAP_FSETID));
printf("CAP_IPC_LOCK=%llu\n", (unsigned long long)(CAP_IPC_LOCK));
printf("CAP_IPC_OWNER=%llu\n", (unsigned long long)(CAP_IPC_OWNER));
printf("CAP_KILL=%llu\n", (unsigned long long)(CAP_KILL));
printf("CAP_LEASE=%llu\n", (unsigned long long)(CAP_LEASE));
printf("CAP_LINUX_IMMUTABLE=%llu\n", (unsigned long long)(CAP_LINUX_IMMUTABLE));
printf("CAP_MAC_ADMIN=%llu\n", (unsigned long long)(CAP_MAC_ADMIN));
printf("CAP_MAC_OVERRIDE=%llu\n", (unsigned long long)(CAP_MAC_OVERRIDE));
printf("CAP_MKNOD=%llu\n", (unsigned long long)(CAP_MKNOD));
printf("CAP_NET_ADMIN=%llu\n", (unsigned long long)(CAP_NET_ADMIN));
printf("CAP_NET_BIND_SERVICE=%llu\n", (unsigned long long)(CAP_NET_BIND_SERVICE));
printf("CAP_NET_BROADCAST=%llu\n", (unsigned long long)(CAP_NET_BROADCAST));
printf("CAP_NET_RAW=%llu\n", (unsigned long long)(CAP_NET_RAW));
printf("CAP_PERFMON=%llu\n", (unsigned long long)(CAP_PERFMON));
printf("CAP_SETFCAP=%llu\n", (unsigned long long)(CAP_SETFCAP));
printf("CAP_SETGID=%llu\n", (unsigned long long)(CAP_SETGID));
printf("CAP_SETPCAP=%llu\n", (unsigned long long)(CAP_SETPCAP));
printf("CAP_SETUID=%llu\n", (unsigned long long)(CAP_SETUID));
printf("CAP_SYSLOG=%llu\n", (unsigned long long)(CAP_SYSLOG));
printf("CAP_SYS_ADMIN=%llu\n", (unsigned long long)(CAP_SYS_ADMIN));
printf("CAP_SYS_BOOT=%llu\n", (unsigned long long)(CAP_SYS_BOOT));
printf("CAP_SYS_CHROOT=%llu\n", (unsigned long long)(CAP_SYS_CHROOT));
printf("CAP_SYS_MODULE=%llu\n", (unsigned long long)(CAP_SYS_MODULE));
printf("CAP_SYS_NICE=%llu\n", (unsigned long long)(CAP_SYS_NICE));
printf("CAP_SYS_PACCT=%llu\n", (unsigned long long)(CAP_SYS_PACCT));
printf("CAP_SYS_PTRACE=%llu\n", (unsigned long long)(CAP_SYS_PTRACE));
printf("CAP_SYS_RAWIO=%llu\n", (unsigned long long)(CAP_SYS_RAWIO));
printf("CAP_SYS_RESOURCE=%llu\n", (unsigned long long)(CAP_SYS_RESOURCE));
printf("CAP_SYS_TIME=%llu\n", (unsigned long long)(CAP_SYS_TIME));
printf("CAP_SYS_TTY_CONFIG=%llu\n", (unsigned long long)(CAP_SYS_TTY_CONFIG));
printf("CAP_WAKE_ALARM=%llu\n", (unsigned long long)(CAP_WAKE_ALARM));
printf("CLONE_FILES=%llu\n", (unsigned long long)(CLONE_FILES));
printf("CLONE_FS=%llu\n", (unsigned long long)(CLONE_FS));
printf("CLONE_NEWCGROUP=%llu\n", (unsigned long long)(CLONE_NEWCGROUP));
printf("CLONE_NEWIPC=%llu\n", (unsigned long long)(CLONE_NEWIPC));
printf("CLONE_NEWNET=%llu\n", (unsigned long long)(CLONE_NEWNET));
printf("CLONE_NEWNS=%llu\n", (unsigned long long)(CLONE_NEWNS));
printf("CLONE_NEWPID=%llu\n", (unsigned long long)(CLONE_NEWPID));
printf("CLONE_NEWTIME=%llu\n", (unsigned long long)(CLONE_NEWTIME));
printf("CLONE_NEWUSER=%llu\n", (unsigned long long)(CLONE_NEWUSER));
printf("CLONE_NEWUTS=%llu\n", (unsigned long long)(CLONE_NEWUTS));
printf("CLONE_SYSVSEM=%llu\n", (unsigned long long)(CLONE_SYSVSEM));
printf("FUTEX2_NUMA=%llu\n", (unsigned long long)(FUTEX2_NUMA));
printf("FUTEX2_PRIVATE=%llu\n", (unsigned long long)(FUTEX2_PRIVATE));
printf("FUTEX2_SIZE_MASK=%llu\n", (unsigned long long)(FUTEX2_SIZE_MASK));
printf("FUTEX2_SIZE_U16=%llu\n", (unsigned long long)(FUTEX2_SIZE_U16));
printf("FUTEX2_SIZE_U32=%llu\n", (unsigned long long)(FUTEX2_SIZE_U32));
printf("FUTEX2_SIZE_U64=%llu\n", (unsigned long long)(FUTEX2_SIZE_U64));
printf("FUTEX2_SIZE_U8=%llu\n", (unsigned long long)(FUTEX2_SIZE_U8));
printf("FUTEX_OWNER_DIED=%llu\n", (unsigned long long)(FUTEX_OWNER_DIED));
printf("FUTEX_WAITERS=%llu\n", (unsigned long long)(FUTEX_WAITERS));
printf("_LINUX_CAPABILITY_VERSION_3=%llu\n", (unsigned long long)(_LINUX_CAPABILITY_VERSION_3));
printf("sizeof___user_cap_header_struct=%zu\nalignof___user_cap_header_struct=%zu\n",sizeof(struct __user_cap_header_struct),_Alignof(struct __user_cap_header_struct));
printf("offset___user_cap_header_struct_version=%zu\n",offsetof(struct __user_cap_header_struct,version));
printf("offset___user_cap_header_struct_pid=%zu\n",offsetof(struct __user_cap_header_struct,pid));
printf("sizeof___user_cap_data_struct=%zu\nalignof___user_cap_data_struct=%zu\n",sizeof(struct __user_cap_data_struct),_Alignof(struct __user_cap_data_struct));
printf("offset___user_cap_data_struct_effective=%zu\n",offsetof(struct __user_cap_data_struct,effective));
printf("offset___user_cap_data_struct_permitted=%zu\n",offsetof(struct __user_cap_data_struct,permitted));
printf("offset___user_cap_data_struct_inheritable=%zu\n",offsetof(struct __user_cap_data_struct,inheritable));
printf("sizeof_clockid=%zu\n", sizeof(__kernel_clockid_t));
return 0;
}
