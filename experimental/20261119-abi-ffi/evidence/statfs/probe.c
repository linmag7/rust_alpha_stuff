#define _GNU_SOURCE
#include <sys/vfs.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
size_t c_size(void){return sizeof(struct statfs);}
size_t c_align(void){return _Alignof(struct statfs);}
size_t c_offset(unsigned n){const size_t a[]={offsetof(struct statfs,f_type),offsetof(struct statfs,f_bsize),offsetof(struct statfs,f_blocks),offsetof(struct statfs,f_bfree),offsetof(struct statfs,f_bavail),offsetof(struct statfs,f_files),offsetof(struct statfs,f_ffree),offsetof(struct statfs,f_namelen),offsetof(struct statfs,f_frsize)};return a[n];}
void c_read(const void *p,int64_t *a){const struct statfs *s=p;a[0]=s->f_type;a[1]=s->f_bsize;a[2]=s->f_blocks;a[3]=s->f_bfree;a[4]=s->f_bavail;a[5]=s->f_files;a[6]=s->f_ffree;a[7]=s->f_namelen;a[8]=s->f_frsize;}
int c_query(const char *p,void *s){return statfs(p,s);}
void c_signed(void *p){struct statfs *s=p;memset(s,0,sizeof(*s));s->f_blocks=-1;s->f_bfree=-2;s->f_bavail=-3;}
