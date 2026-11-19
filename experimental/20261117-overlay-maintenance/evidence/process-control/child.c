#define _DEFAULT_SOURCE
#include <sys/resource.h>
#include <stdio.h>
#include <unistd.h>
int main(void) {
 struct rlimit l;
 for(int i=0;i<500;i++) {
  if(getrlimit(RLIMIT_AS,&l)) return 2;
  if(l.rlim_cur==268435456 && l.rlim_max==268435456) {
   printf("%d %llu %llu\n",RLIMIT_AS,(unsigned long long)l.rlim_cur,(unsigned long long)l.rlim_max);return 0;
  }
  usleep(10000);
 }
 return 3;
}
