extern void use1 (char *);
extern void use2 (char *);
extern void clean1 (char (*)[256]);
extern void clean2 (char (*)[256]);

void
example (int cond)
{
  if (cond)
    {
      char a[256] __attribute__ ((cleanup (clean1)));
      use1 (a);
      __builtin_unreachable ();
    }
  else
    {
      char b[256] __attribute__ ((cleanup (clean2)));
      use2 (b);
      __builtin_unreachable ();
    }
}
