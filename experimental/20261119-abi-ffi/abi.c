#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <stdio.h>
struct Byte { int8_t a; };
struct Byte c_Byte(struct Byte x) { x.a ^= 3; return x; }
int check_Byte(struct Byte x, struct Byte (*cb)(struct Byte)) { struct Byte a=c_Byte(x), b=cb(x); return a.a == b.a; }
size_t layout_Byte(int n) { switch(n) { case 0: return sizeof(struct Byte); case 1: return _Alignof(struct Byte); case 2: return offsetof(struct Byte,a); default: return (size_t)-1; }}
struct Half { uint16_t a; };
struct Half c_Half(struct Half x) { x.a ^= 3; return x; }
int check_Half(struct Half x, struct Half (*cb)(struct Half)) { struct Half a=c_Half(x), b=cb(x); return a.a == b.a; }
size_t layout_Half(int n) { switch(n) { case 0: return sizeof(struct Half); case 1: return _Alignof(struct Half); case 2: return offsetof(struct Half,a); default: return (size_t)-1; }}
struct Word { uint32_t a; };
struct Word c_Word(struct Word x) { x.a ^= 3; return x; }
int check_Word(struct Word x, struct Word (*cb)(struct Word)) { struct Word a=c_Word(x), b=cb(x); return a.a == b.a; }
size_t layout_Word(int n) { switch(n) { case 0: return sizeof(struct Word); case 1: return _Alignof(struct Word); case 2: return offsetof(struct Word,a); default: return (size_t)-1; }}
struct Wide { uint64_t a; };
struct Wide c_Wide(struct Wide x) { x.a ^= 3; return x; }
int check_Wide(struct Wide x, struct Wide (*cb)(struct Wide)) { struct Wide a=c_Wide(x), b=cb(x); return a.a == b.a; }
size_t layout_Wide(int n) { switch(n) { case 0: return sizeof(struct Wide); case 1: return _Alignof(struct Wide); case 2: return offsetof(struct Wide,a); default: return (size_t)-1; }}
struct Float { float a; };
struct Float c_Float(struct Float x) { x.a += 0.5; return x; }
int check_Float(struct Float x, struct Float (*cb)(struct Float)) { struct Float a=c_Float(x), b=cb(x); return a.a == b.a; }
size_t layout_Float(int n) { switch(n) { case 0: return sizeof(struct Float); case 1: return _Alignof(struct Float); case 2: return offsetof(struct Float,a); default: return (size_t)-1; }}
struct Double { double a; };
struct Double c_Double(struct Double x) { x.a += 0.5; return x; }
int check_Double(struct Double x, struct Double (*cb)(struct Double)) { struct Double a=c_Double(x), b=cb(x); return a.a == b.a; }
size_t layout_Double(int n) { switch(n) { case 0: return sizeof(struct Double); case 1: return _Alignof(struct Double); case 2: return offsetof(struct Double,a); default: return (size_t)-1; }}
struct Ints12 { uint32_t a; uint32_t b; uint32_t c; };
struct Ints12 c_Ints12(struct Ints12 x) { x.a ^= 3; x.b ^= 3; x.c ^= 3; return x; }
int check_Ints12(struct Ints12 x, struct Ints12 (*cb)(struct Ints12)) { struct Ints12 a=c_Ints12(x), b=cb(x); return a.a == b.a && a.b == b.b && a.c == b.c; }
size_t layout_Ints12(int n) { switch(n) { case 0: return sizeof(struct Ints12); case 1: return _Alignof(struct Ints12); case 2: return offsetof(struct Ints12,a);case 3: return offsetof(struct Ints12,b);case 4: return offsetof(struct Ints12,c); default: return (size_t)-1; }}
struct Pair { int64_t a; double b; };
struct Pair c_Pair(struct Pair x) { x.a ^= 3; x.b += 0.5; return x; }
int check_Pair(struct Pair x, struct Pair (*cb)(struct Pair)) { struct Pair a=c_Pair(x), b=cb(x); return a.a == b.a && a.b == b.b; }
size_t layout_Pair(int n) { switch(n) { case 0: return sizeof(struct Pair); case 1: return _Alignof(struct Pair); case 2: return offsetof(struct Pair,a);case 3: return offsetof(struct Pair,b); default: return (size_t)-1; }}
struct Reverse { double a; int64_t b; };
struct Reverse c_Reverse(struct Reverse x) { x.a += 0.5; x.b ^= 3; return x; }
int check_Reverse(struct Reverse x, struct Reverse (*cb)(struct Reverse)) { struct Reverse a=c_Reverse(x), b=cb(x); return a.a == b.a && a.b == b.b; }
size_t layout_Reverse(int n) { switch(n) { case 0: return sizeof(struct Reverse); case 1: return _Alignof(struct Reverse); case 2: return offsetof(struct Reverse,a);case 3: return offsetof(struct Reverse,b); default: return (size_t)-1; }}
struct Floats { float a; double b; };
struct Floats c_Floats(struct Floats x) { x.a += 0.5; x.b += 0.5; return x; }
int check_Floats(struct Floats x, struct Floats (*cb)(struct Floats)) { struct Floats a=c_Floats(x), b=cb(x); return a.a == b.a && a.b == b.b; }
size_t layout_Floats(int n) { switch(n) { case 0: return sizeof(struct Floats); case 1: return _Alignof(struct Floats); case 2: return offsetof(struct Floats,a);case 3: return offsetof(struct Floats,b); default: return (size_t)-1; }}
struct Triple { uint64_t a; uint64_t b; uint64_t c; };
struct Triple c_Triple(struct Triple x) { x.a ^= 3; x.b ^= 3; x.c ^= 3; return x; }
int check_Triple(struct Triple x, struct Triple (*cb)(struct Triple)) { struct Triple a=c_Triple(x), b=cb(x); return a.a == b.a && a.b == b.b && a.c == b.c; }
size_t layout_Triple(int n) { switch(n) { case 0: return sizeof(struct Triple); case 1: return _Alignof(struct Triple); case 2: return offsetof(struct Triple,a);case 3: return offsetof(struct Triple,b);case 4: return offsetof(struct Triple,c); default: return (size_t)-1; }}
struct Quad { double a; int64_t b; double c; uint64_t d; };
struct Quad c_Quad(struct Quad x) { x.a += 0.5; x.b ^= 3; x.c += 0.5; x.d ^= 3; return x; }
int check_Quad(struct Quad x, struct Quad (*cb)(struct Quad)) { struct Quad a=c_Quad(x), b=cb(x); return a.a == b.a && a.b == b.b && a.c == b.c && a.d == b.d; }
size_t layout_Quad(int n) { switch(n) { case 0: return sizeof(struct Quad); case 1: return _Alignof(struct Quad); case 2: return offsetof(struct Quad,a);case 3: return offsetof(struct Quad,b);case 4: return offsetof(struct Quad,c);case 5: return offsetof(struct Quad,d); default: return (size_t)-1; }}
double c_mixed(int8_t a, double b, uint32_t c, float d, int64_t e, double f, uint16_t g, double h, int64_t i, float j, uint64_t k, double l) { return (double)a + (double)b + (double)c + (double)d + (double)e + (double)f + (double)g + (double)h + (double)i + (double)j + (double)k + (double)l; }
double call_mixed(double (*cb)(int8_t a, double b, uint32_t c, float d, int64_t e, double f, uint16_t g, double h, int64_t i, float j, uint64_t k, double l), int8_t a, double b, uint32_t c, float d, int64_t e, double f, uint16_t g, double h, int64_t i, float j, uint64_t k, double l) {return cb(a, b, c, d, e, f, g, h, i, j, k, l);}
#ifdef REFERENCE_MAIN
int main(void) { {struct Byte x={0}; assert(check_Byte(x,c_Byte));}{struct Half x={0}; assert(check_Half(x,c_Half));}{struct Word x={0}; assert(check_Word(x,c_Word));}{struct Wide x={0}; assert(check_Wide(x,c_Wide));}{struct Float x={0}; assert(check_Float(x,c_Float));}{struct Double x={0}; assert(check_Double(x,c_Double));}{struct Ints12 x={0}; assert(check_Ints12(x,c_Ints12));}{struct Pair x={0}; assert(check_Pair(x,c_Pair));}{struct Reverse x={0}; assert(check_Reverse(x,c_Reverse));}{struct Floats x={0}; assert(check_Floats(x,c_Floats));}{struct Triple x={0}; assert(check_Triple(x,c_Triple));}{struct Quad x={0}; assert(check_Quad(x,c_Quad));} puts("PASS C reference: 12 aggregate families"); return 0; }
#endif
