// gk_select_heap.h against std::partial_sort, ties, infinities and NaNs
// included. The two are only promised to agree index for index on libstdc++,
// the library the algorithm was taken from (and the one the reference runtime
// is compared on); elsewhere this checks the selection is a valid top k.

#include "gk_select_heap.h"
#include <algorithm>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>
int main(){ std::mt19937 rng(7); long bad=0, tot=0;
 for(int it=0; it<200000; ++it){ int n=1+rng()%300; int k=1+rng()%n; int mode=rng()%5; std::vector<float> d(n);
  for(auto&x:d){ switch(mode){case 0: x=(float)(rng()%1000)/7; break; case 1: x=(float)(rng()%4); break; case 2: x=-INFINITY; break; case 3: x=(rng()%3)? -INFINITY:(float)(rng()%5); break; default: x=(rng()%10==0)?NAN:(float)(rng()%6);} }
  std::vector<int32_t> a(n), b(k); for(int i=0;i<n;++i)a[i]=i; const float*p=d.data();
  std::partial_sort(a.begin(),a.begin()+k,a.end(),[p](int32_t x,int32_t y){return p[x]>p[y];});
  gk_select_top_k(n,k,b.data(),[p](int32_t i){return p[i];});
  ++tot;
#ifdef __GLIBCXX__
  for(int i=0;i<k;++i) if(a[i]!=b[i]){++bad;break;}
#else
  for(int i=0;i<k;++i) { const float x=p[a[i]], y=p[b[i]]; if(!(x==y || (std::isnan(x) || std::isnan(y)))){++bad;break;} }
#endif
 }
 printf("%ld cases, %ld mismatches\n",tot,bad); return bad!=0; }
