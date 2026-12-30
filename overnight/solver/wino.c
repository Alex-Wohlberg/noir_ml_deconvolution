// FiLM residual block: out = silu(conv3x3(x)*g + b) + x, conv by Winograd F(4,3). See fastnet.py.
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define T 48
static inline void bt1(const float*restrict a0,const float*restrict a1,const float*restrict a2,const float*restrict a3,const float*restrict a4,const float*restrict a5,
  float*restrict o0,float*restrict o1,float*restrict o2,float*restrict o3,float*restrict o4,float*restrict o5,int C){
  for(int c=0;c<C;c++){ float x0=a0[c],x1=a1[c],x2=a2[c],x3=a3[c],x4=a4[c],x5=a5[c];
    float p=x4-4*x2,q=x3-4*x1,r=x4-x2,s=2*(x3-x1);
    o0[c]=4*x0-5*x2+x4;o1[c]=p+q;o2[c]=p-q;o3[c]=r+s;o4[c]=r-s;o5[c]=4*x1-5*x3+x5;}}
static inline void at1(const float*restrict a0,const float*restrict a1,const float*restrict a2,const float*restrict a3,const float*restrict a4,const float*restrict a5,
  float*restrict o0,float*restrict o1,float*restrict o2,float*restrict o3,int C){
  for(int c=0;c<C;c++){ float p=a1[c]+a2[c],q=a1[c]-a2[c],r=a3[c]+a4[c],s=a3[c]-a4[c];
    o0[c]=a0[c]+p+r;o1[c]=q+2*s;o2[c]=p+4*r;o3[c]=q+8*s+a5[c];}}
static void gemm(const float*A,const float*Wp,float*Y,int C){       // A: T x C, Y: T x C, Wp: C/16 panels of C x 16
  for(int p=0;p<C/16;p++){ const float*w0=Wp+(size_t)p*C*16;
    for(int r=0;r<T;r+=6){ __m256 y[12]; for(int i=0;i<12;i++)y[i]=_mm256_setzero_ps(); const float*a=A+r*C;
      for(int c=0;c<C;c++){ __m256 u=_mm256_load_ps(w0+c*16),v=_mm256_load_ps(w0+c*16+8),k;
#define R(i) k=_mm256_broadcast_ss(a+i*C+c);y[2*i]=_mm256_fmadd_ps(k,u,y[2*i]);y[2*i+1]=_mm256_fmadd_ps(k,v,y[2*i+1]);
        R(0)R(1)R(2)R(3)R(4)R(5) }
      for(int i=0;i<6;i++){_mm256_storeu_ps(Y+(r+i)*C+p*16,y[2*i]);_mm256_storeu_ps(Y+(r+i)*C+p*16+8,y[2*i+1]);} } } }
void block(const float*x,int N,const int*gi,const int*oi,const float*W,const float*bias,const float*g,const float*b,float*out,int C){
  static const int zero_i=0; (void)zero_i;
#pragma omp parallel
  { float*G=aligned_alloc(64,sizeof(float)*36*T*C),*Y=aligned_alloc(64,sizeof(float)*36*T*C),*t=aligned_alloc(64,sizeof(float)*36*C),*z=calloc(C+16,4),*o=aligned_alloc(64,sizeof(float)*16*C);
#pragma omp for schedule(dynamic,1)
    for(int s=0;s<N;s+=T){ int n=N-s<T?N-s:T; if(n<T)memset(G,0,sizeof(float)*36*T*C);
      for(int k=0;k<n;k++){ const int*q=gi+36*(size_t)(s+k); const float*a[36]; for(int i=0;i<36;i++)a[i]=q[i]<0?z:x+(size_t)q[i]*C;
        for(int i=0;i<6;i++)bt1(a[i],a[6+i],a[12+i],a[18+i],a[24+i],a[30+i],t+i*C,t+(6+i)*C,t+(12+i)*C,t+(18+i)*C,t+(24+i)*C,t+(30+i)*C,C);
#define H(f) (G+((size_t)(f)*T+k)*C)
        for(int i=0;i<6;i++){float*v=t+6*i*C;bt1(v,v+C,v+2*C,v+3*C,v+4*C,v+5*C,H(6*i),H(6*i+1),H(6*i+2),H(6*i+3),H(6*i+4),H(6*i+5),C);} }
      for(int f=0;f<36;f++)gemm(G+(size_t)f*T*C,W+(size_t)f*C*C,Y+(size_t)f*T*C,C);
#define K(f) (Y+((size_t)(f)*T+k)*C)
      for(int k=0;k<n;k++){ 
        for(int i=0;i<6;i++)at1(K(i),K(6+i),K(12+i),K(18+i),K(24+i),K(30+i),t+i*C,t+(6+i)*C,t+(12+i)*C,t+(18+i)*C,C);
        for(int i=0;i<4;i++){float*v=t+6*i*C;at1(v,v+C,v+2*C,v+3*C,v+4*C,v+5*C,o+4*i*C,o+(4*i+1)*C,o+(4*i+2)*C,o+(4*i+3)*C,C);}
        const int*q=oi+16*(size_t)(s+k);
        for(int i=0;i<16;i++)if(q[i]>=0){ const float*restrict h=o+i*C,*restrict xx=x+(size_t)q[i]*C; float*restrict w=out+(size_t)q[i]*C;
          for(int c=0;c<C;c++){float v=(h[c]+bias[c])*g[c]+b[c]; float e=-v; e=e>60.f?60.f:e; e=e<-60.f?-60.f:e; w[c]=v/(1.f+expf(e))+xx[c];} } } }
    free(G);free(Y);free(t);free(z);free(o); } }
