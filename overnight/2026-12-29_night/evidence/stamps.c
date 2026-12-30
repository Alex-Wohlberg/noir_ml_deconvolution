/* Unit stars from the spline coefficients of a PSF sampled every half pixel (K x K knots, centre K/2-1), with d/dx and d/dy.
   gcc -O3 -march=native -ffast-math -shared -fPIC stamps.c -o work/stamps.so -lm      (evidence.py does this itself) */
#include <math.h>
#include <string.h>
static void wts(double t, int *k0, float *w, float *d) {
    double i = floor(t), u = t-i, v = 1-u; *k0 = (int)i-1;
    w[0] = v*v*v/6; w[1] = (3*u*u*u-6*u*u+4)/6; w[2] = (-3*u*u*u+3*u*u+3*u+1)/6; w[3] = u*u*u/6;
    d[0] = v*v; d[1] = 4*u-3*u*u; d[2] = 3*u*u-2*u-1; d[3] = -u*u;
}
void stamps(const float *C, int K, int n, const double *x, const double *y, int h, int w, float *T, float *Dx, float *Dy) {
    for (int s = 0; s < n; s++) {
        int ky, kx; float wy[4], dy[4], wx[4], dx[4]; wts(K/2-1-2*y[s], &ky, wy, dy); wts(K/2-1-2*x[s], &kx, wx, dx);
        for (int i = 0; i < h; i++, T += w, Dx += w, Dy += w) {
            float A[208] = {0}, B[208] = {0}; int any = 0;                       /* 4 zero knots on each side */
            for (int a = 0; a < 4; a++) { int k = ky+2*i+a; if (k < 0 || k > K-1) continue; any = 1; const float *c = C+K*k; for (int q = 0; q < K; q++) { A[q+4] += wy[a]*c[q]; B[q+4] += dy[a]*c[q]; } }
            memset(T, 0, 4*w); memset(Dx, 0, 4*w); memset(Dy, 0, 4*w); if (!any) continue;
            for (int j = 0; j < w; j++) { int k = kx+2*j+4; if (k < 0 || k > K+4) continue; const float *a = A+k, *b = B+k;
                T[j] = wx[0]*a[0]+wx[1]*a[1]+wx[2]*a[2]+wx[3]*a[3]; Dx[j] = dx[0]*a[0]+dx[1]*a[1]+dx[2]*a[2]+dx[3]*a[3]; Dy[j] = wx[0]*b[0]+wx[1]*b[1]+wx[2]*b[2]+wx[3]*b[3]; }
        }
    }
}
