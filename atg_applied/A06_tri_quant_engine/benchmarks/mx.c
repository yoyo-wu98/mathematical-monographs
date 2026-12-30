/* Optional single-threaded MX group oracle for normal-range checkpoint weights.
   No fast math, no contracted products. One exponent per 32 inputs. */
#include <math.h>
#include <stddef.h>
int round32(const float *restrict a, float *restrict y, size_t n) {
    for (size_t i=0;i<n;i+=32) {
        float m=0;
        for (int j=0;j<32;j++) m=fmaxf(m,fabsf(a[i+j]));
        if (m>1e12f || (m!=0 && m<1e-10f)) return -1;
        int e;
        float u=frexpf(m,&e);
        float d=ldexpf(1.f,e-3+(u>.75f)),inv=1.f/d;
        for (int j=0;j<32;j++) {
            float t=a[i+j]*inv;
            float unit=fabsf(t)<2.f?.5f:(fabsf(t)<4.f?1.f:2.f);
            y[i+j]=nearbyintf(t/unit)*unit*d;
        }
    }
    return 0;
}
