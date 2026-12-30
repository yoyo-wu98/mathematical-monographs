/* Single-query CPU attention, split-half nibble layout, 32x64 K tiles.
 * Compiled separately on request. No library state, heap, or device calls. */
#include <stdint.h>
#include <math.h>
#include <stddef.h>

typedef _Float16 half;

static inline float dot(const float *q, const float *x) {
    float t = 0;
    for (int j=0; j<64; ++j) t += q[j]*x[j];
    return t;
}

static inline void lanes(const uint8_t *restrict p, float *restrict x) {
    for (int j=0; j<32; ++j) {
        x[j] = (float)(p[j]&15);
        x[j+32] = (float)(p[j]>>4);
    }
}

int geom4_decode(size_t heads, size_t reps, size_t n, size_t cap, size_t hot,
                 size_t slots, const uint8_t *codes, const half *ends,
                 const half *win, const float *query, const float *key,
                 const float *value, float *scores, float *out) {
    const size_t stride = heads*cap*2;
    const size_t length = n+hot+1;
    for (size_t h=0; h<heads; ++h) {
        const uint8_t *ck = codes + h*cap*32;
        const uint8_t *cv = ck + heads*cap*32;
        const half *lk = ends + h*cap*2;
        const half *lv = lk + 2*stride;
        const half *wk = win + h*slots*64;
        const half *wv = wk + heads*slots*64;
        for (size_t r=0; r<reps; ++r) {
            const float *q = query + (h*reps+r)*64;
            float *y = out + (h*reps+r)*64;
            float x[64], scaled[64];
            for (size_t i=0; i<n; i+=32) {
                const half *base = lk + 2*i;
                for (int j=0; j<64; ++j) {
                    x[j] = base[j];
                    scaled[j] = q[j]*(((float)base[stride+j]-x[j])/15.f);
                }
                float bias = dot(q,x);
                for (int t=0; t<32; ++t) {
                    lanes(ck+(i+t)*32,x);
                    scores[i+t] = bias + dot(scaled,x);
                }
            }
            /* No position-dependent bias: sinks and residual can follow tiles. */
            for (size_t i=0; i<hot; ++i) {
                for (int j=0; j<64; ++j) x[j] = wk[64*i+j];
                scores[n+i] = dot(q,x);
            }
            scores[length-1] = dot(q,key+h*64);
            float top = scores[0];
            for (size_t i=1; i<length; ++i) if (scores[i]>top) top=scores[i];
            double den = 0;
            for (size_t i=0; i<length; ++i) {
                scores[i] = expf((scores[i]-top)*.125f);
                den += scores[i];
            }
            float inv = (float)(1./den);
            for (int j=0; j<64; ++j) y[j] = 0;
            float offset[2] = {0,0};
            for (size_t i=0; i<n; ++i) {
                float p = scores[i]*inv;
                lanes(cv+i*32,x);
                /* V scale varies by token AND half-width: fold it into p,
                 * not into a single invalid global post-multiplier. */
                for (int u=0; u<2; ++u) {
                    float lo = lv[2*i+u];
                    offset[u] += p*lo;
                    float w = p*(((float)lv[stride+2*i+u]-lo)/15.f);
                    for (int j=32*u; j<32*(u+1); ++j) y[j] += w*x[j];
                }
            }
            for (int j=0; j<64; ++j) y[j] += offset[j/32];
            for (size_t i=0; i<hot; ++i) {
                float w = scores[n+i]*inv;
                for (int j=0; j<64; ++j) y[j] += w*(float)wv[i*64+j];
            }
            float w = scores[length-1]*inv;
            for (int j=0; j<64; ++j) y[j] += w*value[h*64+j];
        }
    }
    return 0;
}

/* Exact dense-SDPA bridge. Process BOTH lanes with each byte load; this
 * deliberately keeps the reference FP32 operation order (including biases).
 * The caller owns ONE scratch pair for the entire model, not per layer. */
#pragma clang fp contract(off)
int geom4_materialize(size_t heads, size_t sinks, size_t n, size_t cap, size_t hot,
                      size_t slots, const uint8_t *codes, const half *ends,
                      half *win, const float *key, const float *value, float *buf) {
    const size_t stride = heads*cap*2;
    const size_t length = n+hot+1;
    int append = hot+1<slots;
    for (size_t h=0; h<heads; ++h) {
        const uint8_t *ck = codes + h*cap*32;
        const uint8_t *cv = ck + heads*cap*32;
        const half *lk = ends + h*cap*2;
        const half *lv = lk + 2*stride;
        half *wk = win + h*slots*64;
        half *wv = wk + heads*slots*64;
        float *restrict k = buf+h*length*64;
        float *restrict v = k+heads*length*64;
        for (size_t i=0; i<sinks*64; ++i) {
            k[i]=wk[i]; v[i]=wv[i];
        }
        for (size_t i=sinks*64; i<hot*64; ++i) {
            k[n*64+i]=wk[i]; v[n*64+i]=wv[i];
        }
        for (size_t j=0; j<64; ++j) {
            float x=key[64*h+j], y=value[64*h+j];
            k[(n+hot)*64+j]=x; v[(n+hot)*64+j]=y;
            if (append) {
                if (!(fabsf(x)<65520.f && fabsf(y)<65520.f)) return -1;
                wk[hot*64+j]=(half)x; wv[hot*64+j]=(half)y;
            }
        }
        k += sinks*64;
        v += sinks*64;
        for (size_t i=0; i<n; i+=32) {
            float lo[64], sk[64];
            for (size_t j=0; j<64; ++j) {
                lo[j] = lk[2*i+j];
                sk[j] = ((float)lk[stride+2*i+j]-lo[j])/15.f;
            }
            for (size_t t=i; t<i+32; ++t) {
                float a=lv[2*t], b=lv[2*t+1];
                float sa=((float)lv[stride+2*t]-a)/15.f;
                float sb=((float)lv[stride+2*t+1]-b)/15.f;
                for (size_t j=0; j<32; ++j) {
                    uint8_t x=ck[t*32+j], y=cv[t*32+j];
                    k[t*64+j]=(x&15)*sk[j]+lo[j];
                    k[t*64+j+32]=(x>>4)*sk[j+32]+lo[j+32];
                    v[t*64+j]=(y&15)*sa+a;
                    v[t*64+j+32]=(y>>4)*sb+b;
                }
            }
        }
    }
    return append;
}
