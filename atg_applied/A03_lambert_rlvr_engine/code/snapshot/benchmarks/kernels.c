/* Unit prices. Each row is a potential tape, never a policy-specific draw.
   Output: win, checks, total, selected arm, accepted-at-upper. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

int replay(int n, int arms, int depth, const uint8_t *labels, const uint8_t *bits,
           int m, const double *rules, int *out) {
    for (int i=0; i<n; i++) {
        const uint8_t *y=labels+i*arms;
        const uint8_t *tape=bits+(size_t)i*arms*depth;
        for (int f=0; f<m; f++, out+=5) {
            const double *r=rules+8*f;
            int cap=r[0], k=r[1], mode=r[2], timeout=r[7];
            int winner=-1, spent=0, checks=0, accept=0;
            if (k) {
                int best=-1;
                for (int a=0; a<cap/(1+k); a++) {
                    spent++;
                    int h=0;
                    for (int j=0; j<k; j++) {
                        h+=tape[a*depth+j]; checks++; spent++;
                        if (mode==2 && h+k-j-1<=best) break;
                    }
                    if (h>best) { best=h; winner=a; }
                    if (mode && best==k) break;
                }
            } else {
                double up=r[3], down=r[4], A=r[5], B=r[6], best=-INFINITY;
                for (int a=0; spent+2<=cap; a++) {
                    spent++;
                    int h=0, j=0;
                    double score=0;
                    while (spent<cap) {
                        if (j==depth) return 1; /* extend the tape, never truncate */
                        h+=tape[a*depth+j]; j++; checks++; spent++;
                        score=h*up-(j-h)*down;
                        double eps=8e-15*(1+j*fmax(up,down));
                        if (score>=A-eps) { accept=1; break; }
                        if (score<=-B+eps || j>=timeout) break;
                    }
                    if (accept) { winner=a; break; }
                    if (score>best) { best=score; winner=a; }
                }
                if (!accept && mode) winner=-1;
            }
            out[0]=winner>=0 ? y[winner] : 0;
            out[1]=checks; out[2]=spent; out[3]=winner; out[4]=accept;
        }
    }
    return 0;
}
