/* One worker thread. Projection denominator is independent of time. */
#include <complex.h>
#include <math.h>
#include <stdint.h>
/* Keep one shared library usable on mixed-generation x86 workers.
 * GCC selects a supported SIMD implementation when the library loads. */
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && __GNUC__ >= 12 && !defined(__clang__)
#define DISPATCH __attribute__((target_clones("arch=x86-64-v4","arch=x86-64-v3","default")))
#else
#define DISPATCH
#endif
#define Q 576
#define N 33
#define K 128
typedef double complex Z;
static inline double sq(Z z){return creal(z)*creal(z)+cimag(z)*cimag(z);}
static inline Z at(const Z *up, int index, double d){
    const Z *p=up+index;
    return p[-1]*(-d*(d-1)*(d-2)/6)+p[0]*((d+1)*(d-1)*(d-2)/2)
          +p[1]*(-(d+1)*d*(d-2)/2)+p[2]*((d+1)*d*(d-1)/6);
}
// IEEE binary32, round to nearest. x <= 0 up to small projection
// roundoff. The floor exp(-72) adds <2e-30 to the 33 weighted sums.
static inline float small_exp(float x){
    x=fmaxf(-72.f,x);
    float k=__builtin_nearbyintf(x*1.44269504089f);
    float r=x-k*0.69314718056f;
    float r2=r*r;
    float p=1.f+r+r2*((.5f+r*(1.f/6))+r2*((1.f/24+r*(1.f/120))+r2*(1.f/720)));
    union {float x; uint32_t i;} u;
    u.x=k+0x1.8p23f;
    u.i=(u.i+127u)<<23;
    return p*u.x;
}
DISPATCH
long traverse(int n, const Z *w,const Z *center,const Z *up,const double *t,
              const double *env,const double *h,const double *mix,
              double cutoff,double *acc, const int32_t *order,int start,int stop) {
    long pairs=0;
    for(int aidx=start;aidx<stop;aidx++){
        int i=order?order[aidx]:aidx;
        if(env[i]<cutoff)continue;
        double f[3],g[3],normal[3],d[3],aa=0,bb=0,ab=0;
        int m[3];
        for(int k=0;k<3;k++){
            int j=k*n+i;
            f[k]=creal(w[j]);g[k]=cimag(w[j]);
            aa+=f[k]*f[k];bb+=g[k]*g[k];ab+=f[k]*g[k];
            m[k]=(int)t[j];d[k]=t[j]-m[k];m[k]+=k*438*K;
        }
        double norm=0;
        for(int k=0;k<3;k++){
            int a=(k+1)%3,b=(k+2)%3;
            normal[k]=f[a]*g[b]-f[b]*g[a];
            norm+=normal[k]*normal[k];
        }
        double inv=norm>1.e-10?0.5/norm:0;
        double A[N],B[N],C[N],D[N],U[N],best=-1.e99;
        int count=0;
        for(int l=-16;l<=16;l++){
            Z a=0,b=0,r=0;
            double energy=0;
            for(int k=0;k<3;k++){
                Z v=l==0?center[k*n+i]:at(up,m[k]+l*(K/8),d[k]);
                if(order){a+=f[k]*v;b+=g[k]*v;}r+=normal[k]*v;energy+=sq(v);
            }
            double ub=.5*energy-inv*sq(r)+1e-6;
            if(!order){
                // Sum upper bounds in likelihood space before softening.
                // No time cut here. The small-score floor only raises the bound.
                U[count++]=ub;
                if(ub>best)best=ub;
                continue;
            }
            int j=count++;
            A[j]=.5*sq(a);B[j]=.5*sq(b);
            C[j]=.5*creal(a*conj(b));D[j]=.5*cimag(a*conj(b));
            U[j]=ub;
            if(ub>best)best=ub;
        }
        if(!count)continue;
        if(!order){
            double total=0;
            #pragma omp simd reduction(+:total)
            for(int j=0;j<count;j++)total+=exp(fmax(-50.,U[j]-best));
            acc[i]=best+log(total);
            continue;
        }
        double denom[Q];
        for(int j=0;j<Q;j++)
            denom[j]=1./(h[j]*aa+h[Q+j]*bb+h[2*Q+j]*ab);
        // Work with score minus the common scale BEFORE narrowing.
        // Pair the two signs of cos(i); only the imaginary cross term
        // changes sign. All 24 * 24 Gauss/polarization weights remain.
        if(best<350. && norm>1.e-8*(aa+bb)*(aa+bb)){
            // Gram-Schmidt the two response columns in double precision.
            // P = [f, g] = E * [[u,v],[0,w]]. Transform h and the projections
            // before casting, so the coefficients fit in a unit projector.
            double u=sqrt(aa), v=ab/u, w=sqrt(norm/aa);
            enum { R=Q/2 };
            float h0[R],h1[R],h2[R],h3[R],wt[R];
            #pragma omp simd
            for(int j=0;j<R;j++){
                h0[j]=(float)((h[j]*aa+h[Q+j]*v*v+h[2*Q+j]*ab)*denom[j]);
                h1[j]=(float)(h[Q+j]*w*w*denom[j]);
                h2[j]=(float)((2*v*h[Q+j]+u*h[2*Q+j])*w*denom[j]);
                h3[j]=(float)(h[3*Q+j]*u*w*denom[j]);
                wt[j]=(float)mix[j];
            }
            double total=0;
            for(int l=0;l<N;l++){
                double x=A[l]/aa, y=(B[l]+v*v*x-2*v*C[l]/u)/(w*w);
                float a=(float)(x-best),b=(float)(y-best);
                float c=(float)((C[l]/u-v*x)/w),d=(float)(D[l]/(u*w));
                float sum=0;
                #pragma omp simd reduction(+:sum)
                for(int j=0;j<R;j++){
                    float mid=h0[j]*a+h1[j]*b+h2[j]*c;
                    float delta=h3[j]*d;
                    sum+=wt[j]*(small_exp(mid+delta)+small_exp(mid-delta));
                }
                total+=(double)sum;
            }
            if(total>1.e-12){
                acc[i]=best+log(total);
                pairs+=N;
                continue;
            }
        }
        double mass=0;
        // Scale by the largest coherent bound rather than a separate
        // maximization over orientations. Fallback for large dynamic range.
        double ceiling=best;
        best=-1.e99;
        if(ceiling<550.){
            for(int l=0;l<count;l++){
                pairs++;
                double sum=0;
                #pragma omp simd reduction(+:sum)
                for(int j=0;j<Q;j++){
                    double v=(h[j]*A[l]+h[Q+j]*B[l]+h[2*Q+j]*C[l]+h[3*Q+j]*D[l])*denom[j];
                    sum+=mix[j]*exp(v-ceiling);
                }
                mass+=sum;
            }
            acc[i]=ceiling+log(mass);
            continue;
        }
        for(int l=0;l<count;l++){
            pairs++;
            double sum=0,peak=-1.e99,scores[Q];
            #pragma omp simd reduction(max:peak)
            for(int j=0;j<Q;j++){
                double score=(h[j]*A[l]+h[Q+j]*B[l]+h[2*Q+j]*C[l]+h[3*Q+j]*D[l])*denom[j];
                scores[j]=score;
                peak=fmax(score,peak);
            }
            if(peak>U[l]+1.e-6)return -1;
            #pragma omp simd reduction(+:sum)
            for(int j=0;j<Q;j++) sum+=mix[j]*exp(scores[j]-peak);
            if(peak>best){mass=mass*exp(best-peak)+sum;best=peak;}
            else mass+=exp(peak-best)*sum;
        }
        acc[i]=best+log(mass);
    }
    return pairs;
}

/* All 33 arrival times. A pixel's quadrature order is selected independently.
   The coherent bound is independent of inclination and polarization. */
DISPATCH
long integrate(int n,const Z *w,const Z *center,const Z *up,const double *t,
               const int32_t *pixels,int count,const double *h,const double *mix,
               int q,double *acc) {
    long used=0;
    for(int i=0;i<count;i++){
        int p=pixels[i],m[3];
        double f[3],g[3],d[3],aa=0,bb=0,ab=0,normal[3],norm=0;
        for(int k=0;k<3;k++){
            int j=k*n+p;
            f[k]=creal(w[j]);g[k]=cimag(w[j]);
            aa+=f[k]*f[k];bb+=g[k]*g[k];ab+=f[k]*g[k];
            m[k]=(int)t[j];d[k]=t[j]-m[k];m[k]+=k*438*K;
        }
        for(int k=0;k<3;k++){
            int a=(k+1)%3,b=(k+2)%3;
            normal[k]=f[a]*g[b]-f[b]*g[a];
            norm+=normal[k]*normal[k];
        }
        double inv=norm>1.e-10?.5/norm:0.;
        double A[N],B[N],C[N],D[N],U[N],best=-1.e99;
        for(int l=0;l<N;l++){
            Z a=0,b=0,r=0;
            double energy=0;
            for(int k=0;k<3;k++){
                Z v=l==16?center[k*n+p]:at(up,m[k]+(l-16)*(K/8),d[k]);
                a+=f[k]*v;b+=g[k]*v;r+=normal[k]*v;energy+=sq(v);
            }
            A[l]=.5*sq(a);B[l]=.5*sq(b);
            C[l]=.5*creal(a*conj(b));D[l]=.5*cimag(a*conj(b));
            U[l]=.5*energy-inv*sq(r)+1e-6;
            best=fmax(best,U[l]);
        }
        /* Pair the signs of cos(i). Tile for cache even at 192^2. */
        double total=0.;
        for(int start=0;start<q;start+=256){
            int len=q-start<256?q-start:256;
            double H[4][256];
            #pragma omp simd
            for(int k=0;k<len;k++){
                int j=k+start;
                double den=h[j]*aa+h[q+j]*bb+h[2*q+j]*ab;
                for(int r=0;r<4;r++) H[r][k]=h[r*q+j]/den;
            }
            for(int l=0;l<N;l++){
                if(U[l]<best-28.)continue;
                float s=0;
                #pragma omp simd reduction(+:s)
                for(int k=0;k<len;k++){
                    double mid=A[l]*H[0][k]+B[l]*H[1][k]+C[l]*H[2][k]-best;
                    double diff=D[l]*H[3][k];
                    s+=(float)mix[start+k]*(small_exp((float)(mid+diff))+small_exp((float)(mid-diff)));
                }
                total+=s;
                used+=2*len;
            }
        }
        /* Reject unreliable relative cutoff or floor. */
        if(total<1.e-6){
            // Rare very narrow response: no cutoff or exponential floor.
            double scale=-1.e99;
            total=0.;
            for(int j=0;j<q;j++){
                double den=h[j]*aa+h[q+j]*bb+h[2*q+j]*ab;
                for(int l=0;l<N;l++){
                    double mid=(A[l]*h[j]+B[l]*h[q+j]+C[l]*h[2*q+j])/den;
                    double diff=fabs(D[l]*h[3*q+j]/den);
                    double peak=mid+diff;
                    if(peak>scale){total*=exp(scale-peak);scale=peak;}
                    total+=mix[j]*exp(peak-scale)*(1.+exp(-2.*diff));
                }
            }
            best=scale;
            used+=2*q*N;
        }
        acc[i]=best+log(total);
    }
    return used;
}
