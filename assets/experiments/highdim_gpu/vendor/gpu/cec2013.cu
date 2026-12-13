// One independent candidate/component per block: batching cannot change arithmetic.
// No fast-math and no fused multiply-add. All problem arithmetic is binary64.
__device__ double osz(double z) {
    if(z==0.) return 0.;
    double h=log(fabs(z));
    double a=z>0.?10.:5.5, b=z>0.?7.9:3.1;
    return (z>0.?1.:-1.)*exp(h+0.049*(sin(a*h)+sin(b*h)));
}
// Same pairwise summation structure used by NumPy's contiguous double sum.
__device__ __noinline__ double pair_sum(const double* p,int n) {
    if(n<8){ double r=-0.0;for(int i=0;i<n;i++)r+=p[i];return r; }
    if(n<=128){
        double r0=p[0],r1=p[1],r2=p[2],r3=p[3],r4=p[4],r5=p[5],r6=p[6],r7=p[7];
        int i=8;
        for(;i<n-(n%8);i+=8){r0+=p[i];r1+=p[i+1];r2+=p[i+2];r3+=p[i+3];r4+=p[i+4];r5+=p[i+5];r6+=p[i+6];r7+=p[i+7];}
        double r=((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7));
        for(;i<n;i++)r+=p[i];return r;
    }
    int half=n/2;half-=half%8;return pair_sum(p,half)+pair_sum(p+half,n-half);
}
extern "C" __global__ void cec_components(
    const double* x,const int* indices,const double* shifts,const double* matrices,
    const int* matrix_offsets,const int* sizes,const int* kinds,const int* transforms,
    double* partial,int D,int K,int N) {
    int point=blockIdx.x,g=blockIdx.y,t=threadIdx.x;
    if(point>=N || g>=K)return;
    int n=sizes[g],mo=matrix_offsets[g],kind=kinds[g],flags=transforms[g];
    __shared__ double z[1024];
    __shared__ double terms[1024];
    __shared__ double terms2[1024];
    for(int i=t;i<n;i+=blockDim.x){
        double v;
        if(mo>=0){
            v=0.;
            for(int j=0;j<n;j++)v+=(x[(long long)point*D+indices[g*1024+j]]-shifts[g*1024+j])*matrices[mo+i*n+j];
        }else v=x[(long long)point*D+indices[g*1024+i]]-shifts[g*1024+i];
        if(flags&1)v=osz(v);
        if((flags&2) && v>0.)v=pow(v,1.+0.2*(double)i/(n-1)*sqrt(v));
        if(flags&4)v*=pow(10.,0.5*(double)i/(n-1));
        z[i]=v;
    }
    __syncthreads();
    const double twopi=6.283185307179586476925286766559;
    if(kind==3){
        // NumPy cumsum is sequential; preserve it even within a 1000-D component.
        if(t==0){double p=0.;for(int i=0;i<n;i++){p+=z[i];terms[i]=p*p;}partial[point*K+g]=pair_sum(terms,n);}
        return;
    }
    for(int i=t;i<n;i+=blockDim.x){
        double v=z[i];
        if(kind==0)terms[i]=pow(10.,6.*(double)i/(n-1))*(v*v);
        else if(kind==1)terms[i]=v*v-10.*cos(twopi*v)+10.;
        else if(kind==2){terms[i]=v*v;terms2[i]=cos(twopi*v);}
        else if(kind==4)terms[i]=v*v;
        else if(kind==5){
            double q=i+1<n?v*v-z[i+1]:0.;
            terms[i]=i+1<n?100.*(q*q)+(v-1.)*(v-1.):0.;
        }
    }
    __syncthreads();
    if(t==0){
        double value=pair_sum(terms,kind==5?n-1:n);
        if(kind==2)value=-20.*exp(-0.2*sqrt(value/n))-exp(pair_sum(terms2,n)/n)+20.+2.718281828459045235360287471353;
        partial[point*K+g]=value;
    }
}
extern "C" __global__ void cec_finish(const double* partial,const double* weights,double* out,int K,int N){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=N)return;
    double sum=0.;for(int g=0;g<K;g++)sum+=weights[g]*partial[p*K+g];out[p]=sum;
}
