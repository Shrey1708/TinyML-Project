package in.signvoice.mobile;

import java.util.Arrays;
import static java.lang.Math.*;

/** Port of align_gesture, resample_sequence and encode_branches. */
final class Features {
    static final int N = 48, WIDTH = 172;
    static final double SPAN = 2.76;
    static final int[] TIPS = {4, 8, 12, 16, 20};
    private static final int[] FROM = {0, 1, 2, 3, 0, 0, 0}, TO = {1, 2, 3, 4, 2, 3, 4};
    private static final int[][] GROUPS = {{0,14,144},{14,58,145},{58,102,146},{102,123,145},{123,144,146}};

    static float height(float[] a) { return min(a[11], a[13]); }
    static float norm(float x, float y) { return (float)sqrt(x*x + y*y); }
    static float dist(float[] a, int i, int j) { return norm(a[i]-a[j], a[i+1]-a[j+1]); }
    static float percentile(float[] values, int n, double p) {
        Arrays.sort(values, 0, n);
        double f = (n - 1) * p;
        int i = (int)f;
        return (float)(values[i] + (f-i)*(values[(int)ceil(f)]-values[i]));
    }

    static float[][] align(float[][] raw) {
        float[] ys = new float[N];
        int count = 0;
        for (float[] a : raw) if (a[144] > 0) ys[count++] = height(a);
        if (count == 0) return raw;
        float threshold = min(1.1f, percentile(ys, count, .9) - .2f);
        int start = N, end = -1;
        boolean previous = false;
        for (int i=0; i<N; i++) {
            boolean raised = raw[i][144] > 0 && height(raw[i]) <= threshold;
            if (raised && previous) {
                start = min(start, max(0, i-5));
                end = min(N-1, i+4);
            }
            previous = raised;
        }
        if (end-start < 9 || end-start == N-1) return raw;
        float[][] aligned = new float[N][];
        for (int t=0; t<N; t++) {
            double at = start + (end-start)*t/(double)(N-1);
            float[] a = raw[(int)at], b = raw[(int)ceil(at)];
            double f = at - (int)at;
            float[] row = raw[(int)rint(at)].clone();
            for (int[] g : GROUPS) {
                if (a[g[2]] == 0 || b[g[2]] == 0) continue;
                for (int j=g[0]; j<g[1]; j++) row[j] = (float)((1-f)*a[j] + f*b[j]);
            }
            aligned[t] = row;
        }
        return aligned;
    }

    static byte[] encode(float[][] raw, float scale, int zero) {
        float[][] seq = align(raw);
        float[] mean = new float[4];
        int count = 0;
        for (float[] a : seq) if (a[144] > 0) {
            count++;
            for (int j=0; j<4; j++) mean[j] += a[10+j];
        }
        for (int j=0; j<4; j++) mean[j] /= max(1, count);
        float[][] last = new float[2][10];
        float[] f = new float[WIDTH], p = new float[42];
        byte[] bytes = new byte[N*WIDTH];
        for (int t=0; t<N; t++) {
            float[] a = seq[t], prev = seq[max(0,t-1)];
            System.arraycopy(a,0,f,0,14);
            for (int j=0; j<4; j++) {
                f[14+j] = a[10+j]-a[j%2];
                f[20+j] = (a[10+j]-prev[10+j])*a[144]*prev[144];
                f[28+j] = a[10+j]-a[6+j];
                f[32+j] = (a[10+j]-mean[j])*a[144];
                f[36+j] = abs(f[20+j]);
            }
            f[18] = a[10]-a[12]; f[19] = a[11]-a[13];
            f[24] = a[144]; f[25] = abs(f[18]); f[26] = abs(f[19]); f[27] = norm(f[18],f[19]);
            for (int slot=0; slot<2; slot++) {
                int h=14+44*slot, w=10+2*slot, k=40+44*slot, mask=145+slot;
                int wrist = a[mask] != 0 ? h : w;
                f[k]=a[wrist]; f[k+1]=a[wrist+1];
                float gain = max(.15f, min(1f, (1.6f-a[w+1])/.7f));
                System.arraycopy(a,h+2,p,0,42);
                float palm = max(.25f, dist(p,10,34));
                for (int i=10; i<=34; i+=8) palm = max(palm,norm(p[i],p[i+1]));
                for (int i=0; i<42; i++) p[i] = max(-3f,min(3f,p[i]/palm));
                for (int i=0; i<5; i++) {
                    int tip = 2*TIPS[i], base = tip-6;
                    for (int j=0; j<2; j++) {
                        int offset=2*i+j;
                        float val=p[tip+j];
                        f[k+2+offset]=val*gain;
                        f[k+12+offset]=(val-p[base+j])*gain;
                        f[k+34+offset]=t==0 ? 0 : (val-last[slot][offset])*a[mask]*prev[mask]*gain;
                        last[slot][offset]=val;
                    }
                    float path = dist(p,base,base+2)+dist(p,base+2,base+4)+dist(p,base+4,tip);
                    f[k+22+i]=dist(p,tip,base)/max(path,1e-5f)*gain;
                }
                for (int i=0; i<7; i++) f[k+27+i]=dist(p,2*TIPS[FROM[i]],2*TIPS[TO[i]])*gain;
                for (int i=0; i<21; i++) f[128+21*slot+i]=a[102+21*slot+i]*gain;
                f[170+slot]=a[mask];
            }
            for (int j=0; j<WIDTH; j++)
                bytes[t*WIDTH+j]=(byte)max(-128,min(127,(int)rint(f[j]/scale)+zero));
        }
        return bytes;
    }
}
