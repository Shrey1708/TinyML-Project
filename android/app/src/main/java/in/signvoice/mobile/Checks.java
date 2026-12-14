package in.signvoice.mobile;

import java.util.Arrays;
import java.util.List;
import static java.lang.Math.*;
import static in.signvoice.mobile.Features.*;
import in.signvoice.mobile.SignStream.Result;

/** Phase 4 decision checks applied to actual observations, not padded frames. */
final class Checks {
    private final List<String> names;
    private final double[] weights;
    private final double bias;

    Checks(List<String> names, double[] weights, double bias) {
        this.names=names;
        this.weights=weights;
        this.bias=bias;
    }

    static String motion(float[][] a) {
        int n=0, left=0, visible=0;
        float[] y=new float[a.length];
        float minY=Float.MAX_VALUE, maxY=-minY, minX=minY, maxX=-minY;
        float peakX=-minY, sweep=0;
        float[] prev=null;
        for (float[] f:a) {
            if (f[144]==0 || f[13]>=.85f) continue;
            if (f[11]<.85f) left++;
            if (f[146]>0) visible++;
            float relative=f[12]-f[0];
            peakX=max(peakX,relative);
            sweep=max(sweep,peakX-relative);
            boolean moved=prev==null || norm(f[12]-prev[12],f[13]-prev[13])>.01;
            prev=f;
            if (!moved) continue;
            y[n++]=f[13];
            minX=min(minX,f[12]); maxX=max(maxX,f[12]);
            minY=min(minY,f[13]); maxY=max(maxY,f[13]);
        }
        if (n<6 || left>=4 || visible<2) return null;
        if (sweep>=.35f && minY>-.30f) return "Evening";
        if (n<9 || maxX-minX>.35f || maxY-minY<.45f) return null;
        double peak=0, change=0;
        int hits=0;
        for (int i=0;i<n;i++) if (y[i]<=minY+.15f) { peak+=i; hits++; }
        peak/=hits*(n-1);
        for (int i=0;i<n/3;i++) change+=y[n-1-i]-y[i];
        change/=n/3;
        if (peak<=.43 && change>.20) return "Night";
        if (peak>=.53 && change<-.10) return "Morning";
        return null;
    }

    private static float[] describe(float[][] a) {
        int pose=0, hands=0;
        float[][] shape=new float[8][a.length], wrist=new float[2][a.length];
        float[][] seen=new float[a.length][];
        for (float[] f:a) {
            if (f[144]==0 || f[13]>=.65f) continue;
            wrist[0][pose]=f[12]-f[0]; wrist[1][pose++]=f[13]-f[1];
            if (f[146]==0) continue;
            boolean duplicate=false;
            for (int i=0;i<hands;i++) {
                boolean equal=true;
                for (int j=60;j<102;j++) if (seen[i][j]!=f[j]) { equal=false; break; }
                if (equal) { duplicate=true; break; }
            }
            if (duplicate) continue;
            seen[hands]=f;
            float scale=.25f;
            for (int j=70;j<=94;j+=8) scale=max(scale,norm(f[j],f[j+1]));
            float reach=0;
            for (int j=8;j<=20;j+=4) {
                shape[0][hands]+=f[123+j]*.25f;
                int k=60+j*2;
                reach+=norm(f[k],f[k+1])/scale*(j==8 ? 1 : -1/3f);
            }
            shape[1][hands]=f[76]/scale; shape[2][hands]=f[77]/scale;
            shape[3][hands]=reach; shape[4][hands]=f[68]/scale;
            shape[5][hands]=f[127]; shape[6][hands]=f[13]-f[1];
            shape[7][hands++]=f[12]-f[0];
        }
        if (hands<4) return null;
        float[] d=new float[14];
        for (int j=0;j<8;j++) d[j]=percentile(shape[j],hands,.5);
        for (int j=0;j<2;j++) {
            float[] w=wrist[j];
            int stop=pose/4, start=3*pose/4;
            for (int i=0;i<stop;i++) d[12+j]-=w[i]/stop;
            for (int i=start;i<pose;i++) d[12+j]+=w[i]/(pose-start);
            Arrays.sort(w,0,pose);
            d[8+j]=w[pose-1]-w[0]; d[10+j]=w[0];
        }
        return d;
    }

    Result check(float[][] a, float[] scores) {
        int best=0;
        for (int i=1;i<scores.length;i++) if (scores[i]>scores[best]) best=i;
        String label=names.get(best);
        double score=scores[best], yesterday=scores[names.indexOf("Yesterday")];
        Result top=new Result(label,score);
        if ((label.equals("Night") || label.equals("Morning")) && a[a.length-1][13]>=.85f) {
            String motion=motion(a);
            if (("Night".equals(motion) || "Morning".equals(motion)) && !label.equals(motion)) {
                double other=scores[names.indexOf(motion)];
                return other>=.10 ? new Result(motion,.9*min(1,score+other)) : new Result(label,0);
            }
        }
        boolean saturday=label.equals("Saturday");
        if (!saturday && !label.equals("Yesterday") && !(label.equals("Thursday") && yesterday>=.4)) return top;
        float[] d=describe(a);
        if (d==null) return saturday ? new Result(label,0) : top;
        double z=bias;
        for (int i=0;i<d.length;i++) z+=weights[i]*d[i];
        double support=1/(1+exp(-z));
        if (saturday) {
            if (support>=.9 && yesterday>=.1) return new Result("Yesterday",support*min(1,score+yesterday));
            if (support>=.5 || (d[0]>.30 && d[1]<.70)) return new Result(label,0);
        } else if (support>=.9) return new Result("Yesterday",max(yesterday,(yesterday+support)/2));
        return top;
    }
}
