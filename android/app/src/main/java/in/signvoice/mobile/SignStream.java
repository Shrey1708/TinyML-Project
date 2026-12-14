package in.signvoice.mobile;

import java.util.ArrayList;
import java.util.List;
import static java.lang.Math.*;
import static in.signvoice.mobile.Features.*;

/** One gesture per release. Times are monotonic camera seconds, not frame counts. */
final class SignStream {
    record Result(String label, double score) {}
    interface Model { Result predict(float[][] window, float[][] active); }
    private record Sample(double time, float[] f) {}
    private final List<Sample> frames = new ArrayList<>();
    private final Model model;
    private double start, rest, baseline, since, eveningTime;
    private boolean ready, spoken;
    private int tracked, streak;
    private Result candidate, evening;
    String status;

    SignStream(Model model) { this.model=model; reset(); }
    void reset() {
        frames.clear();
        ready=false; rest=-1; baseline=1.6;
        clearStroke();
        status="Lower both hands to begin";
    }
    private void clearStroke() {
        start=since=-1;
        tracked=streak=0;
        spoken=false;
        candidate=evening=null;
    }

    private static boolean raised(float[] a,int s) {
        return a[11+2*s]<.85f && a[145+s]>0;
    }
    private static boolean still(float[] a, float[] b, double dt) {
        boolean seen=false;
        for (int s=0; s<2; s++) {
            if (raised(a,s)!=raised(b,s)) return false;
            if (!raised(b,s)) continue;
            seen=true;
            int w=14+44*s;
            if (norm(a[w]-b[w],a[w+1]-b[w+1])>=.4*dt) return false;
            for (int tip:TIPS) {
                int j=w+2+2*tip;
                if (norm(a[j]-b[j],a[j+1]-b[j+1])>=1.8*dt) return false;
            }
        }
        return seen;
    }

    private float[][] window() {
        int n=frames.size(), first=1;
        double[] time=new double[n];
        // Compress stationary segments longer than 550 ms into 120 ms.
        for (int i=1; i<=n; i++) {
            if (i<n) {
                Sample a=frames.get(i-1), b=frames.get(i);
                time[i]=b.time-a.time;
                if (still(a.f,b.f,time[i])) continue;
            }
            double duration=frames.get(i-1).time-frames.get(first-1).time;
            if (duration>=.55) for (int j=first;j<i;j++) time[j]*=.12/duration;
            first=i+1;
        }
        for (int i=1;i<n;i++) time[i]+=time[i-1];
        float[][] out=new float[N][];
        for (int i=0,k=0; i<N; i++) {
            double target=time[n-1]-SPAN+i*SPAN/(N-1);
            while (k+1<n && (time[k]+time[k+1])/2<target) k++;
            out[i]=frames.get(k).f.clone();
        }
        if (baseline<1.25) for (int s=0;s<2;s++) {
            float[] ys=new float[N];
            for (int i=0;i<N;i++) ys[i]=out[i][11+2*s];
            float base=percentile(ys,N,.9);
            if (base>.65f && base<1.25f) for (float[] f:out) {
                float d=(1.6f-base)*max(0f,min(1f,(f[11+2*s]-base+.3f)/.3f));
                f[11+2*s]+=d;
                f[15+44*s]+=d*f[145+s];
            }
        }
        return normalize(out);
    }

    static float[][] normalize(float[][] raw) {
        int left=0, right=0;
        for (float[] a:raw) if (a[144]>0) {
            if (a[11]<.85f) left++;
            if (a[13]<.85f) right++;
        }
        if (left<4 || right>=4) return raw;
        int[] map={0,1,4,5,2,3,8,9,6,7,12,13,10,11};
        float[][] out=new float[raw.length][147];
        for (int i=0;i<raw.length;i++) {
            float[] a=raw[i], b=out[i];
            for (int j=0;j<14;j++) b[j]=a[map[j]];
            System.arraycopy(a,58,b,14,44); System.arraycopy(a,14,b,58,44);
            for (int j=0;j<102;j+=2) b[j]*=-1;
            System.arraycopy(a,123,b,102,21); System.arraycopy(a,102,b,123,21);
            b[144]=a[144]; b[145]=a[146]; b[146]=a[145];
        }
        return out;
    }

    private boolean holding(double t) {
        if (since<0 || t-since<1.35) return false;
        int n=0;
        float balance=0;
        for (Sample sample:frames) if (t-sample.time<=1.35) {
            n++;
            balance+=sample.f[11]-sample.f[13];
        }
        if (n<4) return false;
        int s=balance<=0 ? 0:1, w=10+2*s;
        float minX=Float.MAX_VALUE, minY=minX, maxX=-minX, maxY=-minY, hits=0;
        for (Sample sample:frames) if (t-sample.time<=1.35) {
            float[] a=sample.f;
            minX=min(minX,a[w]); maxX=max(maxX,a[w]);
            minY=min(minY,a[w+1]); maxY=max(maxY,a[w+1]);
            hits+=a[145+s];
        }
        return maxX-minX<.12 && maxY-minY<.12 && hits>=n*.6;
    }

    private Result finish(Result event) {
        while (!frames.isEmpty() && frames.get(0).time<rest) frames.remove(0);
        baseline=-Double.MAX_VALUE;
        for (Sample f:frames) baseline=max(baseline,height(f.f));
        ready=true;
        status=event!=null || spoken ? "Ready to sign" : "Unclear · try again";
        clearStroke();
        return event;
    }

    Result update(double t,float[] a) {
        if (!frames.isEmpty()) {
            double gap=t-frames.get(frames.size()-1).time;
            if (gap<=0 || gap>=.45) reset();
        }
        if (a[144]==0) { reset(); status="Move into view"; return null; }
        frames.add(new Sample(t,a));
        double cutoff=start>=0 && !spoken ? min(t-SPAN,start-.35):t-SPAN;
        while (frames.size()>1 && frames.get(1).time<=cutoff) frames.remove(0);
        double y=height(a);
        if (start<0 && y>.65) {
            baseline=y;
            for (Sample f:frames) if (t-f.time<=.6) baseline=max(baseline,height(f.f));
        }
        boolean lowered=y>min(1.2,baseline-.14);
        if (!lowered) rest=-1;
        else if (rest<0) rest=t;
        boolean released=lowered && t-rest>=.15;
        if (start<0) {
            if (released) { ready=true; status="Ready to sign"; }
            if (!ready || y>=min(.85,baseline-.28)) return null;
            start=t; ready=false;
        }
        if (spoken) return released ? finish(null):null;
        if (t-start>SPAN+1.5) { reset(); status="Lower hands and try again"; return null; }
        if (raised(a,0) || raised(a,1)) tracked++;
        if (t-start>=.30 && tracked>=2) {
            int i=0;
            while (frames.get(i).time<start) i++;
            float[][] active=new float[frames.size()-i][];
            for (int j=0;j<active.length;j++) active[j]=frames.get(i+j).f;
            active=normalize(active);
            Result next=model.predict(window(),active);
            boolean same=candidate!=null && candidate.label.equals(next.label);
            streak=next.score<.70 ? 0 : same ? streak+1 : 1;
            if (!same || next.score<.90) since=-1;
            if (next.score>=.90 && since<0) since=t;
            candidate=next;
            if (streak>=2 && next.label.equals("Evening")) {
                if ("Evening".equals(Checks.motion(active))) { evening=next; eveningTime=t; }
            } else if (!next.label.equals("Evening") && next.score>=.7) evening=null;
        }
        if (released) {
            Result best=streak>=2 ? candidate : t-eveningTime<=.35 ? evening : null;
            return finish(rest-start>=.30 ? best:null);
        }
        status=tracked<2 ? "Keep your hand in view" : "Lower hands to finish";
        if (!lowered && streak>=2 && !candidate.label.equals("Morning")
                && !candidate.label.equals("Night") && holding(t)) {
            spoken=true;
            status="Lower hands for next sign";
            return candidate;
        }
        return null;
    }
}
