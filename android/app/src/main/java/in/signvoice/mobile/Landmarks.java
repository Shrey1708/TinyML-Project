package in.signvoice.mobile;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import androidx.camera.core.ImageProxy;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker;
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker;
import java.util.ArrayList;
import java.util.List;
import static java.lang.Math.*;
import static in.signvoice.mobile.Features.norm;

/** Image-mode detectors, with pixel-space wrist assignment before normalization. */
final class Landmarks implements AutoCloseable {
    private final HandLandmarker hands;
    private final PoseLandmarker pose;
    private static final int[] POSE = {0,11,12,13,14,15,16};

    Landmarks(Context context) {
        pose = PoseLandmarker.createFromOptions(context, PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(base("pose_landmarker_lite.task")).build());
        try {
            hands = HandLandmarker.createFromOptions(context, HandLandmarker.HandLandmarkerOptions.builder()
                    .setBaseOptions(base("hand_landmarker.task")).setNumHands(2).build());
        } catch (RuntimeException e) { pose.close(); throw e; }
    }

    private static BaseOptions base(String model) {
        return BaseOptions.builder().setModelAssetPath(model).build();
    }

    private List<float[]> detectHands(MPImage img, int x, int y) {
        var result = hands.detect(img);
        List<float[]> found = new ArrayList<>(2);
        for (int i=0; i<result.landmarks().size(); i++) {
            var points = result.landmarks().get(i);
            var world = result.worldLandmarks().get(i);
            var root = world.get(0);
            var m = world.get(9);
            float dx=m.x()-root.x(), dy=m.y()-root.y(), dz=m.z()-root.z();
            float scale=max(1e-6f,(float)sqrt(dx*dx+dy*dy+dz*dz));
            float[] hand = new float[63];
            for (int j=0; j<21; j++) {
                hand[j*2] = x + points.get(j).x()*img.getWidth();
                hand[j*2+1] = y + points.get(j).y()*img.getHeight();
                hand[42+j] = (world.get(j).z()-root.z())/scale;
            }
            found.add(hand);
        }
        return found;
    }

    private static float distance(float[] h, float[] body, int slot) {
        return norm(h[0]-body[10+slot*2], h[1]-body[11+slot*2]);
    }

    private float[] retry(Bitmap frame, float[] body, float shoulder, int slot, float[] other) {
        int side = max(1,min(min(frame.getWidth(),frame.getHeight()),(int)rint(1.6*shoulder)));
        int x = max(0,min(frame.getWidth()-side,(int)rint(body[10+2*slot]-side/2.0)));
        int y = max(0,min(frame.getHeight()-side,(int)rint(body[11+2*slot]-side/2.0)));
        Bitmap crop = Bitmap.createBitmap(frame,x,y,side,side);
        MPImage img = new BitmapImageBuilder(crop).build();
        float[] best = null;
        float limit = .45f*shoulder;
        try {
            for (float[] h : detectHands(img,x,y)) {
                float d = distance(h,body,slot);
                if (d>limit || d>=distance(h,body,1-slot)) continue;
                if (other!=null && norm(h[0]-other[0],h[1]-other[1]) < .1f*shoulder) continue;
                best=h;
                limit=d;
            }
        } finally {
            img.close();
            if (crop!=frame) crop.recycle();
        }
        return best;
    }

    float[] extract(ImageProxy proxy) {
        // CameraX delivers sensor pixels without the front preview's reflection.
        Bitmap frame=proxy.toBitmap();
        int rotation=proxy.getImageInfo().getRotationDegrees();
        if (rotation!=0) {
            Matrix transform=new Matrix();
            transform.postRotate(rotation);
            Bitmap rotated=Bitmap.createBitmap(frame,0,0,frame.getWidth(),frame.getHeight(),transform,false);
            if (rotated!=frame) frame.recycle();
            frame=rotated;
        }
        MPImage img=new BitmapImageBuilder(frame).build();
        try {
            float[] a=new float[147];
            var result=pose.detect(img);
            if (result.landmarks().isEmpty()) return a;
            var points=result.landmarks().get(0);
            float[] body=new float[14];
            for (int i=0; i<POSE.length; i++) {
                var point=points.get(POSE[i]);
                body[2*i]=point.x()*frame.getWidth();
                body[2*i+1]=point.y()*frame.getHeight();
            }
            float width=Features.dist(body,2,4);
            float scale=max(width,1f), cx=(body[2]+body[4])/2, cy=(body[3]+body[5])/2;
            for (int i=0; i<14; i+=2) {
                a[i]=(body[i]-cx)/scale;
                a[i+1]=(body[i+1]-cy)/scale;
            }
            a[144]=1;
            float[][] slots=new float[2][];
            var found=detectHands(img,0,0);
            if (found.size()==1) {
                float[] h=found.get(0);
                slots[distance(h,body,0)<=distance(h,body,1) ? 0 : 1]=h;
            } else if (found.size()==2) {
                float[] h=found.get(0), k=found.get(1);
                int first=distance(h,body,0)+distance(k,body,1)<=distance(h,body,1)+distance(k,body,0) ? 0 : 1;
                slots[first]=h; slots[1-first]=k;
            }
            for (int s=0; s<2; s++) {
                if (slots[s]==null) slots[s]=retry(frame,body,width,s,slots[1-s]);
                float[] h=slots[s];
                if (h==null) continue;
                int off=14+44*s;
                a[off]=(h[0]-cx)/scale; a[off+1]=(h[1]-cy)/scale;
                float palm=max(1f,Features.dist(h,0,18));
                for (int j=0; j<42; j++) a[off+2+j]=(h[j]-h[j%2])/palm;
                System.arraycopy(h,42,a,102+21*s,21);
                a[145+s]=1;
            }
            return a;
        } finally {
            img.close();
            frame.recycle();
        }
    }

    @Override public void close() { hands.close(); pose.close(); }
}
