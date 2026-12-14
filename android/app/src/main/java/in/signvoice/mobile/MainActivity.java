package in.signvoice.mobile;

import android.Manifest;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.provider.Settings;
import android.speech.tts.TextToSpeech;
import android.speech.tts.Voice;
import android.util.Log;
import android.util.Size;
import android.view.*;
import android.widget.*;
import androidx.activity.ComponentActivity;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.camera.core.*;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends ComponentActivity {
    private static final int BG=0xff0a191d, PANEL=0xff183136, MINT=0xff81ead0, MUTED=0xffb4c9c8;
    private static final int MATCH=-1, WRAP=-2;
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    private PreviewView view;
    private TextView status, word, detail, rate;
    private Button pause, sound, replay, flip, signs;
    private ProcessCameraProvider provider;
    private Landmarks detector;
    private Classifier classifier;
    private TextToSpeech speech;
    private boolean foreground, paused, initialized, permitted, muted, canSpeak;
    private int lens=CameraSelector.LENS_FACING_FRONT;
    private volatile int session;
    private String last;
    private final ActivityResultLauncher<String> permission=registerForActivityResult(
            new ActivityResultContracts.RequestPermission(), granted -> {
                permitted=granted;
                if (granted) startCamera(); else permissionNeeded();
            });

    @Override protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        if (saved!=null) {
            muted=saved.getBoolean("muted"); paused=saved.getBoolean("paused");
            lens=saved.getInt("lens",lens); last=saved.getString("word");
        }
        buildScreen();
        speech=new TextToSpeech(this, code -> runOnUiThread(() -> configureVoice(code)));
        worker.execute(() -> {
            try {
                classifier=new Classifier(getAssets());
                detector=new Landmarks(getApplicationContext());
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    initialized=true; signs.setEnabled(true);
                    startCamera();
                });
            } catch (Exception | LinkageError e) { failure("Could not load recognition models", e); }
        });
        var camera=ProcessCameraProvider.getInstance(this);
        camera.addListener(() -> {
            try { provider=camera.get(); startCamera(); }
            catch (Exception e) { failure("Camera unavailable",e); }
        },ContextCompat.getMainExecutor(this));
        permitted=hasPermission();
        if (!permitted) permission.launch(Manifest.permission.CAMERA);
    }

    private boolean hasPermission() {
        return checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED;
    }

    private void permissionNeeded() {
        status.setText("Allow camera access in Settings");
        pause.setText("Settings");
    }

    private void failure(String reason,Throwable e) {
        Log.e("SignVoice",reason,e);
        runOnUiThread(() -> {
            if (isDestroyed()) return;
            stopCamera();
            paused=true;
            status.setText(reason);
            pause.setText("Retry");
        });
    }

    private void stopCamera() {
        session++;
        if (provider!=null) provider.unbindAll();
        if (speech!=null) speech.stop();
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        rate.setText("");
    }

    private void startCamera() {
        if (!foreground || !permitted || !initialized || provider==null || isDestroyed()) return;
        stopCamera();
        if (paused) { status.setText("Recognition paused"); pause.setText("Resume"); return; }
        pause.setText("Pause");
        status.setText("Starting camera…");
        try {
            boolean front=provider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA);
            boolean back=provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA);
            flip.setEnabled(front && back);
            if (!front) lens=CameraSelector.LENS_FACING_BACK;
            if (!back) lens=CameraSelector.LENS_FACING_FRONT;
            var selector=new CameraSelector.Builder().requireLensFacing(lens).build();
            int rotation=view.getDisplay()!=null ? view.getDisplay().getRotation() : Surface.ROTATION_0;
            Preview preview=new Preview.Builder().setTargetRotation(rotation)
                    .setTargetAspectRatio(AspectRatio.RATIO_16_9).build();
            preview.setSurfaceProvider(view.getSurfaceProvider());
            boolean portrait=getResources().getConfiguration().orientation==Configuration.ORIENTATION_PORTRAIT;
            ImageAnalysis analysis=new ImageAnalysis.Builder().setTargetRotation(rotation)
                    .setTargetResolution(portrait ? new Size(720,1280):new Size(1280,720))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build();
            analysis.setAnalyzer(worker,new LiveSession(session));
            provider.bindToLifecycle(this,selector,preview,analysis);
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        } catch (Exception e) { failure("Cannot start camera",e); }
    }

    private final class LiveSession implements ImageAnalysis.Analyzer {
        final int id;
        final SignStream stream=new SignStream(classifier);
        double lastTime=-1, periodStart=-1, fps;
        int count;
        LiveSession(int id) { this.id=id; }
        @Override public void analyze(ImageProxy frame) {
            try {
                if (session!=id) return;
                double now=frame.getImageInfo().getTimestamp()*1e-9;
                if (now>=lastTime && now-lastTime<.055) return;
                lastTime=now;
                var event=stream.update(now,detector.extract(frame));
                if (periodStart<0) periodStart=now;
                count++;
                if (now-periodStart>=1) {
                    fps=(count-1)/(now-periodStart);
                    count=1; periodStart=now;
                }
                String message=stream.status;
                String speed=fps>0 ? String.format(Locale.US,"%.1f fps",fps) : "";
                runOnUiThread(() -> {
                    if (session!=id) return;
                    status.setText(message);
                    rate.setText(speed);
                    if (event!=null) {
                        last=event.label();
                        word.setText(last);
                        replay.setEnabled(canSpeak && !muted);
                        if (!muted && canSpeak) speak(last);
                    }
                });
            } catch (RuntimeException | LinkageError e) {
                if (session==id) failure("Recognition stopped",e);
            } finally { frame.close(); }
        }
    }

    private void configureVoice(int code) {
        if (isDestroyed() || speech==null) return;
        if (code==TextToSpeech.SUCCESS && speech.getVoices()!=null) {
            Voice best=null;
            for (Voice v:speech.getVoices()) {
                var locale=v.getLocale();
                var features=v.getFeatures();
                if (v.isNetworkConnectionRequired() || locale==null || !"en".equals(locale.getLanguage())
                        || (features!=null && features.contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED))) continue;
                if (best==null || locale.getCountry().equals(Locale.getDefault().getCountry())) best=v;
            }
            canSpeak=best!=null && speech.setVoice(best)==TextToSpeech.SUCCESS;
        }
        voiceState();
    }

    private void voiceState() {
        detail.setText(!canSpeak ? "Install an offline English voice for audio" :
                muted ? "Captions only" : "Offline English voice");
        sound.setText(!canSpeak ? "Voice help" : muted ? "Unmute" : "Mute");
        replay.setEnabled(last!=null && canSpeak && !muted);
    }

    private void speak(String text) {
        if (speech.speak(text,TextToSpeech.QUEUE_ADD,null,"sign-"+System.nanoTime())==TextToSpeech.ERROR) {
            canSpeak=false;
            voiceState();
        }
    }

    private void showGuide() {
        boolean resume=!paused;
        paused=true;
        stopCamera();
        new AlertDialog.Builder(this).setTitle("30 signs")
            .setMessage("Keep your shoulders and hands in view. Start at rest, sign once, then lower both hands. Wait for Ready before the next sign.\n\n"
                    +String.join("   ·   ",classifier.labels))
            .setPositiveButton("Done",null)
            .setOnDismissListener(d -> { paused=!resume; startCamera(); }).show();
    }

    private int dp(int size) { return Math.round(size*getResources().getDisplayMetrics().density); }
    private GradientDrawable surface(int color,int radius) {
        GradientDrawable shape=new GradientDrawable();
        shape.setColor(color); shape.setCornerRadius(dp(radius)); return shape;
    }
    private LinearLayout row(boolean vertical) {
        LinearLayout l=new LinearLayout(this);
        l.setOrientation(vertical ? LinearLayout.VERTICAL:LinearLayout.HORIZONTAL);
        l.setGravity(Gravity.CENTER_VERTICAL); return l;
    }
    private TextView text(String value,int size,int color,boolean bold) {
        TextView v=new TextView(this);
        v.setText(value); v.setTextSize(size); v.setTextColor(color);
        if (bold) v.setTypeface(Typeface.DEFAULT,Typeface.BOLD);
        v.setGravity(Gravity.CENTER_VERTICAL);
        return v;
    }
    private Button button(String value,boolean primary,View.OnClickListener click) {
        Button b=new Button(this);
        b.setAllCaps(false); b.setText(value); b.setTextSize(14);
        b.setTextColor(primary ? BG:MINT); b.setBackground(surface(primary ? MINT:PANEL,16));
        b.setMinWidth(0); b.setMinimumWidth(0); b.setPadding(dp(8),0,dp(8),0);
        b.setOnClickListener(click);
        b.setOnTouchListener((v,e) -> { v.setAlpha(e.getAction()==MotionEvent.ACTION_DOWN ? .65f:1f); return false; });
        return b;
    }

    private void buildScreen() {
        boolean landscape=getResources().getConfiguration().orientation==Configuration.ORIENTATION_LANDSCAPE;
        LinearLayout root=row(true); root.setBackgroundColor(BG);
        ViewCompat.setOnApplyWindowInsetsListener(root,(v,win) -> {
            var bars=win.getInsets(WindowInsetsCompat.Type.systemBars()|WindowInsetsCompat.Type.displayCutout());
            v.setPadding(dp(16)+bars.left,dp(8)+bars.top,dp(16)+bars.right,dp(14)+bars.bottom);
            return win;
        });
        LinearLayout header=row(false);
        ImageView icon=new ImageView(this); icon.setImageResource(R.drawable.ic_sign);
        header.addView(icon,dp(42),dp(42));
        header.addView(text(" SignVoice",22,Color.WHITE,true),new LinearLayout.LayoutParams(0,WRAP,1));
        signs=button("30 signs",false,v -> showGuide()); signs.setEnabled(false);
        header.addView(signs,dp(96),dp(48));
        root.addView(header,MATCH,dp(56));
        LinearLayout body=row(!landscape);
        root.addView(body,new LinearLayout.LayoutParams(MATCH,0,1));
        FrameLayout camera=new FrameLayout(this);
        camera.setBackground(surface(Color.BLACK,24)); camera.setClipToOutline(true);
        view=new PreviewView(this);
        view.setImplementationMode(PreviewView.ImplementationMode.COMPATIBLE);
        view.setScaleType(PreviewView.ScaleType.FIT_CENTER);
        camera.addView(view,MATCH,MATCH);
        flip=button("Flip",false,v -> {
            lens=lens==CameraSelector.LENS_FACING_FRONT ? CameraSelector.LENS_FACING_BACK : CameraSelector.LENS_FACING_FRONT;
            startCamera();
        });
        flip.setEnabled(false);
        var corner=new FrameLayout.LayoutParams(dp(64),dp(48),Gravity.END|Gravity.TOP);
        corner.setMargins(dp(12),dp(12),dp(12),dp(12));
        camera.addView(flip,corner);
        rate=text("",13,Color.WHITE,true); rate.setShadowLayer(6,0,1,Color.BLACK);
        var pos=new FrameLayout.LayoutParams(WRAP,dp(48),Gravity.START|Gravity.TOP);
        pos.setMargins(dp(18),dp(12),0,0); camera.addView(rate,pos);
        status=text("Loading models…",15,MINT,true);
        status.setBackground(surface(0xE60A191D,16)); status.setGravity(Gravity.CENTER);
        status.setPadding(dp(10),dp(10),dp(10),dp(10));
        var bottom=new FrameLayout.LayoutParams(MATCH,WRAP,Gravity.BOTTOM);
        bottom.setMargins(dp(12),dp(10),dp(12),dp(12)); camera.addView(status,bottom);
        body.addView(camera,new LinearLayout.LayoutParams(landscape?0:MATCH,landscape?MATCH:0,1));
        LinearLayout panel=row(true);
        panel.setPadding(landscape?dp(16):0,dp(12),0,0);
        panel.addView(text("LAST SIGN",12,MINT,true));
        word=text(last==null ? "Waiting for a sign" : last,landscape?25:30,Color.WHITE,true);
        panel.addView(word,MATCH,WRAP);
        detail=text("Checking offline voice…",13,MUTED,false);
        detail.setPadding(0,dp(3),0,dp(14)); panel.addView(detail,MATCH,WRAP);
        LinearLayout controls=row(false);
        pause=button("Pause",true,v -> {
            if (!permitted) {
                startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,Uri.parse("package:"+getPackageName())));
                return;
            }
            if (!initialized || provider==null) { if (paused) recreate(); return; }
            paused=!paused; startCamera();
        });
        replay=button("Replay",false,v -> { if (canSpeak && !muted && last!=null) speak(last); });
        replay.setEnabled(false);
        sound=button("Mute",false,v -> {
            if (!canSpeak) {
                Toast.makeText(this,"Open Android text-to-speech settings, install an English voice and restart SignVoice.",Toast.LENGTH_LONG).show();
                return;
            }
            muted=!muted; if (muted) speech.stop(); voiceState();
        });
        for (Button b:new Button[]{pause,replay,sound}) {
            var p=new LinearLayout.LayoutParams(0,dp(52),1);
            if (b!=pause) p.setMarginStart(dp(8));
            controls.addView(b,p);
        }
        panel.addView(controls,MATCH,WRAP);
        body.addView(panel,landscape ? dp(294):MATCH,WRAP);
        setContentView(root);
    }

    @Override protected void onStart() {
        super.onStart(); foreground=true;
        permitted=hasPermission();
        if (permitted) startCamera(); else permissionNeeded();
    }
    @Override protected void onStop() {
        foreground=false; stopCamera(); super.onStop();
    }
    @Override protected void onSaveInstanceState(Bundle bundle) {
        bundle.putBoolean("paused",paused); bundle.putBoolean("muted",muted);
        bundle.putInt("lens",lens); bundle.putString("word",last);
        super.onSaveInstanceState(bundle);
    }
    @Override protected void onDestroy() {
        if (speech!=null) speech.shutdown();
        worker.execute(() -> {
            if (detector!=null) detector.close();
            if (classifier!=null) classifier.close();
        });
        worker.shutdown();
        super.onDestroy();
    }
}
