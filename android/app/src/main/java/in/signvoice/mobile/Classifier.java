package in.signvoice.mobile;

import android.content.res.AssetManager;
import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;
import org.json.JSONObject;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import in.signvoice.mobile.SignStream.Result;

final class Classifier implements SignStream.Model, AutoCloseable {
    private final Interpreter engine;
    private final ByteBuffer input=direct(Features.N*Features.WIDTH);
    private final ByteBuffer output=direct(30);
    private final float scale, outScale;
    private final int zero, outZero;
    private final Checks checks;
    final List<String> labels;

    private static ByteBuffer direct(int length) {
        return ByteBuffer.allocateDirect(length).order(ByteOrder.nativeOrder());
    }

    private static byte[] asset(AssetManager assets,String name) throws IOException {
        try (InputStream in=assets.open(name); ByteArrayOutputStream out=new ByteArrayOutputStream()) {
            byte[] bytes=new byte[8192];
            for (int n; (n=in.read(bytes))!=-1;) out.write(bytes,0,n);
            return out.toByteArray();
        }
    }

    private static String sha256(AssetManager assets,String name) throws Exception {
        var digest=MessageDigest.getInstance("SHA-256");
        try (InputStream in=assets.open(name)) {
            byte[] bytes=new byte[8192];
            for (int n; (n=in.read(bytes))!=-1;) digest.update(bytes,0,n);
        }
        var hex=new StringBuilder(64);
        for (byte b:digest.digest()) hex.append(String.format(Locale.US,"%02x",b&0xff));
        return hex.toString();
    }

    Classifier(AssetManager assets) throws Exception {
        var config=new JSONObject(new String(asset(assets,"preprocessing.json"),StandardCharsets.UTF_8));
        var hashes=config.getJSONObject("sha256");
        for (Iterator<String> keys=hashes.keys(); keys.hasNext();) {
            String name=keys.next();
            if (!sha256(assets,name).equals(hashes.getString(name))) {
                throw new IOException("Package checksum failed for "+name);
            }
        }
        labels=Arrays.asList(new String(asset(assets,config.getString("labels")),StandardCharsets.UTF_8).trim().split("\\r?\\n"));
        var data=new JSONObject(new String(asset(assets,"yesterday_verifier.json"),StandardCharsets.UTF_8));
        double[] weights=new double[14];
        for (int i=0;i<14;i++) weights[i]=data.getJSONArray("weights").getDouble(i);
        checks=new Checks(labels,weights,data.getDouble("bias"));
        byte[] model=asset(assets,config.getString("model"));
        ByteBuffer buffer=direct(model.length);
        buffer.put(model).rewind();
        engine=new Interpreter(buffer,new Interpreter.Options().setNumThreads(1));
        var src=engine.getInputTensor(0);
        var dst=engine.getOutputTensor(0);
        if (labels.size()!=30 || src.dataType()!=DataType.INT8 || dst.dataType()!=DataType.INT8
                || Math.abs(config.getJSONObject("sampling").getDouble("span_seconds")-Features.SPAN)>1e-6
                || !Arrays.equals(src.shape(),new int[]{1,48,172}) || !Arrays.equals(dst.shape(),new int[]{1,30})) {
            engine.close();
            throw new IOException("Unexpected sign model or label count");
        }
        scale=src.quantizationParams().getScale(); zero=src.quantizationParams().getZeroPoint();
        outScale=dst.quantizationParams().getScale(); outZero=dst.quantizationParams().getZeroPoint();
    }

    public Result predict(float[][] window, float[][] active) {
        input.clear();
        input.put(Features.encode(window,scale,zero)).rewind();
        output.clear();
        engine.run(input,output);
        float[] scores=new float[30];
        for (int i=0;i<30;i++) scores[i]=(output.get(i)-outZero)*outScale;
        return checks.check(active,scores);
    }

    public void close() { engine.close(); }
}
