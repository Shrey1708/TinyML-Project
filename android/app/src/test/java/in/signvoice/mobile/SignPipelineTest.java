package in.signvoice.mobile;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.Test;
import static org.junit.Assert.*;

public final class SignPipelineTest {
    private static final List<String> LABELS = List.of(
            "Hello", "How are you", "Alright", "Good Morning", "Good afternoon",
            "Good evening", "Good night", "Thank you", "Pleased", "Sunday",
            "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday", "Today", "Tomorrow", "Yesterday", "Week",
            "Month", "Year", "Hour", "Minute", "Second",
            "Morning", "Afternoon", "Evening", "Night", "Time"
    );

    private static float[][] stroke(double[] ys) {
        float[][] frames = new float[ys.length][147];
        for (int i = 0; i < ys.length; i++) {
            frames[i][11] = 1.6f;
            frames[i][13] = (float) ys[i];
            frames[i][144] = 1f;
            frames[i][146] = 1f;
        }
        return frames;
    }

    private static float[][] reverse(float[][] frames) {
        float[][] out = new float[frames.length][];
        for (int i = 0; i < frames.length; i++) {
            out[i] = frames[frames.length - 1 - i].clone();
        }
        return out;
    }

    private static float[][] concat(float[][]... parts) {
        int total = 0;
        for (float[][] part : parts) total += part.length;
        float[][] out = new float[total][];
        int offset = 0;
        for (float[][] part : parts) {
            System.arraycopy(part, 0, out, offset, part.length);
            offset += part.length;
        }
        return out;
    }

    @Test
    public void oppositeTimeOfDayStrokes() {
        float[][] rising = stroke(new double[]{
                .82, .67, .55, .45, .36, .25, .03, -.25, -.40, -.32, .20, .66
        });
        assertEquals("Morning", Checks.motion(rising));
        assertEquals("Night", Checks.motion(reverse(rising)));
        assertNull(Checks.motion(Arrays.copyOf(rising, 4)));

        for (float[] frame : rising) frame[146] = 0f;
        assertNull(Checks.motion(rising));
    }

    @Test
    public void eveningRequiresSidewaysSweepAndStability() {
        double[] base = {.80, .60, .40, .30, .20, .10, .20, .35, .42, .50, .62, .74};
        double[] restYs = {1.6, 1.6, 1.6, 1.6, 1.6};
        double[][] cases = {{.5, .92, 1}, {.05, .92, 0}, {.5, .40, 0}};

        for (double[] tc : cases) {
            float[][] gesture = stroke(base);
            for (int i = 0; i < gesture.length; i++) {
                gesture[i][12] = (float) (-tc[0] * i / (gesture.length - 1));
            }
            double score = tc[1];
            SignStream stream = new SignStream((window, active) ->
                    new SignStream.Result("Evening", active[active.length - 1][13] < .85f ? score : .40));
            List<String> words = new ArrayList<>();
            float[][] clip = concat(stroke(restYs), gesture, stroke(restYs));
            double step = Features.SPAN / 47.0;
            for (int i = 0; i < clip.length; i++) {
                var event = stream.update(i * step, clip[i]);
                if (event != null) words.add(event.label());
            }
            if (tc[2] == 1) {
                assertEquals(List.of("Evening"), words);
            } else {
                assertTrue(words.isEmpty());
            }
        }
    }

    @Test
    public void leftHandedGestureNormalizesToRightSlot() {
        float[][] raw = new float[6][147];
        for (float[] f : raw) {
            f[144] = 1f;
            f[145] = 1f;
            f[10] = -0.4f;
            f[11] = 0.2f; // Left wrist raised.
            f[12] = 0.5f;
            f[13] = 1.5f; // Right wrist at rest.
            f[14] = -0.4f;
            f[15] = 0.2f;
            f[102] = 0.7f;
        }
        float[][] mirrored = SignStream.normalize(raw);
        assertEquals(0f, mirrored[0][145], 1e-6f);
        assertEquals(1f, mirrored[0][146], 1e-6f);
        assertEquals(0.4f, mirrored[0][12], 1e-6f);
        assertEquals(0.2f, mirrored[0][13], 1e-6f);
        assertEquals(0.4f, mirrored[0][58], 1e-6f);
        assertEquals(0.7f, mirrored[0][123], 1e-6f);
    }

    @Test
    public void steadyHoldSpeaksOnceBeforeRelease() {
        double[] restYs = {1.6, 1.6, 1.6, 1.6};
        double[] holdYs = new double[30];
        Arrays.fill(holdYs, 0.2);
        float[][] rest = stroke(restYs);
        float[][] hold = stroke(holdYs);
        for (float[] f : hold) {
            f[12] = 0.35f;
            f[58] = 0.35f;
            f[59] = 0.2f;
        }

        SignStream stream = new SignStream((window, active) -> new SignStream.Result("Hello", 0.95));
        float[][] sequence = concat(rest, hold, rest);
        List<String> spoken = new ArrayList<>();
        double step = Features.SPAN / 47.0;
        for (int i = 0; i < sequence.length; i++) {
            var event = stream.update(i * step, sequence[i]);
            if (event != null) spoken.add(event.label());
        }
        assertEquals(List.of("Hello"), spoken);
        assertEquals("Ready to sign", stream.status);
    }

    @Test
    public void checksOverrideConflictingMorningNightAndMissingSaturday() {
        Checks checks = new Checks(LABELS, new double[14], -20.0);
        float[] scores = new float[LABELS.size()];
        scores[LABELS.indexOf("Saturday")] = 0.90f;
        float[][] noHands = stroke(new double[]{0.2, 0.2, 0.2, 0.2});
        for (float[] f : noHands) f[146] = 0f;
        assertEquals(0.0, checks.check(noHands, scores).score(), 1e-6);

        float[][] rising = stroke(new double[]{
                .82, .67, .55, .45, .36, .25, .03, -.25, -.40, -.32, .20, .90
        });
        Arrays.fill(scores, 0f);
        scores[LABELS.indexOf("Night")] = 0.70f;
        scores[LABELS.indexOf("Morning")] = 0.20f;
        var res = checks.check(rising, scores);
        assertEquals("Morning", res.label());
        assertEquals(0.81, res.score(), 1e-6);
    }

    @Test
    public void featureEncodingProducesExpectedShape() {
        float[][] raw = new float[Features.N][147];
        for (int i = 0; i < Features.N; i++) {
            raw[i][144] = 1f;
            raw[i][11] = 1.5f;
            raw[i][13] = i > 8 && i < 36 ? 0.2f : 1.5f;
        }
        byte[] encoded = Features.encode(raw, 0.0336771086f, -3);
        assertEquals(Features.N * Features.WIDTH, encoded.length);
    }
}
