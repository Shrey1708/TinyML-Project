package in.signvoice.mobile;

import java.io.*;

public final class Verify {
    public static void main(String[] args) throws IOException {
        var input = new DataInputStream(new BufferedInputStream(System.in));
        var output = new BufferedOutputStream(System.out);
        float[][] x = new float[Features.N][147];
        while (true) {
            try { x[0][0] = input.readFloat(); } catch (EOFException done) { break; }
            for (int i=0; i<x.length; i++)
                for (int j=i==0 ? 1 : 0; j<147; j++) x[i][j] = input.readFloat();
            output.write(Features.encode(x,Float.parseFloat(args[0]),Integer.parseInt(args[1])));
        }
        output.flush();
    }
}
