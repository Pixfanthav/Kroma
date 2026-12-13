package dev.kroma.open

import java.io.File

/**
 * Z-Image Turbo (Tongyi-MAI, Apache 2.0) on the engine: zimage_bundle/ holds engine/ (kconv's 34 blocks with zimg.txt and moss_aux),
 * kte/ (Qwen3-4B on the DSP, the output of its layer 34 without the final norm: the same encoder as FLUX.2 Klein 4B's) and vae/
 * (FLUX.1's 16-channel decoder, xvae.w / xvae.prm, run by the SDXL VAE path).
 *
 * The blocks run in three ranges ([Engine.K2.stepRange]): the context refiner (blocks 0-1, no modulation) once per prompt on the text,
 * then every step the noise refiner (2-3) on the picture's 4096 tokens and the 30 main layers (4-33) on [text | picture]. Everything
 * between them (embeddings, the time, the modulations, the last layer) is here on the CPU. 1024 x 1024 only, 8 steps, no CFG.
 */
class ZImageGen(private val dir: File, private val log: (String) -> Unit = {}) : AutoCloseable {
    companion object {
        const val D = 3840; const val C = 16; const val GH = 64; const val GW = 64; const val N = GH * GW
        /** the release's shift: sigma = 3 t / (1 + 2 t) on t from 1 down to 0 */
        const val SHIFT = 3.0
        /** closed on every chip until its files can be downloaded (no Z-Image set is published yet).
         *  When it opens: it was checked on 8 Gen 2 and 8 Elite Gen 5 only; 8s Gen 4 (SM8735) sits in GEN2 for its files
         *  but has no fp16 HMX and Z-Image has not been run on the int8-only path, so keep it closed there */
        const val OPEN = false
        fun chipOk(c: Chip?) = OPEN && ((c == Chip.GEN2 && c.soc != "SM8735") || c == Chip.ELITE5)
        fun present(root: File) = File(root, "zimage_bundle/engine/zimg.txt").isFile && File(root, "zimage_bundle/kte/kte_l0.w").isFile &&
            File(root, "zimage_bundle/vae/xvae.w").isFile
        /** the chat template without thinking, as the release's pipeline gives the prompt to its encoder */
        fun promptIds(tok: QwenTok, prompt: String): IntArray {
            val r = ArrayList<Int>()
            fun add(s: String) { tok.encode(s).forEach { r.add(it.toInt()) } }
            r.add(151644); add("user\n$prompt"); r.add(151645); add("\n"); r.add(151644); add("assistant\n")
            return r.toIntArray()
        }
        fun sigmas(steps: Int) = DoubleArray(steps + 1) { i -> val t = 1.0 - i.toDouble() / steps; if (i == steps) 0.0 else SHIFT * t / (1 + (SHIFT - 1) * t) }
        /** FLUX.1's latent to RGB (ComfyUI's factors), for the live preview only */
        private val RGBF = floatArrayOf(
            -0.0346f, 0.0244f, 0.0681f, 0.0034f, 0.0210f, 0.0687f, 0.0275f, -0.0668f, -0.0433f, -0.0174f, 0.0160f, 0.0617f,
            0.0859f, 0.0721f, 0.0329f, 0.0004f, 0.0383f, 0.0115f, 0.0405f, 0.0861f, 0.0915f, -0.0236f, -0.0185f, -0.0259f,
            -0.0245f, 0.0250f, 0.1180f, 0.1008f, 0.0755f, -0.0421f, -0.0515f, 0.0201f, 0.0011f, 0.0428f, -0.0012f, -0.0036f,
            0.0817f, 0.0765f, 0.0749f, -0.1264f, -0.0522f, -0.1103f, -0.0280f, -0.0881f, -0.0499f, -0.1262f, -0.0982f, -0.0778f)
        /** the preview from a denoised estimate [16 x 128 x 128] */
        fun preview(x0: FloatArray): android.graphics.Bitmap {
            val n = 128 * 128; val px = IntArray(n)
            fun u(f: Float) = ((f + 1f) * 127.5f).toInt().coerceIn(0, 255)
            for (i in 0 until n) { var r = -0.0329f; var g = -0.0718f; var b = -0.0851f
                for (c in 0 until C) { val v = x0[c * n + i]; r += v * RGBF[c * 3]; g += v * RGBF[c * 3 + 1]; b += v * RGBF[c * 3 + 2] }
                px[i] = (0xFF shl 24) or (u(r) shl 16) or (u(g) shl 8) or u(b) }
            return android.graphics.Bitmap.createScaledBitmap(android.graphics.Bitmap.createBitmap(px, 128, 128, android.graphics.Bitmap.Config.ARGB_8888), 1024, 1024, true)
        }
        /** the latent [16 x 128 x 128] through FLUX.1's VAE on the DSP: 1024 x 1024 */
        fun decode(lat: FloatArray, vae: File): android.graphics.Bitmap {
            val z = FloatArray(lat.size) { lat[it] / 0.3611f + 0.1159f }; val rgb = FloatArray(3 * 1024 * 1024)
            val err = Engine.xlVae(vae.absolutePath, z, 128, 128, rgb); require(err == 0) { "the VAE stopped (${Engine.why(err)})" }
            val n = 1024 * 1024; val px = IntArray(n)
            fun c8(v: Float) = Math.round((v.coerceIn(-1f, 1f) + 1f) * 127.5f)
            for (i in 0 until n) px[i] = (0xFF shl 24) or (c8(rgb[i]) shl 16) or (c8(rgb[n + i]) shl 8) or c8(rgb[2 * n + i])
            return android.graphics.Bitmap.createBitmap(px, 1024, 1024, android.graphics.Bitmap.Config.ARGB_8888)
        }
    }
    private val aux = Engine.mossAux(File(dir, "moss_aux.f16")) ?: error("moss_aux.f16 missing in $dir")
    private val shapes = HashMap<String, Pair<IntArray, Long>>()
    init {
        val js = org.json.JSONObject(File(dir, "moss_aux.json").readText()).getJSONObject("tensors")
        for (k in js.keys()) { val e = js.getJSONObject(k); val sh = e.getJSONArray("shape"); shapes[k] = IntArray(sh.length()) { sh.getInt(it) } to e.getLong("offset") }
    }
    private fun vec(name: String): FloatArray {
        val (sh, off) = shapes[name] ?: error("no $name"); val n = sh.fold(1) { a, b -> a * b }
        return java.io.RandomAccessFile(File(dir, "moss_aux.f16"), "r").use { f -> val b = ByteArray(n * 2); f.seek(off); f.readFully(b)
            val bb = java.nio.ByteBuffer.wrap(b).order(java.nio.ByteOrder.LITTLE_ENDIAN); FloatArray(n) { android.util.Half.toFloat(bb.getShort(it * 2)) } }
    }
    private fun lin(name: String, x: FloatArray, m: Int): FloatArray {
        val (sh, off) = shapes["$name.weight"] ?: error("no $name.weight")
        return aux.linear(off, shapes["$name.bias"]?.second ?: -1L, sh[0], sh[1], x, m)
    }
    private fun silu(x: FloatArray) = FloatArray(x.size) { val v = x[it]; (v / (1.0 + Math.exp(-v.toDouble()))).toFloat() }

    /** the encoder's layer-34 output [T x 2560] for [ids] */
    fun encode(kte: File, ids: IntArray): FloatArray =
        (Engine.openKte(kte) ?: error("the text encoder could not open $kte")).use { it.encode(File(kte, "embed.f16"), ids, 1, 2560) }

    /** RoPE cos / sin [rows x 64] for 3-axis positions (axes of 32, 48, 48 dims at theta 256: 16, 24, 24 bands); rows past [pos] none */
    private fun rope(pos: List<IntArray>, rows: Int): Pair<java.nio.ByteBuffer, java.nio.ByteBuffer> {
        val om = DoubleArray(64); var o = 0
        for (d in intArrayOf(32, 48, 48)) { for (j in 0 until d / 2) om[o + j] = Math.pow(256.0, -2.0 * j / d); o += d / 2 }
        val cb = buf(rows.toLong() * 64 * 4); val sb = buf(rows.toLong() * 64 * 4); val c = cb.asFloatBuffer(); val s = sb.asFloatBuffer()
        for (r in 0 until rows) { val p = pos.getOrNull(r)
            for (k in 0 until 64) { if (p == null) { c.put(1f); s.put(0f); continue }
                val a = (if (k < 16) p[0] else if (k < 40) p[1] else p[2]) * om[k]; c.put(Math.cos(a).toFloat()); s.put(Math.sin(a).toFloat()) } }
        return cb to sb
    }

    private var eng: Engine.K2? = null; private val bufs = ArrayList<java.nio.ByteBuffer>()
    private fun buf(bytes: Long) = Engine.direct(bytes).also { bufs.add(it) }

    /** [hidden] [T x 2560] -> the denoised latent [16 x 128 x 128]; [onStep] (step, blocks done of 32) */
    fun generate(hidden: FloatArray, T: Int, seed: Long, steps: Int, stop: () -> Boolean, onPreview: (FloatArray) -> Unit, onStep: (Int, Int) -> Unit): FloatArray {
        // the text: RMSNorm, then 2560 -> 3840, padded to 32 rows with the pad token
        val tc = (T + 31) / 32 * 32
        val nw = vec("cap_embedder.0.weight"); val xn = FloatArray(T * 2560)
        for (r in 0 until T) { var q = 0.0; for (c in 0 until 2560) { val v = hidden[r * 2560 + c]; q += v * v }
            val k = (1.0 / Math.sqrt(q / 2560 + 1e-5)).toFloat(); for (c in 0 until 2560) xn[r * 2560 + c] = hidden[r * 2560 + c] * k * nw[c] }
        val cap = FloatArray(tc * D); System.arraycopy(lin("cap_embedder.1", xn, T), 0, cap, 0, T * D)
        val padT = vec("cap_pad_token"); for (r in T until tc) System.arraycopy(padT, 0, cap, r * D, D)
        val Lc = MossGen.rows(tc); val L = MossGen.rows(tc + N)
        eng = Engine.openK2(dir, maxOf(L, Lc), log = log) ?: error("the engine could not open $dir")
        val seqB = buf(maxOf(L, Lc).toLong() * D * 4); val tvN = buf(2L * 4 * D * 4); val tvL = buf(30L * 4 * D * 4)
        // positions (t, y, x): the text 1.., the picture at the text's end + 1 with its rows and columns
        val capPos = List(tc) { intArrayOf(it + 1, 0, 0) }; val imgPos = List(N) { intArrayOf(tc + 1, it / GW, it % GW) }
        val (cosC, sinC) = rope(capPos, Lc); val (cosI, sinI) = rope(imgPos, N); val (cosF, sinF) = rope(capPos + imgPos, L)
        // the context refiner, once
        var t0 = System.currentTimeMillis()
        run { val s = seqB.asFloatBuffer(); s.put(cap); while (s.position() < Lc * D) s.put(0f); s.rewind()
            eng!!.stepRange(s, null, cosC.asFloatBuffer(), sinC.asFloatBuffer(), 0, 2, Lc, tc, Lc); s.get(cap, 0, tc * D) }
        log("  context refiner: $T tokens ($tc rows) · ${System.currentTimeMillis() - t0} ms")
        val sig = sigmas(steps); val rng = java.util.Random(seed)
        val lat = FloatArray(C * 128 * 128) { rng.nextGaussian().toFloat() }; var x0 = lat
        for (i in 0 until steps) {
            if (stop()) break
            t0 = System.currentTimeMillis()
            // the time: (1 - sigma) * 1000, 256 dims (cos | sin), then the MLP
            val tt = (1.0 - sig[i]) * 1000.0; val e = FloatArray(256)
            for (k in 0 until 128) { val ph = tt * Math.exp(-Math.log(10000.0) * k / 128); e[k] = Math.cos(ph).toFloat(); e[128 + k] = Math.sin(ph).toFloat() }
            val temb = lin("t_embedder.mlp.2", silu(lin("t_embedder.mlp.0", e, 1)), 1)
            // each block's modulation straight from the time (no activation): scale_msa, gate_msa, scale_mlp, gate_mlp
            run { val b = tvN.asFloatBuffer(); for (k in 0 until 2) b.put(lin("noise_refiner.$k.adaLN_modulation.0", temb, 1))
                  val c = tvL.asFloatBuffer(); for (k in 0 until 30) c.put(lin("layers.$k.adaLN_modulation.0", temb, 1)) }
            // the picture's 2 x 2 patches: feature (py * 2 + px) * 16 + c
            val tok = FloatArray(N * 64)
            for (c in 0 until C) for (y in 0 until 128) for (x in 0 until 128) tok[((y / 2) * GW + x / 2) * 64 + ((y % 2) * 2 + x % 2) * C + c] = lat[(c * 128 + y) * 128 + x]
            val img = lin("x_embedder", tok, N)
            val seq = seqB.asFloatBuffer(); var tEng = 0L
            // the noise refiner on the picture alone
            seq.put(img); seq.rewind(); var e0 = System.currentTimeMillis()
            Engine.withProgress({ eng!!.progress() }, 32, { b -> onStep(i, b) }) { eng!!.stepRange(seq, tvN.asFloatBuffer(), cosI.asFloatBuffer(), sinI.asFloatBuffer(), 2, 4, N, 0, 0) }
            seq.get(img); seq.rewind(); tEng += System.currentTimeMillis() - e0
            // the main layers on [text | picture | spare rows (masked)]
            seq.put(cap, 0, tc * D); seq.put(img); while (seq.position() < L * D) seq.put(0f); seq.rewind(); e0 = System.currentTimeMillis()
            Engine.withProgress({ eng!!.progress() }, 32, { b -> onStep(i, b) }) { eng!!.stepRange(seq, tvL.asFloatBuffer(), cosF.asFloatBuffer(), sinF.asFloatBuffer(), 4, 34, L, tc + N, L) }
            tEng += System.currentTimeMillis() - e0
            val out = FloatArray(N * D); seq.position(tc * D); seq.get(out); seq.rewind()
            // the last layer: LayerNorm without affine, times 1 + scale, then 3840 -> 64
            val sc = lin("final_layer.adaLN_modulation.1", silu(temb), 1)
            java.util.stream.IntStream.range(0, N).parallel().forEach { r -> var m = 0.0; var q = 0.0; for (c in 0 until D) { val v = out[r * D + c].toDouble(); m += v; q += v * v }; m /= D; q = q / D - m * m
                val k = (1.0 / Math.sqrt(q + 1e-6)).toFloat(); val mf = m.toFloat(); for (c in 0 until D) out[r * D + c] = (out[r * D + c] - mf) * k * (1f + sc[c]) }
            val o = lin("final_layer.linear", out, N)
            // velocity = -output, unpatchified; Euler on sigma
            val dt = (sig[i + 1] - sig[i]).toFloat(); val s = sig[i].toFloat(); val den = FloatArray(lat.size); var bad = 0
            for (c in 0 until C) for (y in 0 until 128) for (x in 0 until 128) {
                val v = -o[((y / 2) * GW + x / 2) * 64 + ((y % 2) * 2 + x % 2) * C + c]; if (!v.isFinite()) bad++
                val j = (c * 128 + y) * 128 + x; den[j] = lat[j] - s * v; lat[j] += dt * v }
            onStep(i, 32)
            x0 = if (i + 1 < steps) den else lat
            if (i + 1 < steps) onPreview(den)
            log("  step ${i + 1}: ${(System.currentTimeMillis() - t0) / 1000.0}s, blocks ${tEng / 1000.0}s" + (if (bad > 0) " · NaN/inf $bad" else "") + Logs.stats(lat))
        }
        return x0
    }

    override fun close() { eng?.close(); eng = null; bufs.forEach { Engine.freeDirect(it) }; bufs.clear(); aux.close() }
}
