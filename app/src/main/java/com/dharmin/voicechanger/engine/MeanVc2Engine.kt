package com.dharmin.voicechanger.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Kotlin port of the MeanVC2 ONNX streaming host loop.
 *
 * Reference: `tool/onnx_stream.py` in kiarina/MeanVC2-ONNX (itself a
 * line-by-line port of upstream `run_rt.py` VCRunner.process_chunk,
 * ASLP-lab/MeanVC2 commit 13acf84). The loop mirrors the upstream
 * implementation exactly:
 *
 * - 160 ms chunks (2560 samples @ 16 kHz), 400-sample fbank frames with a
 *   160-sample stride, frames scaled by 32768.
 * - ASR sliding window of 19 frames, stepping by 16, with a required
 *   cache of 8; ASR offset starts at 8 and steps by 4 per window.
 * - The BN output of each ASR call is prepended with the last BN row of
 *   the previous call, then linearly interpolated (align-corners) to
 *   17 rows and the first row dropped — 16 rows per chunk.
 * - DiT runs 2 ODE steps (t = 1 -> 0) per 12 output frames with a
 *   4-frame look-ahead (cond = 16 rows), 8 kv caches (k, v per block).
 * - Vocos decodes mel (after (mel + 1) / 2) with a 2-frame mel overlap
 *   and a 160-sample cross-fade against the previous chunk's tail.
 *
 * Assumptions made where the upstream host code is implicit:
 * - The ONNX asr graph's first output is BN [1, F, 256] with F = 4 for
 *   the int8 graph (the fp32 graph returns 1 frame per call). The code
 *   reads F from the returned tensor shape, so either works.
 * - KV-cache outputs 1..8 are (k, v) per DiT block in order, each
 *   [1, 2, cache_len, 64]; the cache length is read from the returned
 *   shape.
 * - The vocoder's returned [1, 1, T] tensor is flattened; the cross-fade
 *   keeps the last 160 samples as the next step's tail.
 * - A 20-second cap is applied to reference audio for the speaker
 *   encoder (upstream validates references of 3–20 s).
 *
 * This class is not thread-safe: call it from a single coroutine.
 */
class MeanVc2Engine(private val modelsDir: File) {

    companion object {
        const val SAMPLE_RATE = 16_000
        const val CHUNK_SAMPLES = 2560 // 160 ms at 16 kHz

        private const val BN_WINDOW = 19
        private const val BN_STRIDE = 16
        private const val REQUIRED_CACHE = 8
        private const val ASR_OFFSET_INIT = 8L
        private const val ASR_OFFSET_STEP = 4L
        private const val CHUNK_SIZE = 12 // DiT output frames per step
        private const val BLOCK_SIZE = 4 // look-ahead frames in cond
        private const val VOCODER_OVERLAP = 2
        private const val WAV_OVERLAP = 160
        private const val ODE_STEPS = 2
        private const val ORT_THREADS = 2
        // Trailing-silence trim (see trimTrailingSilence): below quiet
        // speech, above typical phone-mic room tone.
        private const val SILENCE_THRESHOLD = 0.01f // ~-40 dBFS
        private const val SILENCE_MARGIN_SAMPLES = 1600 // 100 ms kept past the last audible sample
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    private var fbankSession: OrtSession? = null
    private var asrSession: OrtSession? = null
    private var gtmSession: OrtSession? = null
    private var ditSession: OrtSession? = null
    private var vocosSession: OrtSession? = null

    // --- Streaming state (mirrors OnnxStreamingVC.reset()) ---

    private var samplesCache = FloatArray(0)
    private var frameCache: ArrayList<FloatArray>? = null
    private var encoderOutputCache: FloatArray? = null
    private var asrOffset = ASR_OFFSET_INIT
    private var attCache: FloatArray = FloatArray(6 * 4 * REQUIRED_CACHE * 128)
    private var attCacheShape = longArrayOf(6, 4, 8, 128)
    private var cnnCache: FloatArray = FloatArray(6 * 1 * 256 * 8)
    private var cnnCacheShape = longArrayOf(6, 1, 256, 8)
    private var kvCaches: Array<KvCache> = Array(8) { KvCache(0, FloatArray(0)) }
    private var vcOffset = 0L
    private var noiseCache: FloatArray? = null
    private var vocoderCache: FloatArray? = null
    private var lastWav: FloatArray? = null
    private var bnBuffer: ArrayList<FloatArray> = ArrayList()

    // --- Target voice state (set once per conversion target) ---

    private var spkEmbedding: FloatArray = FloatArray(256)
    private var kMem: FloatArray = FloatArray(32 * 256)
    private var vMem: FloatArray = FloatArray(32 * 256)

    // Fixed seed, as in upstream (np.random.default_rng(42)).
    private val rng = java.util.Random(42)

    private class KvCache(var len: Int, var data: FloatArray)

    /** Load the five ONNX sessions. Safe to call more than once. */
    fun load() {
        if (fbankSession != null) return
        fbankSession = newOrtSession(env, File(modelsDir, ModelFiles.FBANK.name), ORT_THREADS)
        asrSession = newOrtSession(env, File(modelsDir, ModelFiles.ASR_INT8.name), ORT_THREADS)
        gtmSession = newOrtSession(env, File(modelsDir, ModelFiles.GTM.name), ORT_THREADS)
        ditSession = newOrtSession(env, File(modelsDir, ModelFiles.DIT_INT8.name), ORT_THREADS)
        vocosSession = newOrtSession(env, File(modelsDir, ModelFiles.VOCOS_INT8.name), ORT_THREADS)
    }

    fun close() {
        fbankSession?.close()
        asrSession?.close()
        gtmSession?.close()
        ditSession?.close()
        vocosSession?.close()
        fbankSession = null
        asrSession = null
        gtmSession = null
        ditSession = null
        vocosSession = null
    }

    /** Reset all streaming state (keeps the target embedding + k/v mem). */
    fun reset() {
        samplesCache = FloatArray(0)
        frameCache = null
        encoderOutputCache = null
        asrOffset = ASR_OFFSET_INIT
        attCache = FloatArray(6 * 4 * REQUIRED_CACHE * 128)
        attCacheShape = longArrayOf(6, 4, 8, 128)
        cnnCache = FloatArray(6 * 1 * 256 * 8)
        cnnCacheShape = longArrayOf(6, 1, 256, 8)
        kvCaches = Array(8) { KvCache(0, FloatArray(0)) }
        vcOffset = 0L
        noiseCache = null
        vocoderCache = null
        lastWav = null
        bnBuffer = ArrayList()
    }

    /**
     * Set the target voice: run the GTM graph once on the 256-dim
     * speaker embedding to produce the DiT k/v memories. Upstream:
     * `k_mem, v_mem = gtm(spks)`.
     */
    fun setTarget(embedding: FloatArray) {
        require(embedding.size == 256) { "Speaker embedding must be 256 floats" }
        val gtm = requireNotNull(gtmSession) { "Engine not loaded" }
        val spkTensor = floatTensor(env, embedding, 1, 256)
        try {
            gtm.run(mapOf("spks" to spkTensor)).useOrt { result ->
                kMem = readFloats(result.get(0) as OnnxTensor)
                vMem = readFloats(result.get(1) as OnnxTensor)
            }
        } finally {
            spkTensor.close()
        }
        spkEmbedding = embedding.copyOf()
        reset()
    }

    /**
     * Convert a whole recording (16 kHz mono, [-1, 1]) in 160 ms chunks
     * and return the converted audio in the same format. [onProgress]
     * gets 0..1 as chunks are consumed.
     *
     * Trailing near-silence is trimmed first (see
     * [trimTrailingSilence]): the DiT is a generative model, so 1-2 s
     * of room tone at the end of a recording does not come out silent -
     * it comes out as an audible robotic hum. The flush itself only
     * emits ~140 ms (one 12-frame DiT step plus the held-back
     * 160-sample vocoder tail) and already matches the upstream
     * reference exactly, so a long robotic tail is the input's
     * trailing silence, not the flush.
     */
    fun convert(samples: FloatArray, onProgress: (Float) -> Unit = {}): FloatArray {
        reset()
        val input = trimTrailingSilence(samples)
        val parts = ArrayList<FloatArray>()
        var pos = 0
        while (pos < input.size) {
            val end = min(pos + CHUNK_SAMPLES, input.size)
            val chunk = input.copyOfRange(pos, end)
            pos = end
            val out = process(chunk)
            if (out.isNotEmpty()) parts.add(out)
            onProgress(pos.toFloat() / input.size)
        }
        val tail = flush()
        if (tail.isNotEmpty()) parts.add(tail)
        onProgress(1f)
        return concat(parts)
    }

    /**
     * Drop trailing samples below [SILENCE_THRESHOLD], keeping
     * [SILENCE_MARGIN_SAMPLES] past the last audible sample so a fading
     * word ending is never clipped. Returns the input unchanged when
     * there is no trailing silence to drop. A fully-silent recording
     * is cut to the first ~100 ms (it has no speech to convert).
     */
    private fun trimTrailingSilence(samples: FloatArray): FloatArray {
        var last = samples.size - 1
        while (last >= 0 && abs(samples[last]) < SILENCE_THRESHOLD) last--
        val keep = min(samples.size, last + 1 + SILENCE_MARGIN_SAMPLES)
        return if (keep < samples.size) samples.copyOfRange(0, keep) else samples
    }

    /**
     * Process one 160 ms chunk. Returns converted audio for the chunk
     * (empty when the pipeline is still warming up — the first chunk
     * yields nothing because the ASR window needs 19 frames).
     */
    fun process(samples: FloatArray): FloatArray {
        val bnNew = encodeChunk(samples) ?: return FloatArray(0)
        bnBuffer.addAll(bnNew)
        val need = CHUNK_SIZE + BLOCK_SIZE // 16
        val parts = ArrayList<FloatArray>()
        repeat(4) {
            if (bnBuffer.size < need) return@repeat
            val cond = ArrayList(bnBuffer.subList(0, need))
            repeat(CHUNK_SIZE) { bnBuffer.removeAt(0) }
            parts.add(decodeMel(vcStep(cond)))
        }
        return concat(parts)
    }

    /**
     * Drain the pipeline at end of file: the remaining BN rows are
     * padded by repeating the last row to fill a final cond, then the
     * vocoder's held-back 160-sample tail is appended. Upstream flush
     * drains the BN buffer with last-frame replication and appends the
     * held-back tail.
     */
    fun flush(): FloatArray {
        val parts = ArrayList<FloatArray>()
        while (bnBuffer.size >= CHUNK_SIZE) {
            val cond = paddedCond()
            repeat(min(CHUNK_SIZE, bnBuffer.size)) { bnBuffer.removeAt(0) }
            parts.add(decodeMel(vcStep(cond)))
        }
        if (bnBuffer.isNotEmpty()) {
            parts.add(decodeMel(vcStep(paddedCond())))
            bnBuffer.clear()
        }
        lastWav?.let { parts.add(it) }
        return concat(parts)
    }

    /** Cond of 16 rows: remaining BN rows, padded by repeating the last. */
    private fun paddedCond(): ArrayList<FloatArray> {
        val cond = ArrayList<FloatArray>(CHUNK_SIZE + BLOCK_SIZE)
        val last = bnBuffer.last()
        for (r in 0 until CHUNK_SIZE + BLOCK_SIZE) {
            cond.add(if (r < bnBuffer.size) bnBuffer[r] else last)
        }
        return cond
    }

    private fun concat(parts: List<FloatArray>): FloatArray {
        if (parts.isEmpty()) return FloatArray(0)
        var total = 0
        parts.forEach { total += it.size }
        val out = FloatArray(total)
        var pos = 0
        parts.forEach { part ->
            part.copyInto(out, pos)
            pos += part.size
        }
        return out
    }

    // --- ASR side: fbank + streaming encoder, returns 16 BN rows or null ---

    private fun encodeChunk(samples: FloatArray): ArrayList<FloatArray>? {
        val padded = if (samplesCache.isEmpty()) samples else samplesCache + samples
        if (padded.size < 400) {
            samplesCache = padded
            return null
        }
        val n = 1 + (padded.size - 400) / 160
        val frames = FloatArray(n * 400)
        for (i in 0 until n) {
            for (j in 0 until 400) {
                frames[i * 400 + j] = padded[160 * i + j] * 32768f
            }
        }
        val fbank = requireNotNull(fbankSession) { "Engine not loaded" }
        val fb = ArrayList<FloatArray>()
        val framesTensor = floatTensor(env, frames, n.toLong(), 400)
        try {
            fbank.run(mapOf("frames" to framesTensor)).useOrt { result ->
                val out = readFloats(result.get(0) as OnnxTensor)
                for (i in 0 until n) {
                    fb.add(out.copyOfRange(i * 80, (i + 1) * 80))
                }
            }
        } finally {
            framesTensor.close()
        }
        samplesCache = padded.copyOfRange(160 * n, padded.size)

        val allFrames = ArrayList<FloatArray>()
        frameCache?.let { allFrames.addAll(it) }
        allFrames.addAll(fb)

        if (asrOffset >= 4000) {
            asrOffset = max(REQUIRED_CACHE.toLong(), asrOffset - 4000)
        }

        val asr = requireNotNull(asrSession) { "Engine not loaded" }
        val bnRows = ArrayList<FloatArray>()
        var i = 0
        while (i + BN_WINDOW <= allFrames.size) {
            val window = FloatArray(BN_WINDOW * 80)
            for (r in 0 until BN_WINDOW) {
                allFrames[i + r].copyInto(window, r * 80)
            }
            val xsTensor = floatTensor(env, window, 1, BN_WINDOW.toLong(), 80)
            val offsetTensor = longScalarTensor(env, asrOffset)
            val requiredTensor = longScalarTensor(env, REQUIRED_CACHE.toLong())
            val attTensor = floatTensor(env, attCache, *attCacheShape)
            val cnnTensor = floatTensor(env, cnnCache, *cnnCacheShape)
            try {
                asr.run(
                    mapOf(
                        "xs" to xsTensor,
                        "offset" to offsetTensor,
                        "required_cache_size" to requiredTensor,
                        "att_cache" to attTensor,
                        "cnn_cache" to cnnTensor
                    )
                ).useOrt { result ->
                    val bnTensor = result.get(0) as OnnxTensor
                    val bnShape = tensorShape(bnTensor)
                    require(bnShape[0] == 1L) { "ASR batch must be 1" }
                    val bnFlat = readFloats(bnTensor)
                    val framesPerCall = bnShape[1].toInt()
                    for (f in 0 until framesPerCall) {
                        bnRows.add(bnFlat.copyOfRange(f * 256, (f + 1) * 256))
                    }
                    val newAtt = result.get(1) as OnnxTensor
                    attCacheShape = tensorShape(newAtt)
                    attCache = readFloats(newAtt)
                    val newCnn = result.get(2) as OnnxTensor
                    cnnCacheShape = tensorShape(newCnn)
                    cnnCache = readFloats(newCnn)
                }
            } finally {
                xsTensor.close()
                offsetTensor.close()
                requiredTensor.close()
                attTensor.close()
                cnnTensor.close()
            }
            asrOffset += ASR_OFFSET_STEP
            i += BN_STRIDE
        }
        frameCache = ArrayList(allFrames.subList(i, allFrames.size))

        if (bnRows.isEmpty()) return null
        val bn = ArrayList<FloatArray>()
        encoderOutputCache?.let { bn.add(it) }
        bn.addAll(bnRows)
        encoderOutputCache = bn.last()
        if (bn.size < 2) return null
        // Interpolate to 17 rows (align-corners), drop the first -> 16.
        val upsampled = interpLinearAlignCorners(bn, 17)
        return ArrayList(upsampled.subList(1, upsampled.size))
    }

    /** np.interp equivalent: linear interpolation, align-corners. */
    private fun interpLinearAlignCorners(
        x: List<FloatArray>,
        size: Int
    ): List<FloatArray> {
        val n = x.size
        if (n == 1) return List(size) { x[0].copyOf() }
        val out = ArrayList<FloatArray>(size)
        for (r in 0 until size) {
            val pos = r * (n - 1).toFloat() / (size - 1)
            val lo = min(floor(pos).toInt(), n - 2)
            val w = pos - lo
            val row = FloatArray(256) { c -> x[lo][c] * (1f - w) + x[lo + 1][c] * w }
            out.add(row)
        }
        return out
    }

    // --- DiT side: 2 ODE steps per 12 output frames ---

    /**
     * One DiT step: 16 cond rows -> mel [80, 12], bin-major
     * (mel[bin * 12 + frame]).
     */
    private fun vcStep(cond: List<FloatArray>): FloatArray {
        require(cond.size == CHUNK_SIZE + BLOCK_SIZE) { "cond must be 16 rows" }
        val dt = 1f / ODE_STEPS
        val x = FloatArray(16 * 80) { rng.nextGaussian().toFloat() }
        noiseCache?.let { cache ->
            cache.copyInto(x, 0, 0, BLOCK_SIZE * 80)
        }
        noiseCache = x.copyOfRange((16 - BLOCK_SIZE) * 80, 16 * 80)
        if (vcOffset >= 4000) {
            vcOffset = 0
            kvCaches = Array(8) { KvCache(0, FloatArray(0)) }
        }
        val condFlat = FloatArray(16 * 256)
        for (r in 0 until 16) {
            cond[r].copyInto(condFlat, r * 256)
        }

        val dit = requireNotNull(ditSession) { "Engine not loaded" }
        var currentX = x
        for (step in 0 until ODE_STEPS) {
            val tVal = 1f - step * dt
            val rVal = max(0f, tVal - dt)
            val inputs = HashMap<String, OnnxTensor>()
            try {
                inputs["x"] = floatTensor(env, currentX, 1, 16, 80)
                inputs["t"] = floatTensor(env, floatArrayOf(tVal), 1)
                inputs["r"] = floatTensor(env, floatArrayOf(rVal), 1)
                inputs["cond"] = floatTensor(env, condFlat, 1, 16, 256)
                inputs["spks"] = floatTensor(env, spkEmbedding, 1, 256)
                inputs["k_mem"] = floatTensor(env, kMem, 1, 32, 256)
                inputs["v_mem"] = floatTensor(env, vMem, 1, 32, 256)
                inputs["offset"] = longScalarTensor(env, vcOffset)
                for (j in 0 until 4) {
                    val k = kvCaches[2 * j]
                    val v = kvCaches[2 * j + 1]
                    inputs["k_cache$j"] = floatTensor(env, k.data, 1, 2, k.len.toLong(), 64)
                    inputs["v_cache$j"] = floatTensor(env, v.data, 1, 2, v.len.toLong(), 64)
                }
                dit.run(inputs).useOrt { result ->
                    val u = readFloats(result.get(0) as OnnxTensor)
                    for (idx in currentX.indices) {
                        currentX[idx] = currentX[idx] - dt * u[idx]
                    }
                    if (step == ODE_STEPS - 1) {
                        for (j in 0 until 8) {
                            val cacheTensor = result.get(1 + j) as OnnxTensor
                            val shape = tensorShape(cacheTensor)
                            kvCaches[j] = KvCache(shape[2].toInt(), readFloats(cacheTensor))
                        }
                    }
                }
            } finally {
                inputs.values.forEach { it.close() }
            }
        }
        vcOffset += CHUNK_SIZE
        // mel = x[:, :12, :].transpose(0, 2, 1) -> [1, 80, 12], bin-major.
        val mel = FloatArray(80 * CHUNK_SIZE)
        for (frame in 0 until CHUNK_SIZE) {
            for (bin in 0 until 80) {
                mel[bin * CHUNK_SIZE + frame] = currentX[frame * 80 + bin]
            }
        }
        return mel
    }

    // --- Vocos side: mel -> waveform with 160-sample cross-fade ---

    private val down = FloatArray(WAV_OVERLAP) { i -> 1f - i / (WAV_OVERLAP - 1).toFloat() }
    private val up = FloatArray(WAV_OVERLAP) { i -> i / (WAV_OVERLAP - 1).toFloat() }

    private fun decodeMel(mel: FloatArray): FloatArray {
        var melFrames = mel
        var totalFrames = CHUNK_SIZE
        if (vocoderCache != null) {
            val combined = FloatArray(80 * (VOCODER_OVERLAP + CHUNK_SIZE))
            for (bin in 0 until 80) {
                vocoderCache!!.copyInto(combined, bin * 14, bin * 2, bin * 2 + 2)
                mel.copyInto(combined, bin * 14 + 2, bin * 12, bin * 12 + 12)
            }
            melFrames = combined
            totalFrames = VOCODER_OVERLAP + CHUNK_SIZE
        }
        vocoderCache = FloatArray(80 * VOCODER_OVERLAP).also { cache ->
            for (bin in 0 until 80) {
                melFrames.copyInto(
                    cache, bin * 2,
                    bin * totalFrames + (totalFrames - VOCODER_OVERLAP),
                    bin * totalFrames + totalFrames
                )
            }
        }
        val scaled = FloatArray(melFrames.size) { (melFrames[it] + 1f) / 2f }
        val vocos = requireNotNull(vocosSession) { "Engine not loaded" }
        var wav = FloatArray(0)
        val melTensor = floatTensor(env, scaled, 1, 80, totalFrames.toLong())
        try {
            vocos.run(mapOf("mel" to melTensor)).useOrt { result ->
                wav = readFloats(result.get(0) as OnnxTensor)
            }
        } finally {
            melTensor.close()
        }
        val out: FloatArray
        if (lastWav != null) {
            val front = wav.copyOfRange(0, WAV_OVERLAP)
            val smooth = FloatArray(WAV_OVERLAP) { i ->
                lastWav!![i] * down[i] + front[i] * up[i]
            }
            val middle = wav.copyOfRange(WAV_OVERLAP, wav.size - WAV_OVERLAP)
            out = smooth + middle
        } else {
            out = wav.copyOfRange(0, wav.size - WAV_OVERLAP)
        }
        lastWav = wav.copyOfRange(wav.size - WAV_OVERLAP, wav.size)
        return out
    }
}
