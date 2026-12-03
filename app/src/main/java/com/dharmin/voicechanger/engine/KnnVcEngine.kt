package com.dharmin.voicechanger.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Kotlin port of the kNN-VC pipeline (bshall/knn-vc, verified by the
 * Dec 3, 2026 PC listening test: Dharmin's Gujarati converted to the
 * female voice, median F0 106 -> 182 Hz, energy contour r = 0.899, and
 * Dharmin judged it good).
 *
 * The pipeline, faithful to upstream `matcher.py` and to the test's
 * `convert.py`:
 * - 16 kHz mono in/out. WavLM-Large layer-6 features at 50 Hz, from the
 *   `wavlm_layer6_q8.onnx` graph (input `input_values` [1, N], output
 *   `hidden_states` [1, T, 1024]).
 * - Reference: the [FeatureBank] of the target voice (built once per
 *   reference clip by [VoiceReferences], cached on disk).
 * - kNN per source frame: cosine distance, k=4, mean of the RAW matched
 *   reference vectors (upstream — NOT L2, which the voiceclonnx adapter
 *   uses instead and which the prematched vocoder was not trained with).
 * - Vocode with the repaired HiFi-GAN (`hifigan_knnvc_q8_fixed320.onnx`,
 *   input `features` [1, 1024, T], output `waveform` [1, 1, T*320]).
 * - Level the output to -18 dBFS RMS with a 0.99 peak cap (the test
 *   approximates upstream's -16 LUFS normalisation this way).
 *
 * This replaces MeanVC2, whose content path is an English/Chinese ASR
 * encoder — Gujarati words forced through it came out robotic. kNN-VC
 * has no recogniser in it at all: it matches sounds directly, so
 * Gujarati passes through.
 *
 * File-based conversion (not streaming) is all Step 1 needs: record ->
 * convert -> play/share.
 *
 * The vocoder geometry is verified at load time: 100 zero frames must
 * vocode to exactly 32,000 samples (320x). The stock voiceclonnx export
 * is 256x (25,600) and would make output 1.25x fast and chipmunk-pitched;
 * [VocoderPatch] repairs it at download time, and this check makes sure
 * the repair actually took.
 *
 * ORT sessions are not thread-safe, so every session call runs under
 * one lock — reference-bank building and conversion serialise on it.
 * This class is otherwise called from a single coroutine, as before.
 */
class KnnVcEngine(private val modelsDir: File) {

    companion object {
        const val SAMPLE_RATE = 16_000
        const val FEATURE_DIM = 1024
        const val K_NEIGHBOURS = 4 // upstream kNN k
        const val ORT_THREADS = 2

        // Trailing-silence trim (see trimTrailingSilence): below quiet
        // speech, above typical phone-mic room tone.
        private const val SILENCE_THRESHOLD = 0.01f // ~-40 dBFS
        private const val SILENCE_MARGIN_SAMPLES = 1600 // 100 ms kept past the last audible sample

        // Reference trim (see trimReferenceSilence): 20 ms frames,
        // -40 dBFS, 100 ms margin — the energy approximation of
        // torchaudio Vad (trigger level 7) used by upstream
        // get_matching_set().
        private const val REFERENCE_TRIM_THRESHOLD_DB = -40.0
        private const val REFERENCE_TRIM_FRAME_MS = 20
        private const val REFERENCE_TRIM_MARGIN_MS = 100

        private const val TARGET_RMS_DBFS = -18.0
        private const val PEAK_CAP = 0.99f

        // WavLM's convolutional front end spans 400 samples: frames =
        // floor((N - 400) / 320) + 1. Verified: 16,000 samples -> 49
        // frames; 347,736 -> 1,086; 530,880 -> 1,658.
        private const val WAVLM_FRONT_END_SPAN = 400
        private const val WAVLM_HOP = 320
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val lock = Any()

    private var wavlmSession: OrtSession? = null
    private var hifiganSession: OrtSession? = null

    /** Load both ONNX sessions (idempotent) and verify their geometry. */
    fun load() {
        synchronized(lock) { ensureLoadedLocked() }
    }

    fun close() {
        synchronized(lock) {
            wavlmSession?.close()
            hifiganSession?.close()
            wavlmSession = null
            hifiganSession = null
        }
    }

    private fun ensureLoadedLocked() {
        if (wavlmSession != null) return
        wavlmSession = newOrtSession(env, File(modelsDir, ModelFiles.WAVLM_Q8.name), ORT_THREADS)
        hifiganSession = newOrtSession(
            env, File(modelsDir, ModelFiles.HIFIGAN_FIXED.name), ORT_THREADS
        )
        verifyGeometryLocked()
    }

    /**
     * Geometry self-check, run once per load: the repaired vocoder must
     * turn 100 frames into exactly 32,000 samples (320x), and WavLM must
     * turn 16,000 samples into exactly 49 frames. Throws when a model
     * file is not the one this engine was written for — a bad vocoder
     * patch or a swapped model can never silently reach a conversion.
     */
    private fun verifyGeometryLocked() {
        val hifigan = requireNotNull(hifiganSession) { "Engine not loaded" }
        val zeros = floatTensor(env, FloatArray(FEATURE_DIM * 100), 1, FEATURE_DIM.toLong(), 100)
        try {
            hifigan.run(mapOf("features" to zeros)).useOrt { result ->
                val shape = tensorShape(result.get(0) as OnnxTensor)
                require(shape.size == 3 && shape[2] == 32_000L) {
                    "HiFi-GAN geometry wrong: 100 frames -> ${shape.getOrNull(2)} " +
                        "samples, expected 32000 — is the 320x vocoder repair applied?"
                }
            }
        } finally {
            zeros.close()
        }
        val wavlm = requireNotNull(wavlmSession) { "Engine not loaded" }
        val wavZeros = floatTensor(env, FloatArray(SAMPLE_RATE), 1, SAMPLE_RATE.toLong())
        // Expected frames for 16,000 samples from the front-end span.
        val expectedFrames =
            (SAMPLE_RATE - WAVLM_FRONT_END_SPAN) / WAVLM_HOP + 1 // 49
        try {
            wavlm.run(mapOf("input_values" to wavZeros)).useOrt { result ->
                val shape = tensorShape(result.get(0) as OnnxTensor)
                require(shape.size == 3 && shape[1] == expectedFrames.toLong()) {
                    "WavLM geometry wrong: 16000 samples -> ${shape.getOrNull(1)} " +
                        "frames, expected $expectedFrames"
                }
            }
        } finally {
            wavZeros.close()
        }
    }

    /**
     * WavLM layer-6 features for [samples] (16 kHz mono, [-1, 1]):
     * one row of 1024 floats per 20 ms frame. A single whole-file call,
     * exactly as the verified PC test ran it.
     */
    fun extractFeatures(samples: FloatArray): Array<FloatArray> {
        synchronized(lock) {
            ensureLoadedLocked()
            return extractFeaturesLocked(samples)
        }
    }

    private fun extractFeaturesLocked(samples: FloatArray): Array<FloatArray> {
        val wavlm = requireNotNull(wavlmSession) { "Engine not loaded" }
        val input = floatTensor(env, samples, 1, samples.size.toLong())
        try {
            wavlm.run(mapOf("input_values" to input)).useOrt { result ->
                val tensor = result.get(0) as OnnxTensor
                val shape = tensorShape(tensor)
                require(shape.size == 3 && shape[0] == 1L && shape[2] == FEATURE_DIM.toLong()) {
                    "WavLM output shape unexpected: ${shape.joinToString()}"
                }
                val frames = shape[1].toInt()
                val flat = readFloats(tensor)
                return Array(frames) { f ->
                    flat.copyOfRange(f * FEATURE_DIM, (f + 1) * FEATURE_DIM)
                }
            }
        } finally {
            input.close()
        }
    }

    /**
     * Convert a whole recording (16 kHz mono, [-1, 1]) into [bank]'s
     * voice and return the converted audio in the same format.
     * [onProgress] gets 0..1 as the stages run.
     *
     * Trailing near-silence is trimmed first (see
     * [trimTrailingSilence]): with MeanVC2's generative DiT a silent
     * tail hallucinated into a robotic hum, and the trim fixed that.
     * kNN-VC has no generative step — silence matches to the quietest
     * reference frames and vocodes to near-silence — but the trim is
     * still worth keeping: it stops a long room-tone tail being
     * matched and vocoded into low-level noise, and it skips the work.
     * It only ever removes samples below -40 dBFS, keeping a 100 ms
     * margin past the last audible sample, so speech is never clipped.
     */
    fun convert(
        samples: FloatArray,
        bank: FeatureBank,
        onProgress: (Float) -> Unit = {}
    ): FloatArray {
        synchronized(lock) {
            ensureLoadedLocked()
            require(bank.dim == FEATURE_DIM) {
                "Feature bank dim must be $FEATURE_DIM, got ${bank.dim}"
            }
            val input = trimTrailingSilence(samples)
            onProgress(0.05f)
            val srcFeats = extractFeaturesLocked(input)
            require(srcFeats.isNotEmpty()) {
                "Recording too short to convert"
            }
            onProgress(0.35f)
            val matched = knnMatch(srcFeats, bank) { frac ->
                onProgress(0.35f + 0.40f * frac)
            }
            onProgress(0.75f)
            val wav = vocodeLocked(matched)
            onProgress(0.9f)
            val levelled = levelToTargetRms(wav)
            onProgress(1f)
            return levelled
        }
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
     * Reference trim, ported from the PC test's `trim_silence` (the
     * energy approximation of torchaudio Vad used by upstream
     * get_matching_set): keep the span between the first and last
     * 20 ms frames above -40 dBFS, plus a 100 ms margin each end.
     * Silence at the ends of a reference clip would otherwise enter
     * the bank as frames that silent source frames match to.
     */
    internal fun trimReferenceSilence(samples: FloatArray): FloatArray {
        val frame = SAMPLE_RATE * REFERENCE_TRIM_FRAME_MS / 1000
        val frameCount = samples.size / frame
        if (frameCount == 0) return samples
        var first = -1
        var last = -1
        for (i in 0 until frameCount) {
            var sumSq = 0.0
            for (j in 0 until frame) {
                val v = samples[i * frame + j].toDouble()
                sumSq += v * v
            }
            val rms = sqrt(sumSq / frame + 1e-12)
            val db = 20.0 * log10(rms + 1e-12)
            if (db > REFERENCE_TRIM_THRESHOLD_DB) {
                if (first < 0) first = i
                last = i
            }
        }
        if (first < 0) return samples
        val margin = REFERENCE_TRIM_MARGIN_MS / REFERENCE_TRIM_FRAME_MS
        val start = max(0, first - margin) * frame
        val end = min(frameCount, last + 1 + margin) * frame
        return samples.copyOfRange(start, end)
    }

    /**
     * Upstream kNN matching (`matcher.py` fast_cosine_dist + topk mean):
     * L2-normalise every source and reference frame, take the k=4
     * reference frames with the highest cosine similarity to each source
     * frame, and average the RAW reference vectors at those indices.
     * Runs in blocks of 128 source frames so [onBlock] can report
     * progress; the whole similarity matrix is never materialised
     * (a 60 s source against a 120 s bank would be ~72 MB of floats).
     */
    private fun knnMatch(
        src: Array<FloatArray>,
        bank: FeatureBank,
        onBlock: (Float) -> Unit
    ): Array<FloatArray> {
        val refCount = bank.frames
        val dim = FEATURE_DIM
        require(refCount >= K_NEIGHBOURS) {
            "Reference bank too small: $refCount frames, need at least $K_NEIGHBOURS"
        }
        // Pre-normalise the reference bank once, flat [refCount * dim].
        val refNorm = FloatArray(refCount * dim)
        for (r in 0 until refCount) {
            var sumSq = 0.0
            for (c in 0 until dim) {
                val v = bank.data[r * dim + c].toDouble()
                sumSq += v * v
            }
            val inv = (1.0 / (sqrt(sumSq) + 1e-12)).toFloat()
            for (c in 0 until dim) {
                refNorm[r * dim + c] = bank.data[r * dim + c] * inv
            }
        }
        val out = Array(src.size) { FloatArray(dim) }
        val srcNorm = FloatArray(dim)
        val topSim = FloatArray(K_NEIGHBOURS)
        val topIdx = IntArray(K_NEIGHBOURS)
        val blockSize = 128
        var done = 0
        while (done < src.size) {
            val end = min(done + blockSize, src.size)
            for (s in done until end) {
                var sumSq = 0.0
                for (c in 0 until dim) {
                    val v = src[s][c].toDouble()
                    sumSq += v * v
                }
                val inv = (1.0 / (sqrt(sumSq) + 1e-12)).toFloat()
                for (c in 0 until dim) srcNorm[c] = src[s][c] * inv
                // Top-4 cosine similarities, kept sorted descending.
                // A silent source frame normalises to ~0, so every
                // similarity is ~0 and the first four reference frames
                // win — the same behaviour as upstream (its argpartition
                // also returns the first indices on ties).
                for (k in 0 until K_NEIGHBOURS) {
                    topSim[k] = Float.NEGATIVE_INFINITY
                    topIdx[k] = 0
                }
                for (r in 0 until refCount) {
                    var dot = 0f
                    val base = r * dim
                    for (c in 0 until dim) dot += srcNorm[c] * refNorm[base + c]
                    if (dot > topSim[K_NEIGHBOURS - 1]) {
                        var pos = K_NEIGHBOURS - 1
                        while (pos > 0 && dot > topSim[pos - 1]) {
                            topSim[pos] = topSim[pos - 1]
                            topIdx[pos] = topIdx[pos - 1]
                            pos--
                        }
                        topSim[pos] = dot
                        topIdx[pos] = r
                    }
                }
                for (c in 0 until dim) {
                    var sum = 0f
                    for (k in 0 until K_NEIGHBOURS) {
                        sum += bank.data[topIdx[k] * dim + c]
                    }
                    out[s][c] = sum / K_NEIGHBOURS
                }
            }
            done = end
            onBlock(done.toFloat() / src.size)
        }
        return out
    }

    /** Vocode matched features [T][1024] -> waveform [T * 320] samples. */
    private fun vocodeLocked(matched: Array<FloatArray>): FloatArray {
        val hifigan = requireNotNull(hifiganSession) { "Engine not loaded" }
        val frames = matched.size
        val flat = FloatArray(FEATURE_DIM * frames)
        for (f in 0 until frames) {
            for (c in 0 until FEATURE_DIM) {
                flat[c * frames + f] = matched[f][c]
            }
        }
        val input = floatTensor(env, flat, 1, FEATURE_DIM.toLong(), frames.toLong())
        try {
            hifigan.run(mapOf("features" to input)).useOrt { result ->
                val tensor = result.get(0) as OnnxTensor
                val shape = tensorShape(tensor)
                require(shape.size == 3 && shape[2] == frames.toLong() * 320L) {
                    "HiFi-GAN output ${shape.getOrNull(2)} samples for $frames " +
                        "frames, expected ${frames * 320}"
                }
                return readFloats(tensor)
            }
        } finally {
            input.close()
        }
    }

    /**
     * Level the output to -18 dBFS RMS with a 0.99 peak cap — the PC
     * test's approximation of upstream's -16 LUFS normalisation.
     * A (near-)silent output is returned unchanged: scaling it up would
     * only amplify noise.
     */
    private fun levelToTargetRms(wav: FloatArray): FloatArray {
        if (wav.isEmpty()) return wav
        var sumSq = 0.0
        var peak = 0f
        for (v in wav) {
            sumSq += v.toDouble() * v
            peak = max(peak, abs(v))
        }
        val rms = sqrt(sumSq / wav.size)
        if (rms < 1e-9) return wav
        val targetRms = Math.pow(10.0, TARGET_RMS_DBFS / 20.0)
        var gain = (targetRms / rms).toFloat()
        if (peak * gain > PEAK_CAP) {
            gain *= PEAK_CAP / (peak * gain)
        }
        return FloatArray(wav.size) { (wav[it] * gain).toFloat() }
    }
}
