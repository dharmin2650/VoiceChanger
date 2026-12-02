package com.dharmin.voicechanger.engine

import android.content.Context
import android.net.Uri
import com.dharmin.voicechanger.audio.ReferenceAudioDecoder
import com.dharmin.voicechanger.audio.WavFile
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Manages target-voice references: Female and Male.
 *
 * - Female: the user's own clip (picked from the phone, decoded to
 *   16 kHz mono, embedding computed once and cached) — or, as a fallback
 *   only, a public-domain LibriVox recording (see REFERENCE_VOICES.md).
 * - Male: the user's own voice recording (recorded in the app, 20 s).
 *
 * Embeddings are stored as raw 256-float little-endian files (~1 KB)
 * under files/embeddings/. The 387 MB speaker encoder runs once per
 * reference voice, never per conversion. Reference voices must be used
 * only with the speaker's consent, never to impersonate someone.
 */
/** The two target voices the app converts to. */
enum class TargetGender {
    FEMALE, MALE
}

class VoiceReferences(private val context: Context, private val modelsDir: File) {

    private val prefs =
        context.getSharedPreferences("voice_references", Context.MODE_PRIVATE)
    private val embeddingsDir = File(context.filesDir, "embeddings").apply { mkdirs() }
    private val referencesDir = File(context.filesDir, "references").apply { mkdirs() }
    private val speakerEncoder = SpeakerEncoder(modelsDir)
    private val downloader = ModelDownloader(context)

    // --- Status ---

    fun femaleSource(): String = prefs.getString(KEY_FEMALE_SOURCE, SOURCE_NONE)!!

    fun maleSource(): String = prefs.getString(KEY_MALE_SOURCE, SOURCE_NONE)!!

    fun femaleLabel(): String = prefs.getString(KEY_FEMALE_LABEL, "") ?: ""

    fun maleLabel(): String = prefs.getString(KEY_MALE_LABEL, "") ?: ""

    fun femaleEmbedding(): FloatArray? = when (femaleSource()) {
        SOURCE_CUSTOM -> loadEmbedding(FEMALE_FILE)
        SOURCE_FALLBACK -> loadEmbedding(FALLBACK_FILE)
        else -> null
    }

    fun maleEmbedding(): FloatArray? =
        if (maleSource() == SOURCE_CUSTOM) loadEmbedding(MALE_FILE) else null

    fun hasFemaleReference(): Boolean = femaleEmbedding() != null

    fun hasMaleReference(): Boolean = maleEmbedding() != null

    // --- Setup (blocking; call from Dispatchers.IO / Dispatchers.Default) ---

    /**
     * Use a clip picked from the phone (.opus / .m4a / .wav) as the
     * Female or Male reference. Decodes to 16 kHz mono, takes the first
     * ~20 s, computes the embedding once and caches it.
     */
    fun setCustomReference(gender: TargetGender, uri: Uri, label: String) {
        val samples = ReferenceAudioDecoder.decodeToMono16k(context, uri)
        require(samples.size >= 3 * MeanVc2Engine.SAMPLE_RATE) {
            "Reference clip is too short — record at least 3 seconds of clear speech"
        }
        val embedding = speakerEncoder.computeEmbedding(samples)
        val file = if (gender == TargetGender.FEMALE) FEMALE_FILE else MALE_FILE
        saveEmbedding(file, embedding)
        prefs.edit()
            .putString(keySource(gender), SOURCE_CUSTOM)
            .putString(keyLabel(gender), label)
            .apply()
    }

    /**
     * Use a WAV recorded in the app (always 16 kHz mono) as the Male
     * reference. [wavFile] is the app's own recording.
     */
    fun setMaleFromRecording(wavFile: File) {
        val wav = WavFile.read(wavFile)
        val samples16k = if (wav.sampleRate == MeanVc2Engine.SAMPLE_RATE) {
            wav.samples
        } else {
            WavFile.resampleTo16k(wav.samples, wav.sampleRate)
        }
        require(samples16k.size >= 3 * MeanVc2Engine.SAMPLE_RATE) {
            "Recording is too short — record at least 3 seconds of clear speech"
        }
        val capped = samples16k.take(MAX_REFERENCE_SAMPLES).toFloatArray()
        val embedding = speakerEncoder.computeEmbedding(capped)
        saveEmbedding(MALE_FILE, embedding)
        prefs.edit()
            .putString(KEY_MALE_SOURCE, SOURCE_CUSTOM)
            .putString(KEY_MALE_LABEL, "My voice (recorded)")
            .apply()
    }

    /**
     * Download the built-in public-domain female reference (LibriVox,
     * see REFERENCE_VOICES.md) and compute its embedding, but only when
     * no female reference is set yet. Returns true when the fallback
     * embedding is ready.
     */
    fun ensureFallbackFemale(): Boolean {
        if (hasFemaleReference()) return true
        if (loadEmbedding(FALLBACK_FILE) != null) {
            prefs.edit().putString(KEY_FEMALE_SOURCE, SOURCE_FALLBACK).apply()
            return true
        }
        val clipFile = File(referencesDir, ModelFiles.FALLBACK_FEMALE_FILE_NAME)
        downloader.downloadFile(ModelFiles.FALLBACK_FEMALE_URL, clipFile, null)
        val samples = ReferenceAudioDecoder.decodeFileToMono16k(clipFile)
        val embedding = speakerEncoder.computeEmbedding(samples)
        saveEmbedding(FALLBACK_FILE, embedding)
        prefs.edit()
            .putString(KEY_FEMALE_SOURCE, SOURCE_FALLBACK)
            .putString(
                KEY_FEMALE_LABEL,
                "Built-in voice (Pride and Prejudice, LibriVox)"
            )
            .apply()
        return true
    }

    fun clearReference(gender: TargetGender) {
        if (gender == TargetGender.FEMALE) {
            File(embeddingsDir, FEMALE_FILE).delete()
            File(embeddingsDir, FALLBACK_FILE).delete()
            prefs.edit()
                .putString(KEY_FEMALE_SOURCE, SOURCE_NONE)
                .putString(KEY_FEMALE_LABEL, "")
                .apply()
        } else {
            File(embeddingsDir, MALE_FILE).delete()
            prefs.edit()
                .putString(KEY_MALE_SOURCE, SOURCE_NONE)
                .putString(KEY_MALE_LABEL, "")
                .apply()
        }
    }

    // --- Embedding storage (raw 256 x float32 LE, 1024 bytes) ---

    private fun saveEmbedding(name: String, embedding: FloatArray) {
        require(embedding.size == 256) { "Embedding must be 256 floats" }
        val buffer = ByteBuffer.allocate(1024).order(ByteOrder.LITTLE_ENDIAN)
        embedding.forEach { buffer.putFloat(it) }
        File(embeddingsDir, name).writeBytes(buffer.array())
    }

    private fun loadEmbedding(name: String): FloatArray? {
        val file = File(embeddingsDir, name)
        if (!file.exists() || file.length() != 1024L) return null
        val buffer = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val floats = FloatArray(256)
        buffer.asFloatBuffer().get(floats)
        return floats
    }

    private fun keySource(gender: TargetGender): String =
        if (gender == TargetGender.FEMALE) KEY_FEMALE_SOURCE else KEY_MALE_SOURCE

    private fun keyLabel(gender: TargetGender): String =
        if (gender == TargetGender.FEMALE) KEY_FEMALE_LABEL else KEY_MALE_LABEL

    companion object {
        const val SOURCE_NONE = "none"
        const val SOURCE_CUSTOM = "custom"
        const val SOURCE_FALLBACK = "fallback"

        private const val KEY_FEMALE_SOURCE = "female_source"
        private const val KEY_FEMALE_LABEL = "female_label"
        private const val KEY_MALE_SOURCE = "male_source"
        private const val KEY_MALE_LABEL = "male_label"

        private const val FEMALE_FILE = "female.emb"
        private const val MALE_FILE = "male.emb"
        private const val FALLBACK_FILE = "fallback_female.emb"

        /** Speaker encoder is validated on 3–20 s references. */
        private const val MAX_REFERENCE_SAMPLES = 20 * MeanVc2Engine.SAMPLE_RATE
    }
}
