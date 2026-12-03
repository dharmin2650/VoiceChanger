package com.dharmin.voicechanger.engine

import android.content.Context
import android.net.Uri
import com.dharmin.voicechanger.audio.ReferenceAudioDecoder
import com.dharmin.voicechanger.audio.WavFile
import java.io.File

/**
 * Manages target-voice references: Female and Male.
 *
 * - Female: the user's own clip (picked from the phone, decoded to
 *   16 kHz mono — or, as a fallback only, a public-domain LibriVox
 *   recording, see REFERENCE_VOICES.md).
 * - Male: the user's own voice recording (recorded in the app, 20 s).
 *
 * kNN-VC has no speaker encoder and no embedding. Instead, each
 * reference clip is turned into a [FeatureBank] once — its WavLM
 * layer-6 features, silence-trimmed — and the bank is cached to disk
 * under files/banks/. The bank IS the voice: conversion matches every
 * source frame against it. It is never recomputed per conversion.
 * A longer bank matches better (quality keeps improving up to ~5 min
 * of reference), so clips are kept up to [MAX_REFERENCE_SECONDS]
 * instead of the old 20 s embedding cap.
 *
 * The bank is built with the shared [KnnVcEngine] (its WavLM session);
 * building a bank needs the models downloaded first.
 *
 * Reference voices must be used only with the speaker's consent, never
 * to impersonate someone.
 */
/** The two target voices the app converts to. */
enum class TargetGender {
    FEMALE, MALE
}

class VoiceReferences(
    private val context: Context,
    private val engine: KnnVcEngine
) {

    private val prefs =
        context.getSharedPreferences("voice_references", Context.MODE_PRIVATE)
    private val banksDir = File(context.filesDir, "banks").apply { mkdirs() }
    private val referencesDir = File(context.filesDir, "references").apply { mkdirs() }
    private val downloader = ModelDownloader(context)

    init {
        // One-time migration from the MeanVC2 build (Dec 2026): the old
        // 256-dim embedding files are useless to kNN-VC — a bank must be
        // rebuilt from the original clip. Delete them so nothing can
        // mistake them for a ready reference.
        deleteLegacyEmbeddings()
    }

    // --- Status ---

    fun femaleSource(): String = prefs.getString(KEY_FEMALE_SOURCE, SOURCE_NONE)!!

    fun maleSource(): String = prefs.getString(KEY_MALE_SOURCE, SOURCE_NONE)!!

    fun femaleLabel(): String = prefs.getString(KEY_FEMALE_LABEL, "") ?: ""

    fun maleLabel(): String = prefs.getString(KEY_MALE_LABEL, "") ?: ""

    fun femaleBank(): FeatureBank? = when (femaleSource()) {
        SOURCE_CUSTOM -> FeatureBank.load(File(banksDir, FEMALE_FILE))
        SOURCE_FALLBACK -> FeatureBank.load(File(banksDir, FALLBACK_FILE))
        else -> null
    }

    fun maleBank(): FeatureBank? =
        if (maleSource() == SOURCE_CUSTOM) {
            FeatureBank.load(File(banksDir, MALE_FILE))
        } else {
            null
        }

    fun hasFemaleReference(): Boolean = femaleBank() != null

    fun hasMaleReference(): Boolean = maleBank() != null

    // --- Setup (blocking; call from Dispatchers.IO / Dispatchers.Default) ---

    /**
     * Use a clip picked from the phone (.opus / .m4a / .wav) as the
     * Female or Male reference. Decodes to 16 kHz mono, trims silence
     * from both ends, keeps up to [MAX_REFERENCE_SECONDS], extracts
     * WavLM features once and caches the bank.
     */
    fun setCustomReference(gender: TargetGender, uri: Uri, label: String) {
        val samples = ReferenceAudioDecoder.decodeToMono16k(context, uri)
        require(samples.size >= 3 * KnnVcEngine.SAMPLE_RATE) {
            "Reference clip is too short — record at least 3 seconds of clear speech"
        }
        val bank = buildBank(samples)
        val file = if (gender == TargetGender.FEMALE) FEMALE_FILE else MALE_FILE
        FeatureBank.save(File(banksDir, file), bank)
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
        val samples16k = if (wav.sampleRate == KnnVcEngine.SAMPLE_RATE) {
            wav.samples
        } else {
            WavFile.resampleTo16k(wav.samples, wav.sampleRate)
        }
        require(samples16k.size >= 3 * KnnVcEngine.SAMPLE_RATE) {
            "Recording is too short — record at least 3 seconds of clear speech"
        }
        val bank = buildBank(samples16k)
        FeatureBank.save(File(banksDir, MALE_FILE), bank)
        prefs.edit()
            .putString(KEY_MALE_SOURCE, SOURCE_CUSTOM)
            .putString(KEY_MALE_LABEL, "My voice (recorded)")
            .apply()
    }

    /**
     * Download the built-in public-domain female reference (LibriVox,
     * see REFERENCE_VOICES.md) and build its bank, but only when no
     * female reference is set yet. Returns true when the fallback bank
     * is ready.
     */
    fun ensureFallbackFemale(): Boolean {
        if (hasFemaleReference()) return true
        if (FeatureBank.load(File(banksDir, FALLBACK_FILE)) != null) {
            prefs.edit().putString(KEY_FEMALE_SOURCE, SOURCE_FALLBACK).apply()
            return true
        }
        val clipFile = File(referencesDir, ModelFiles.FALLBACK_FEMALE_FILE_NAME)
        downloader.downloadFile(ModelFiles.FALLBACK_FEMALE_URL, clipFile, null)
        val samples = ReferenceAudioDecoder.decodeFileToMono16k(clipFile)
        val bank = buildBank(samples)
        FeatureBank.save(File(banksDir, FALLBACK_FILE), bank)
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
            File(banksDir, FEMALE_FILE).delete()
            File(banksDir, FALLBACK_FILE).delete()
            prefs.edit()
                .putString(KEY_FEMALE_SOURCE, SOURCE_NONE)
                .putString(KEY_FEMALE_LABEL, "")
                .apply()
        } else {
            File(banksDir, MALE_FILE).delete()
            prefs.edit()
                .putString(KEY_MALE_SOURCE, SOURCE_NONE)
                .putString(KEY_MALE_LABEL, "")
                .apply()
        }
    }

    /**
     * Build a feature bank from 16 kHz mono samples: trim silence from
     * both ends, cap the length, then extract WavLM features in 30 s
     * chunks and concatenate. Chunking keeps peak memory bounded for
     * long references (a 120 s clip is ~6,000 frames); bank frames are
     * matched independently, so the chunk joins do not affect matching.
     * The source recording in [KnnVcEngine.convert] is deliberately
     * NOT chunked — it runs whole-file, exactly as the verified PC
     * test ran it.
     */
    private fun buildBank(samples: FloatArray): FeatureBank {
        val trimmed = engine.trimReferenceSilence(samples)
        val capped = if (trimmed.size > MAX_REFERENCE_SAMPLES) {
            trimmed.copyOf(MAX_REFERENCE_SAMPLES)
        } else {
            trimmed
        }
        val chunkSamples = BANK_CHUNK_SECONDS * KnnVcEngine.SAMPLE_RATE
        val frames = ArrayList<FloatArray>()
        var pos = 0
        while (pos < capped.size) {
            val end = minOf(pos + chunkSamples, capped.size)
            frames.addAll(engine.extractFeatures(capped.copyOfRange(pos, end)))
            pos = end
        }
        require(frames.isNotEmpty()) {
            "Could not extract voice features from this clip"
        }
        val data = FloatArray(frames.size * KnnVcEngine.FEATURE_DIM)
        for (f in frames.indices) {
            frames[f].copyInto(data, f * KnnVcEngine.FEATURE_DIM)
        }
        return FeatureBank(frames.size, KnnVcEngine.FEATURE_DIM, data)
    }

    /** Delete the MeanVC2 embedding files (see init). */
    private fun deleteLegacyEmbeddings() {
        val embeddingsDir = File(context.filesDir, "embeddings")
        if (!embeddingsDir.exists()) return
        for (name in listOf("female.emb", "male.emb", "fallback_female.emb")) {
            File(embeddingsDir, name).delete()
        }
        embeddingsDir.delete() // succeeds only once it is empty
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

        private const val FEMALE_FILE = "female.bank"
        private const val MALE_FILE = "male.bank"
        private const val FALLBACK_FILE = "fallback_female.bank"

        /** Banks keep up to 2 minutes of reference (longer = better matches). */
        private const val MAX_REFERENCE_SECONDS = 120
        private const val MAX_REFERENCE_SAMPLES =
            MAX_REFERENCE_SECONDS * KnnVcEngine.SAMPLE_RATE

        /** Feature extraction runs in 30 s chunks while building a bank. */
        private const val BANK_CHUNK_SECONDS = 30
    }
}
