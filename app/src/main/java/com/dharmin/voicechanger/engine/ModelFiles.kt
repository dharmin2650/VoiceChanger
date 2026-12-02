package com.dharmin.voicechanger.engine

/**
 * Pinned MeanVC2 model files from kiarina/MeanVC2-ONNX on Hugging Face.
 *
 * Pinned commit 2db97430c6e315a819daa30e255e14615205a3d1 (repo state at
 * 2026-10-20, verified via the Hugging Face API on 2026-12-02). File
 * names, sizes and sha256 values are copied from the repo's manifest.json
 * at that commit. Download URLs are
 * https://huggingface.co/kiarina/MeanVC2-ONNX/resolve/<commit>/<name> —
 * never an unpinned `main` link, so a later repo change cannot silently
 * swap the weights under the app.
 *
 * Licenses (from the same manifest): conversion graphs Apache-2.0;
 * speaker/ (the speaker encoder) CC-BY-SA-3.0.
 */
object ModelFiles {

    const val REPO = "kiarina/MeanVC2-ONNX"
    const val COMMIT = "2db97430c6e315a819daa30e255e14615205a3d1"

    private const val BASE_URL =
        "https://huggingface.co/kiarina/MeanVC2-ONNX/resolve/$COMMIT/"

    data class ModelFile(val name: String, val sizeBytes: Long, val sha256: String) {
        val url: String get() = BASE_URL + name
    }

    // Call-time graphs. fbank and gtm are fp32-only; asr/dit/vocos use
    // the int8 exports (~56 MB total for a call).
    val FBANK = ModelFile(
        "fbank.onnx", 908339,
        "ecbe193170abe98a8c0ba9299e8fe21b418145aca924e351c667b9257c3e28c8"
    )
    val ASR_INT8 = ModelFile(
        "asr.int8.onnx", 28_655_587,
        "553869e3159af4497582072e66f09c16032a3b98ac2bad5c195b7443627616be"
    )
    val DIT_INT8 = ModelFile(
        "dit.int8.onnx", 13_849_138,
        "52ac682ed1790b196333d1dbf99fa2806b6c52076c85e438c9dede968572675a"
    )
    val VOCOS_INT8 = ModelFile(
        "vocos.int8.onnx", 12_998_461,
        "a0dbd4c83708f6e787ceebf1c1b0833398dbdea6af770887d27b19119bba2e16"
    )
    val GTM = ModelFile(
        "gtm.onnx", 17_441_893,
        "f03ff1e9da3c373445f7518fa36fc99980fe4326447235fa89ea1923f57ee224"
    )

    // Reference-voice setup only: the speaker encoder runs ONCE per
    // reference voice and produces a 256-dim embedding (~1 KB) that is
    // cached. It is never run per conversion.
    val SPEAKER_INT8 = ModelFile(
        "speaker/speaker.int8.onnx", 387_106_790,
        "ccd31b45eb2162937b94921d6e64fdd2cf5bf77193ad6f738e85f06a914a95ca"
    )

    val ALL: List<ModelFile> =
        listOf(FBANK, ASR_INT8, DIT_INT8, VOCOS_INT8, GTM, SPEAKER_INT8)

    /** 460,960,208 bytes (~461 MB) — almost all of it the speaker encoder. */
    val TOTAL_BYTES: Long = ALL.sumOf { it.sizeBytes }

    // Built-in Female fallback reference: a public-domain LibriVox
    // recording (see REFERENCE_VOICES.md). Downloaded only when the user
    // has not set a custom female reference. No sha256 is pinned for it:
    // it is reference audio, not code, served over HTTPS from archive.org.
    const val FALLBACK_FEMALE_URL =
        "https://www.archive.org/download/pride_prejudice_krs_librivox/pride_and_prejudice_01_austen_64kb.mp3"
    const val FALLBACK_FEMALE_FILE_NAME = "fallback_female.mp3"
}
