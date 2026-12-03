package com.dharmin.voicechanger.engine

/**
 * Pinned kNN-VC model files from voiceclonnx/knn-vc on Hugging Face.
 *
 * Pinned revision 8a57475cf4cf6ef9322fab6efc6954daf3d6d9e7 (repo HEAD at
 * 2026-12-03, verified via the Hugging Face API the same day: the file
 * sizes below match the API exactly, and the sha256 values are the
 * hashes of the files downloaded at that revision). Download URLs are
 * https://huggingface.co/voiceclonnx/knn-vc/resolve/<revision>/<name> —
 * never an unpinned `main` link, so a later repo change cannot silently
 * swap the weights under the app.
 *
 * Licenses: MIT (weights: bshall/knn-vc + Microsoft WavLM).
 *
 * This replaced MeanVC2 (Dec 2026): its content path is an
 * English/Chinese ASR encoder, so Gujarati words came out robotic.
 * kNN-VC has no recogniser — it matches sounds directly — and the PC
 * listening test proved it on Gujarati (median F0 106 -> 182 Hz,
 * energy contour r = 0.899, judged good by the user).
 *
 * THE VOCODER DEFECT: the stock `hifigan_knnvc_q8.onnx` export builds
 * the generator with upsample strides (8, 8, 2, 2) = 256x, but the
 * checkpoint was trained with upstream (10, 8, 2, 2) = 320x, hop 320.
 * Shipping the stock file makes output 1.25x fast and chipmunk-pitched
 * (verified). The app therefore downloads the stock file, verifies its
 * sha256, and [VocoderPatch] repairs it in place to
 * `hifigan_knnvc_q8_fixed320.onnx` (first ConvTranspose stride 8 -> 10,
 * pads [6, 6] -> [5, 5]); the repaired file's sha256 is verified before
 * it is kept. [KnnVcEngine] also runs a 100-frame shape check at load
 * time (32,000 samples out) as a final guard. The stock file is deleted
 * after patching — only the repaired file is ever loaded.
 */
object ModelFiles {

    const val REPO = "voiceclonnx/knn-vc"
    const val COMMIT = "8a57475cf4cf6ef9322fab6efc6954daf3d6d9e7"

    private const val BASE_URL =
        "https://huggingface.co/voiceclonnx/knn-vc/resolve/$COMMIT/"

    data class ModelFile(
        val name: String,
        val sizeBytes: Long,
        val sha256: String,
        /** When set, this file is downloaded first and patched into [name]. */
        val stock: ModelFile? = null
    ) {
        val url: String get() = BASE_URL + name
    }

    // WavLM-Large layer-6 feature extractor, int8. Runs once per
    // reference clip (to build its feature bank) and once per source
    // recording (to extract its features).
    val WAVLM_Q8 = ModelFile(
        "wavlm_layer6_q8.onnx", 102_208_980,
        "b16c392b7402ca3065970a580bbda9ef5e29221c0ddc1267720e1f1e20a55a5f"
    )

    // Stock HiFi-GAN export (256x — BROKEN, see above). Downloaded only
    // to be patched; never loaded by the engine.
    val HIFIGAN_Q8_STOCK = ModelFile(
        "hifigan_knnvc_q8.onnx", 26_276_028,
        "93fe768fd462739ff3bc956245664a3bb038eb450317284abab4af0795ce7e43"
    )

    // Repaired HiFi-GAN (320x) — the file the engine loads. Same byte
    // length as the stock file: the patch rewrites three varint bytes
    // in place. sha256 verified against the repair done with the `onnx`
    // library in the sandbox (byte-identical result).
    val HIFIGAN_FIXED = ModelFile(
        "hifigan_knnvc_q8_fixed320.onnx", 26_276_028,
        "3c7f8423fd99ee2b7673601a6d0ed3cf301be6d07895aaede6481baf8f9dbf17",
        stock = HIFIGAN_Q8_STOCK
    )

    val ALL: List<ModelFile> = listOf(WAVLM_Q8, HIFIGAN_FIXED)

    /** 128,485,008 bytes (~128 MB) — down from MeanVC2's ~461 MB. */
    val TOTAL_BYTES: Long = ALL.sumOf { it.sizeBytes }

    // Built-in Female fallback reference: a public-domain LibriVox
    // recording (see REFERENCE_VOICES.md). Downloaded only when the user
    // has not set a custom female reference. No sha256 is pinned for it:
    // it is reference audio, not code, served over HTTPS from archive.org.
    const val FALLBACK_FEMALE_URL =
        "https://www.archive.org/download/pride_prejudice_krs_librivox/pride_and_prejudice_01_austen_64kb.mp3"
    const val FALLBACK_FEMALE_FILE_NAME = "fallback_female.mp3"
}
