package com.dharmin.voicechanger.engine

/**
 * Pinned kNN-VC model files: WavLM from voiceclonnx/knn-vc on Hugging Face,
 * vocoder from this repo's own GitHub Release.
 *
 * WavLM pinned revision 8a57475cf4cf6ef9322fab6efc6954daf3d6d9e7 (repo HEAD at
 * 2026-12-03, verified via the Hugging Face API the same day: the file
 * size below matches the API exactly, and the sha256 is the hash of the
 * file downloaded at that revision). Download URL is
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
 * THE VOCODER (Dec 8, 2026): the stock `hifigan_knnvc_q8.onnx` export
 * builds the generator with upsample strides (8, 8, 2, 2) = 256x, but
 * the checkpoint was trained with upstream (10, 8, 2, 2) = 320x, hop
 * 320 — shipping it makes output 1.25x fast and chipmunk-pitched. The
 * app used to download the stock file and repair it in place with a
 * protobuf patch (VocoderPatch, deleted with this change). It now
 * downloads the fine-tuned 15,000-step vocoder instead: fine-tuned on
 * Hindi/Gujarati + English WavLM features on Kaggle (Dec 4-6, 2026),
 * exported to fp32 ONNX at the trained 320x geometry, verified 100
 * frames -> 32,000 samples. Hosted as a GitHub Release asset on this
 * repo (tag `vocoder-15k`) because the GitHub API used here cannot push
 * binaries and model binaries are never committed. The user judged the
 * fine-tuned vocoder better on her voice; the conversion itself is
 * still imperfect. [KnnVcEngine] still runs a 100-frame shape check at
 * load time (32,000 samples out) as a final guard.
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
        /** Full download URL; when null the Hugging Face [BASE_URL] is used. */
        val fullUrl: String? = null
    ) {
        val url: String get() = fullUrl ?: BASE_URL + name
    }

    // WavLM-Large layer-6 feature extractor, int8. Runs once per
    // reference clip (to build its feature bank) and once per source
    // recording (to extract its features).
    val WAVLM_Q8 = ModelFile(
        "wavlm_layer6_q8.onnx", 102_208_980,
        "b16c392b7402ca3065970a580bbda9ef5e29221c0ddc1267720e1f1e20a55a5f"
    )

    // Fine-tuned HiFi-GAN (fp32, 320x) — the file the engine loads.
    // Fine-tuned from the stock kNN-VC checkpoint on Hindi/Gujarati +
    // English WavLM features (15,000 steps, Kaggle Dec 2026) and
    // exported at the trained 320x geometry, so no patch is needed:
    // download, verify sha256, use as-is. Hosted as a GitHub Release
    // asset (tag `vocoder-15k`) — see the file header. The user judged
    // it better than the stock vocoder on her voice.
    val HIFIGAN_FINETUNED = ModelFile(
        "hifigan_knnvc_finetuned_15k_320x.onnx", 66_137_561,
        "0536f47ce0e52abbd17080863d35b9e3bc9d3e5025e0b461d332705f0874f450",
        fullUrl = "https://github.com/dharmin2650/VoiceChanger/releases/download/vocoder-15k/hifigan_knnvc_finetuned_15k_320x.onnx"
    )

    val ALL: List<ModelFile> = listOf(WAVLM_Q8, HIFIGAN_FINETUNED)

    /** 168,346,541 bytes (~168 MB) — WavLM ~102 MB + fine-tuned fp32 vocoder ~66 MB. */
    val TOTAL_BYTES: Long = ALL.sumOf { it.sizeBytes }

    // Built-in Female fallback reference: a public-domain LibriVox
    // recording (see REFERENCE_VOICES.md). Downloaded only when the user
    // has not set a custom female reference. No sha256 is pinned for it:
    // it is reference audio, not code, served over HTTPS from archive.org.
    const val FALLBACK_FEMALE_URL =
        "https://www.archive.org/download/pride_prejudice_krs_librivox/pride_and_prejudice_01_austen_64kb.mp3"
    const val FALLBACK_FEMALE_FILE_NAME = "fallback_female.mp3"
}
