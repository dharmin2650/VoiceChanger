package com.dharmin.voicechanger.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.io.File
import java.nio.FloatBuffer

/**
 * Runs the MeanVC2 speaker encoder ONCE per reference voice.
 *
 * Input: 16 kHz mono audio, [-1, 1], up to ~20 s (upstream validates
 * references of 3–20 s). Output: a 256-dim embedding (~1 KB) that is
 * cached to disk — the app must never re-run this per conversion.
 *
 * The 387 MB speaker graph is the bulk of the first-run download; it is
 * only needed for reference-voice setup, never for a conversion.
 */
class SpeakerEncoder(private val modelsDir: File) {

    /** Run the encoder on [samples] and return the 256-dim embedding. */
    fun computeEmbedding(samples: FloatArray): FloatArray {
        val env = OrtEnvironment.getEnvironment()
        val session = newOrtSession(
            env,
            File(modelsDir, ModelFiles.SPEAKER_INT8.name),
            threads = 2
        )
        try {
            val input = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(samples),
                longArrayOf(1, samples.size.toLong())
            )
            try {
                session.run(mapOf("wav" to input)).useOrt { result ->
                    val embedding = readFloats(result.get(0) as OnnxTensor)
                    require(embedding.size == 256) {
                        "Speaker embedding must be 256 floats, got ${embedding.size}"
                    }
                    return embedding
                }
            } finally {
                input.close()
            }
        } finally {
            session.close()
        }
    }
}
