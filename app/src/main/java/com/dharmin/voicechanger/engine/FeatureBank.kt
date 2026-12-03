package com.dharmin.voicechanger.engine

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * A reference voice for kNN-VC: the WavLM layer-6 features of a reference
 * clip, stored row-major as [frames][1024] floats.
 *
 * This replaces the old 256-dim speaker embedding (~1 KB): kNN-VC has no
 * speaker encoder and no embedding — it matches each source frame against
 * these reference frames directly (cosine distance, k=4), so the bank is
 * the voice. A longer bank matches better: quality keeps improving up to
 * ~5 minutes of reference (upstream bshall/knn-vc). A 34 s clip is
 * ~1,700 frames (~7 MB); a 120 s clip is ~6,000 frames (~25 MB).
 *
 * On-disk format (files/banks/<name>.bank): 4-byte little-endian frame
 * count, 4-byte little-endian dim (1024), then frames*dim float32
 * little-endian. The header makes a truncated or foreign file fail
 * loudly instead of silently matching against garbage.
 */
data class FeatureBank(val frames: Int, val dim: Int, val data: FloatArray) {

    init {
        require(dim == KnnVcEngine.FEATURE_DIM) {
            "Feature bank dim must be ${KnnVcEngine.FEATURE_DIM}, got $dim"
        }
        require(data.size == frames * dim) {
            "Feature bank data size ${data.size} != frames $frames * dim $dim"
        }
    }

    companion object {
        private const val HEADER_BYTES = 8

        fun save(file: File, bank: FeatureBank) {
            file.parentFile?.mkdirs()
            val buffer = ByteBuffer
                .allocate(HEADER_BYTES + bank.data.size * 4)
                .order(ByteOrder.LITTLE_ENDIAN)
            buffer.putInt(bank.frames)
            buffer.putInt(bank.dim)
            buffer.asFloatBuffer().put(bank.data)
            file.writeBytes(buffer.array())
        }

        fun load(file: File): FeatureBank? {
            if (!file.exists()) return null
            val bytes = file.readBytes()
            if (bytes.size < HEADER_BYTES) return null
            val header = ByteBuffer.wrap(bytes, 0, HEADER_BYTES)
                .order(ByteOrder.LITTLE_ENDIAN)
            val frames = header.int
            val dim = header.int
            if (frames <= 0 || dim != KnnVcEngine.FEATURE_DIM) return null
            if (bytes.size != HEADER_BYTES + frames * dim * 4) return null
            val data = FloatArray(frames * dim)
            ByteBuffer.wrap(bytes, HEADER_BYTES, frames * dim * 4)
                .order(ByteOrder.LITTLE_ENDIAN)
                .asFloatBuffer().get(data)
            return FeatureBank(frames, dim, data)
        }
    }
}
