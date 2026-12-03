package com.dharmin.voicechanger.audio

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Decodes a reference audio clip (.opus / .m4a / .mp3 / .wav — anything
 * MediaExtractor understands) to 16 kHz mono floats for the kNN-VC
 * reference bank.
 *
 * kNN-VC matches against the reference's WavLM features directly, and
 * a longer reference matches better (quality keeps improving up to
 * ~5 minutes), so up to [MAX_REFERENCE_SECONDS] seconds are kept. The
 * user's female clips are 34.5 s and 59.5 s WhatsApp voice notes (Opus,
 * mono, 48 kHz); both fit comfortably inside the cap.
 */
object ReferenceAudioDecoder {

    const val MAX_REFERENCE_SECONDS = 120
    private const val MAX_SOURCE_SAMPLES = 48_000 * MAX_REFERENCE_SECONDS

    /** Decode [uri] (e.g. a file picked with the system picker). */
    fun decodeToMono16k(context: Context, uri: Uri): FloatArray {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(context, uri, null)
            return decode(extractor)
        } finally {
            extractor.release()
        }
    }

    /** Decode a file on disk (e.g. the downloaded fallback clip). */
    fun decodeFileToMono16k(file: File): FloatArray {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(file.absolutePath)
            return decode(extractor)
        } finally {
            extractor.release()
        }
    }

    private fun decode(extractor: MediaExtractor): FloatArray {
        var trackIndex = -1
        var mime: String? = null
        var sampleRate = 0
        var channels = 1
        for (i in 0 until extractor.trackCount) {
            val format = extractor.getTrackFormat(i)
            val m = format.getString(MediaFormat.KEY_MIME) ?: continue
            if (m.startsWith("audio/")) {
                trackIndex = i
                mime = m
                sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                break
            }
        }
        require(trackIndex >= 0 && mime != null) { "No audio track found" }
        extractor.selectTrack(trackIndex)

        val codec = MediaCodec.createDecoderByType(mime)
        val collected = GrowableShorts()
        val maxMonoSamples = MAX_SOURCE_SAMPLES
        try {
            codec.configure(extractor.getTrackFormat(trackIndex), null, null, 0)
            codec.start()
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            while (!outputDone && collected.size < maxMonoSamples) {
                if (!inputDone) {
                    val inIndex = codec.dequeueInputBuffer(10_000)
                    if (inIndex >= 0) {
                        val inBuffer = codec.getInputBuffer(inIndex)!!
                        val read = extractor.readSampleData(inBuffer, 0)
                        if (read < 0) {
                            codec.queueInputBuffer(
                                inIndex, 0, 0, 0,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(
                                inIndex, 0, read,
                                extractor.sampleTime, 0
                            )
                            extractor.advance()
                        }
                    }
                }
                val outIndex = codec.dequeueOutputBuffer(info, 10_000)
                when {
                    outIndex >= 0 -> {
                        val outBuffer = codec.getOutputBuffer(outIndex)!!
                        if (info.size > 0) {
                            val shorts = ShortArray(info.size / 2)
                            outBuffer.order(ByteOrder.LITTLE_ENDIAN)
                                .asShortBuffer().get(shorts)
                            collected.add(shorts, shorts.size)
                        }
                        codec.releaseOutputBuffer(outIndex, false)
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                            outputDone = true
                        }
                    }
                    outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        // Output format matches the track format for audio;
                        // nothing to do.
                    }
                    outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (inputDone) outputDone = true
                    }
                }
            }
        } finally {
            try { codec.stop() } catch (_: Exception) { }
            codec.release()
        }

        val mono = downmixToMono(collected.toArray(), channels)
        val capped = if (mono.size > maxMonoSamples) mono.copyOf(maxMonoSamples) else mono
        val floats = FloatArray(capped.size) { capped[it] / 32768f }
        // Cap the 16 kHz output at MAX_REFERENCE_SECONDS (copyOf pads
        // with silence when the array is shorter, so only copy when
        // actually over the cap).
        val resampled = WavFile.resampleTo16k(floats, sampleRate)
        val maxOut = WavFile.SAMPLE_RATE * MAX_REFERENCE_SECONDS
        return if (resampled.size > maxOut) resampled.copyOf(maxOut) else resampled
    }

    private fun downmixToMono(shorts: ShortArray, channels: Int): ShortArray {
        if (channels <= 1) return shorts
        val frames = shorts.size / channels
        val out = ShortArray(frames)
        for (f in 0 until frames) {
            var sum = 0
            for (c in 0 until channels) sum += shorts[f * channels + c]
            out[f] = (sum / channels).toShort()
        }
        return out
    }

    /** Growable short buffer (avoids boxing a List<Short> for ~1M samples). */
    private class GrowableShorts {
        private var data = ShortArray(1 shl 16)
        var size = 0
            private set

        fun add(shorts: ShortArray, length: Int) {
            if (size + length > data.size) {
                var newSize = data.size
                while (newSize < size + length) newSize *= 2
                data = data.copyOf(newSize)
            }
            shorts.copyInto(data, size, 0, length)
            size += length
        }

        fun toArray(): ShortArray = data.copyOf(size)
    }
}
