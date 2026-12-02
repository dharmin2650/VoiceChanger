package com.dharmin.voicechanger.audio

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

/**
 * Minimal 16-bit PCM WAV reader/writer.
 *
 * The app records and converts at 16 kHz mono, but the reader accepts any
 * sample rate / channel count and downmixes to mono floats in [-1, 1].
 */
object WavFile {

    const val SAMPLE_RATE = 16000

    data class WavData(val samples: FloatArray, val sampleRate: Int)

    /** Write float samples in [-1, 1] as 16-bit PCM mono WAV. */
    fun write(file: File, samples: FloatArray, sampleRate: Int = SAMPLE_RATE) {
        RandomAccessFile(file, "rw").use { raf ->
            raf.setLength(0)
            writeHeader(raf, sampleRate, samples.size * 2)
            val shorts = ShortArray(samples.size) { i ->
                (samples[i].coerceIn(-1f, 1f) * 32767f).roundToInt()
                    .coerceIn(-32768, 32767).toShort()
            }
            val bytes = ByteArray(shorts.size * 2)
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                .asShortBuffer().put(shorts)
            raf.write(bytes)
        }
    }

    /** Read a WAV file (PCM 16-bit, or IEEE float) into mono floats. */
    fun read(file: File): WavData {
        val bytes = file.readBytes()
        require(bytes.size >= 44) { "File too small to be a WAV: ${file.name}" }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(String(bytes, 0, 4, Charsets.US_ASCII) == "RIFF") { "Not a RIFF file" }
        require(String(bytes, 8, 4, Charsets.US_ASCII) == "WAVE") { "Not a WAVE file" }

        var audioFormat = 1
        var channels = 1
        var sampleRate = SAMPLE_RATE
        var bitsPerSample = 16
        var dataOffset = -1
        var dataSize = 0

        var pos = 12
        while (pos + 8 <= bytes.size) {
            val chunkId = String(bytes, pos, 4, Charsets.US_ASCII)
            val chunkSize = buf.getInt(pos + 4)
            val chunkStart = pos + 8
            when (chunkId) {
                "fmt " -> {
                    audioFormat = buf.getShort(chunkStart).toInt()
                    channels = buf.getShort(chunkStart + 2).toInt()
                    sampleRate = buf.getInt(chunkStart + 4)
                    bitsPerSample = buf.getShort(chunkStart + 14).toInt()
                }
                "data" -> {
                    dataOffset = chunkStart
                    dataSize = chunkSize
                }
            }
            pos = chunkStart + chunkSize + (chunkSize and 1)
        }
        require(dataOffset >= 0) { "WAV has no data chunk" }

        val samples = when (audioFormat) {
            1 -> decodePcm16(bytes, dataOffset, dataSize, channels, bitsPerSample)
            3 -> decodeFloat32(bytes, dataOffset, dataSize, channels)
            else -> throw IllegalArgumentException("Unsupported WAV format: $audioFormat")
        }
        return WavData(samples, sampleRate)
    }

    private fun decodePcm16(
        bytes: ByteArray, offset: Int, size: Int, channels: Int, bits: Int
    ): FloatArray {
        require(bits == 16) { "Only 16-bit PCM supported, got $bits-bit" }
        val frames = size / 2 / channels
        val out = FloatArray(frames)
        val bb = ByteBuffer.wrap(bytes, offset, size)
            .order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        for (f in 0 until frames) {
            var sum = 0f
            for (c in 0 until channels) sum += bb.get() / 32768f
            out[f] = sum / channels
        }
        return out
    }

    private fun decodeFloat32(
        bytes: ByteArray, offset: Int, size: Int, channels: Int
    ): FloatArray {
        val frames = size / 4 / channels
        val out = FloatArray(frames)
        val bb = ByteBuffer.wrap(bytes, offset, size)
            .order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        for (f in 0 until frames) {
            var sum = 0f
            for (c in 0 until channels) sum += bb.get()
            out[f] = sum / channels
        }
        return out
    }

    /** Linear-interpolation resample to 16 kHz mono. */
    fun resampleTo16k(samples: FloatArray, fromRate: Int): FloatArray {
        if (fromRate == SAMPLE_RATE) return samples
        val ratio = fromRate.toDouble() / SAMPLE_RATE
        val outSize = (samples.size / ratio).toInt().coerceAtLeast(1)
        val out = FloatArray(outSize)
        for (i in out.indices) {
            val pos = i * ratio
            val lo = pos.toInt().coerceAtMost(samples.size - 1)
            val hi = (lo + 1).coerceAtMost(samples.size - 1)
            val frac = (pos - lo).toFloat()
            out[i] = samples[lo] * (1f - frac) + samples[hi] * frac
        }
        return out
    }

    private fun writeHeader(raf: RandomAccessFile, sampleRate: Int, dataBytes: Int) {
        val buf = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("RIFF".toByteArray(Charsets.US_ASCII))
        buf.putInt(36 + dataBytes)
        buf.put("WAVE".toByteArray(Charsets.US_ASCII))
        buf.put("fmt ".toByteArray(Charsets.US_ASCII))
        buf.putInt(16)
        buf.putShort(1) // PCM
        buf.putShort(1) // mono
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * 2) // byte rate
        buf.putShort(2) // block align
        buf.putShort(16) // bits per sample
        buf.put("data".toByteArray(Charsets.US_ASCII))
        buf.putInt(dataBytes)
        raf.write(buf.array())
    }
}

/**
 * Streaming WAV writer for [AudioRecorder]: writes a placeholder header,
 * appends PCM16 as it arrives, and patches the sizes on [close].
 */
class WavWriter(file: File, private val sampleRate: Int = WavFile.SAMPLE_RATE) {

    private val raf = RandomAccessFile(file, "rw")
    private var dataBytes = 0

    init {
        raf.setLength(0)
        raf.write(ByteArray(44)) // placeholder header, patched in close()
    }

    fun writeShorts(shorts: ShortArray, length: Int) {
        val bytes = ByteArray(length * 2)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            .asShortBuffer().put(shorts, 0, length)
        raf.write(bytes)
        dataBytes += length * 2
    }

    fun close() {
        raf.seek(0)
        val buf = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("RIFF".toByteArray(Charsets.US_ASCII))
        buf.putInt(36 + dataBytes)
        buf.put("WAVE".toByteArray(Charsets.US_ASCII))
        buf.put("fmt ".toByteArray(Charsets.US_ASCII))
        buf.putInt(16)
        buf.putShort(1)
        buf.putShort(1)
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * 2)
        buf.putShort(2)
        buf.putShort(16)
        buf.put("data".toByteArray(Charsets.US_ASCII))
        buf.putInt(dataBytes)
        raf.write(buf.array())
        raf.close()
    }
}
