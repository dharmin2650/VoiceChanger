package com.dharmin.voicechanger.audio

import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Records the microphone at 16 kHz mono straight to a WAV file.
 *
 * Runs on its own thread; [onElapsedSeconds] is called on that thread once
 * per second so the UI can show a timer. Recording stops itself at
 * [maxSeconds].
 */
class AudioRecorder(private val onElapsedSeconds: (Int) -> Unit = {}) {

    private var recorder: AudioRecord? = null
    private var writer: WavWriter? = null
    private var recordThread: Thread? = null
    private var outputFile: File? = null
    private val isRecording = AtomicBoolean(false)

    val running: Boolean get() = isRecording.get()

    /**
     * Start recording into [outputFile]. Returns false if the recorder
     * could not be created (mic busy / no permission).
     */
    fun start(outputFile: File, maxSeconds: Int = 60): Boolean {
        if (isRecording.get()) return false
        val minBuffer = AudioRecord.getMinBufferSize(
            WavFile.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuffer <= 0) return false
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            WavFile.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuffer * 2
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            return false
        }
        val writer = WavWriter(outputFile)
        this.recorder = recorder
        this.writer = writer
        this.outputFile = outputFile
        isRecording.set(true)
        recordThread = Thread({
            val shorts = ShortArray(2048)
            var totalSamples = 0
            var lastSecond = 0
            try {
                recorder.startRecording()
                while (isRecording.get()) {
                    val read = recorder.read(shorts, 0, shorts.size)
                    if (read < 0) break
                    if (read > 0) {
                        writer.writeShorts(shorts, read)
                        totalSamples += read
                        val second = totalSamples / WavFile.SAMPLE_RATE
                        if (second != lastSecond) {
                            lastSecond = second
                            onElapsedSeconds(second)
                        }
                        if (totalSamples >= maxSeconds * WavFile.SAMPLE_RATE) break
                    }
                }
            } catch (_: Exception) {
                // Mic released from another thread, or device error — stop.
            } finally {
                try { recorder.stop() } catch (_: Exception) { }
                recorder.release()
                try { writer.close() } catch (_: Exception) { }
                isRecording.set(false)
            }
        }, "VoiceChanger-Recorder").also { it.start() }
        return true
    }

    /**
     * Stop recording and return the recorded file. Returns the file even
     * when recording already stopped itself at [maxSeconds] — the file
     * is complete then. Returns null only when no recording was started.
     */
    fun stop(): File? {
        isRecording.set(false)
        recordThread?.join(2000)
        recordThread = null
        recorder = null
        writer = null
        val file = outputFile
        outputFile = null
        return file?.takeIf { it.exists() }
    }
}
