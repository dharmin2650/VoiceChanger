package com.dharmin.voicechanger.audio

import android.media.MediaPlayer
import java.io.File

/**
 * Tiny MediaPlayer wrapper for playing back WAV files (original and
 * converted recordings). One player at a time; [play] stops any current
 * playback first.
 */
class AudioPlayer {

    private var player: MediaPlayer? = null

    var onFinished: (() -> Unit)? = null

    val playing: Boolean get() = player?.isPlaying == true

    /** Play [file]. Returns false if playback could not start. */
    fun play(file: File): Boolean {
        stop()
        return try {
            val mp = MediaPlayer()
            mp.setDataSource(file.absolutePath)
            mp.setOnCompletionListener {
                onFinished?.invoke()
                stop()
            }
            mp.setOnErrorListener { _, _, _ ->
                onFinished?.invoke()
                stop()
                true
            }
            mp.prepare()
            mp.start()
            player = mp
            true
        } catch (_: Exception) {
            false
        }
    }

    fun stop() {
        try { player?.stop() } catch (_: Exception) { }
        try { player?.release() } catch (_: Exception) { }
        player = null
    }

    fun release() = stop()
}
