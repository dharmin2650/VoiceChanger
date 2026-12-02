package com.dharmin.voicechanger.engine

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * Downloads the MeanVC2 model files on first run.
 *
 * Rules: Wi-Fi only (the download is ~461 MB, almost all of it the
 * speaker encoder), progress reported per file, every file verified
 * against its sha256 from the pinned manifest before it is kept.
 * Model binaries are never committed to the repo — they live in the
 * app's private files directory.
 */
class ModelDownloader(private val context: Context) {

    val modelsDir: File
        get() = File(context.filesDir, "models").apply { mkdirs() }

    fun isOnWifi(): Boolean {
        val manager =
            context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val capabilities = manager.getNetworkCapabilities(manager.activeNetwork)
            ?: return false
        return capabilities.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
    }

    /** True when every model file exists with the expected size. */
    fun allModelsPresent(): Boolean =
        ModelFiles.ALL.all { spec ->
            val file = File(modelsDir, spec.name)
            file.exists() && file.length() == spec.sizeBytes
        }

    /** Bytes already downloaded (for the progress bar before starting). */
    fun downloadedBytes(): Long =
        ModelFiles.ALL.sumOf { spec ->
            val file = File(modelsDir, spec.name)
            if (file.exists()) file.length() else 0L
        }

    /**
     * Download every missing model file. [onProgress] gets
     * (downloadedBytes, totalBytes, currentFileName). Throws on any
     * failure; a failed file is deleted so the next run retries it.
     * Call from Dispatchers.IO.
     */
    fun downloadAll(onProgress: (Long, Long, String) -> Unit) {
        var done = downloadedBytes()
        for (spec in ModelFiles.ALL) {
            val dest = File(modelsDir, spec.name)
            dest.parentFile?.mkdirs()
            if (dest.exists() && dest.length() == spec.sizeBytes) {
                onProgress(done, ModelFiles.TOTAL_BYTES, spec.name)
                continue
            }
            downloadFile(spec.url, dest, spec.sha256) { chunk ->
                done += chunk
                onProgress(done, ModelFiles.TOTAL_BYTES, spec.name)
            }
        }
    }

    /**
     * Download one file, verifying sha256 when [expectedSha256] is given.
     * [onBytes] reports the bytes written in each chunk.
     */
    fun downloadFile(
        url: String,
        dest: File,
        expectedSha256: String?,
        onBytes: (Long) -> Unit = {}
    ) {
        dest.parentFile?.mkdirs()
        val temp = File(dest.parentFile, dest.name + ".tmp")
        var connection: HttpURLConnection? = null
        try {
            connection = URL(url).openConnection() as HttpURLConnection
            connection.connectTimeout = 15_000
            connection.readTimeout = 30_000
            connection.connect()
            require(connection.responseCode == HttpURLConnection.HTTP_OK) {
                "Download failed for $url: HTTP ${connection.responseCode}"
            }
            FileOutputStream(temp).use { out ->
                val buffer = ByteArray(64 * 1024)
                var read: Int
                val input = connection.inputStream
                while (input.read(buffer).also { read = it } != -1) {
                    out.write(buffer, 0, read)
                    onBytes(read.toLong())
                }
            }
            if (expectedSha256 != null) {
                val actual = sha256Hex(temp)
                require(actual.equals(expectedSha256, ignoreCase = true)) {
                    "SHA-256 mismatch for ${dest.name}: expected $expectedSha256, got $actual"
                }
            }
            if (!temp.renameTo(dest)) {
                temp.copyTo(dest, overwrite = true)
                temp.delete()
            }
        } finally {
            connection?.disconnect()
            // On success the temp file was already renamed/copied into
            // place above, so it no longer exists here. On failure it
            // holds a partial download — delete it, never promote it.
            if (temp.exists()) temp.delete()
        }
    }

    fun sha256Hex(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(64 * 1024)
            var read: Int
            while (input.read(buffer).also { read = it } != -1) {
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
