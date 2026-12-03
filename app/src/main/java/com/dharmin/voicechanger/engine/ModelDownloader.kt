package com.dharmin.voicechanger.engine

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * Downloads the kNN-VC model files on first run.
 *
 * Rules: Wi-Fi only (the download is ~128 MB), progress reported per
 * file, every file verified against its sha256 from the pinned manifest
 * before it is kept. Model binaries are never committed to the repo —
 * they live in the app's private files directory.
 *
 * The HiFi-GAN vocoder needs one extra step: the stock export is broken
 * (256x upsampling instead of the trained 320x — see [ModelFiles] and
 * [VocoderPatch]), so it is downloaded, sha-verified, repaired in place
 * to `hifigan_knnvc_q8_fixed320.onnx`, and the repaired file's sha256 is
 * verified before it is kept. The stock file is deleted afterwards.
 *
 * A download interrupted mid-file (e.g. the SSL read error seen on
 * Wi-Fi in Dec 2026) does NOT restart from zero: the partial .tmp
 * file is kept and the next attempt resumes from it with an HTTP
 * Range request, retrying up to 5 times with exponential backoff.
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

    /**
     * Bytes already on disk for [spec]: the finished file if it
     * exists at the expected size, otherwise its partial .tmp
     * download. A dest file at the wrong size counts as nothing —
     * it will be replaced, so counting it would push progress past
     * 100%. For a patched file (the vocoder), a downloaded stock file
     * or its partial .tmp also counts: the stock and repaired files
     * are the same byte length, so those bytes map 1:1 onto the
     * finished file.
     */
    private fun bytesOnDisk(spec: ModelFiles.ModelFile): Long {
        val dest = File(modelsDir, spec.name)
        if (dest.exists() && dest.length() == spec.sizeBytes) return dest.length()
        val stock = spec.stock
        if (stock != null) {
            val stockFile = File(modelsDir, stock.name)
            if (stockFile.exists() && stockFile.length() == stock.sizeBytes) {
                return stockFile.length()
            }
            val stockTemp = File(modelsDir, stock.name + ".tmp")
            if (stockTemp.exists()) return stockTemp.length()
        }
        val temp = File(modelsDir, spec.name + ".tmp")
        return if (temp.exists()) temp.length() else 0L
    }

    /** Bytes already downloaded (for the progress bar before starting). */
    fun downloadedBytes(): Long =
        ModelFiles.ALL.sumOf { spec -> bytesOnDisk(spec) }

    /**
     * Download every missing model file. [onProgress] gets
     * (downloadedBytes, totalBytes, currentFileName). Throws on any
     * failure; within a call a failed file is retried from its partial
     * .tmp, and the partial is kept even if all retries fail, so the
     * next manual retry resumes from it. Call from Dispatchers.IO.
     *
     * A file with a [ModelFiles.ModelFile.stock] is downloaded as its
     * stock file first and then patched into place (see
     * [downloadVocoder]).
     */
    fun downloadAll(onProgress: (Long, Long, String) -> Unit) {
        // Seed with bytes already on disk (finished files plus partial
        // .tmp files) so progress never jumps backwards on a resume.
        var done = downloadedBytes()
        for (spec in ModelFiles.ALL) {
            val dest = File(modelsDir, spec.name)
            dest.parentFile?.mkdirs()
            if (dest.exists() && dest.length() == spec.sizeBytes) {
                onProgress(done, ModelFiles.TOTAL_BYTES, spec.name)
                continue
            }
            val stock = spec.stock
            if (stock != null) {
                downloadVocoder(spec, stock) { chunk ->
                    done += chunk
                    onProgress(done, ModelFiles.TOTAL_BYTES, spec.name)
                }
            } else {
                downloadFile(spec.url, dest, spec.sha256) { chunk ->
                    done += chunk
                    onProgress(done, ModelFiles.TOTAL_BYTES, spec.name)
                }
            }
        }
    }

    /**
     * Download the stock vocoder, verify it, repair it with
     * [VocoderPatch], verify the repaired file, and delete the stock
     * file. [onBytes] reports the bytes written while downloading the
     * stock file (same byte length as the repaired file, so progress
     * accounting stays exact). A stock file already on disk at the
     * expected size is not re-downloaded — it goes straight to the
     * patch step.
     */
    private fun downloadVocoder(
        spec: ModelFiles.ModelFile,
        stock: ModelFiles.ModelFile,
        onBytes: (Long) -> Unit
    ) {
        val stockFile = File(modelsDir, stock.name)
        val fixedFile = File(modelsDir, spec.name)
        if (!(stockFile.exists() && stockFile.length() == stock.sizeBytes)) {
            downloadFile(stock.url, stockFile, stock.sha256, onBytes)
        }
        // The stock file may pre-date this run (downloaded but never
        // patched), so verify it again before trusting it as patch input.
        val stockSha = sha256Hex(stockFile)
        if (!stockSha.equals(stock.sha256, ignoreCase = true)) {
            stockFile.delete()
            throw IllegalStateException(
                "SHA-256 mismatch for ${stock.name}: " +
                    "expected ${stock.sha256}, got $stockSha"
            )
        }
        VocoderPatch.patchFile(stockFile, fixedFile)
        val fixedSha = sha256Hex(fixedFile)
        if (!fixedSha.equals(spec.sha256, ignoreCase = true)) {
            fixedFile.delete()
            throw IllegalStateException(
                "SHA-256 mismatch for repaired vocoder ${spec.name}: " +
                    "expected ${spec.sha256}, got $fixedSha"
            )
        }
        stockFile.delete()
    }

    /**
     * Delete the MeanVC2 model files left over from before the kNN-VC
     * swap (Dec 2026). The new engine cannot use them, and they occupy
     * ~461 MB. Safe to call repeatedly; missing files are ignored.
     * Call before checking whether models are present, so a phone that
     * already downloaded MeanVC2 does not keep the dead weight.
     */
    fun deleteLegacyMeanVc2Files() {
        val legacy = listOf(
            "fbank.onnx",
            "asr.int8.onnx",
            "dit.int8.onnx",
            "vocos.int8.onnx",
            "gtm.onnx",
            "speaker/speaker.int8.onnx"
        )
        for (name in legacy) {
            File(modelsDir, name).delete()
            File(modelsDir, "$name.tmp").delete()
        }
        // The old speaker directory is empty once its file is gone.
        File(modelsDir, "speaker").delete()
    }

    /**
     * Download one file, verifying sha256 when [expectedSha256] is given.
     * [onBytes] reports the bytes written in each chunk. If a partial
     * file has to be discarded (the server does not support resume, or
     * resumes from the wrong offset), [onBytes] is first called once
     * with the negative discarded byte count, so a caller tracking a
     * running total stays correct.
     *
     * On an [IOException] (including SSL errors) while connecting or
     * reading, the download is retried up to [MAX_ATTEMPTS] - 1 times
     * with exponential backoff, each time resuming from the bytes
     * already on disk. The partial .tmp is kept when the retries are
     * exhausted, so a later manual retry resumes from it; it is
     * deleted only on a sha256 mismatch, on interrupt, or when the
     * server rejects the resume.
     */
    fun downloadFile(
        url: String,
        dest: File,
        expectedSha256: String?,
        onBytes: (Long) -> Unit = {}
    ) {
        dest.parentFile?.mkdirs()
        val temp = File(dest.parentFile, dest.name + ".tmp")
        var lastError: IOException? = null
        for (attempt in 1..MAX_ATTEMPTS) {
            var connection: HttpURLConnection? = null
            var failed: IOException? = null
            try {
                val existing = if (temp.exists()) temp.length() else 0L
                connection = URL(url).openConnection() as HttpURLConnection
                connection.connectTimeout = 15_000
                connection.readTimeout = 60_000
                if (existing > 0L) {
                    connection.setRequestProperty("Range", "bytes=$existing-")
                }
                connection.connect()
                val code = connection.responseCode
                val append: Boolean
                when (code) {
                    HttpURLConnection.HTTP_OK -> {
                        // Server ignored the Range request (or none was
                        // sent): the partial file is useless, start over.
                        if (existing > 0L) {
                            temp.delete()
                            onBytes(-existing)
                        }
                        append = false
                    }
                    HttpURLConnection.HTTP_PARTIAL -> {
                        // Guard against a server resuming from the wrong
                        // offset: appending that would corrupt the file
                        // and only fail later at the sha check.
                        val contentRange =
                            connection.getHeaderField("Content-Range")
                        if (contentRange != null &&
                            !contentRange.startsWith("bytes $existing-")
                        ) {
                            temp.delete()
                            onBytes(-existing)
                            throw IOException(
                                "Server resumed $url from the wrong offset ($contentRange)"
                            )
                        }
                        append = true
                    }
                    416 -> { // HTTP 416 Requested Range Not Satisfiable (no such constant in HttpURLConnection)
                        // Our partial is past the end of the file
                        // (e.g. stale tmp): discard and restart cleanly.
                        if (existing > 0L) {
                            temp.delete()
                            onBytes(-existing)
                        }
                        throw IOException(
                            "Server rejected resume for $url: HTTP 416"
                        )
                    }
                    else -> throw IllegalStateException(
                        "Download failed for $url: HTTP $code"
                    )
                }
                FileOutputStream(temp, append).use { out ->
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
                    if (!actual.equals(expectedSha256, ignoreCase = true)) {
                        // A corrupt file must never be kept or resumed.
                        temp.delete()
                        dest.delete()
                        throw IllegalStateException(
                            "SHA-256 mismatch for ${dest.name}: " +
                                "expected $expectedSha256, got $actual"
                        )
                    }
                }
                if (!temp.renameTo(dest)) {
                    temp.copyTo(dest, overwrite = true)
                    temp.delete()
                }
                return
            } catch (e: IOException) {
                failed = e
            } finally {
                connection?.disconnect()
            }
            // Reached only when this attempt threw an IOException.
            lastError = failed
            if (attempt == MAX_ATTEMPTS) {
                // Keep the partial .tmp: the next manual "Retry
                // download" tap resumes from it instead of starting
                // this file from zero.
                throw failed ?: IOException("Download failed for $url")
            }
            try {
                Thread.sleep(BACKOFF_MS[attempt - 1])
            } catch (ie: InterruptedException) {
                Thread.currentThread().interrupt()
                temp.delete()
                throw IOException("Download interrupted for $url", ie)
            }
        }
        throw lastError ?: IOException("Download failed for $url")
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

    private companion object {
        /** Initial attempt + 5 retries. */
        const val MAX_ATTEMPTS = 6

        /** Backoff before retries 1-5: 2s, 4s, 8s, 16s, 32s. */
        val BACKOFF_MS = longArrayOf(2_000, 4_000, 8_000, 16_000, 32_000)
    }
}
