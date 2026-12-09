package com.dharmin.voicechanger.ui

import android.app.Application
import android.content.ContentValues
import android.content.Intent
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.dharmin.voicechanger.audio.AudioPlayer
import com.dharmin.voicechanger.audio.AudioRecorder
import com.dharmin.voicechanger.audio.WavFile
import com.dharmin.voicechanger.engine.KnnVcEngine
import com.dharmin.voicechanger.engine.ModelDownloader
import com.dharmin.voicechanger.engine.ModelFiles
import com.dharmin.voicechanger.engine.TargetGender
import com.dharmin.voicechanger.engine.VoiceReferences
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

enum class ModelsState {
    Checking, NotDownloaded, Downloading, Ready, Error, NeedsWifi
}

enum class VoiceStatus {
    None, Ready, Working, Error
}

enum class RecordingPurpose {
    Normal, MaleReference
}

data class UiState(
    val modelsState: ModelsState = ModelsState.Checking,
    val modelsProgress: Float = 0f,
    val modelsCurrentFile: String = "",
    val femaleStatus: VoiceStatus = VoiceStatus.None,
    val femaleLabel: String = "",
    val maleStatus: VoiceStatus = VoiceStatus.None,
    val maleLabel: String = "",
    val recordingSeconds: Int = 0,
    val isRecording: Boolean = false,
    val recordingPurpose: RecordingPurpose = RecordingPurpose.Normal,
    val originalFile: File? = null,
    val originalSeconds: Int = 0,
    val targetGender: TargetGender = TargetGender.FEMALE,
    val converting: Boolean = false,
    val convertProgress: Float = 0f,
    val convertedFile: File? = null,
    val playingFile: File? = null,
    val status: String = ""
)

class VoiceChangerViewModel(application: Application) : AndroidViewModel(application) {

    private val context = application.applicationContext
    private val downloader = ModelDownloader(context)
    private val engine = KnnVcEngine(downloader.modelsDir)
    private val references = VoiceReferences(context, engine)
    // The tick callback runs on the recorder thread; updating a
    // StateFlow from there is thread-safe.
    private val recorder = AudioRecorder { seconds ->
        _uiState.update { it.copy(recordingSeconds = seconds) }
    }
    private val player = AudioPlayer()

    private val _uiState = MutableStateFlow(UiState())
    val uiState: StateFlow<UiState> = _uiState.asStateFlow()

    private var recordingJob: Job? = null

    init {
        player.onFinished = {
            _uiState.update { it.copy(playingFile = null) }
        }
        refreshReferenceStatuses()
        checkModels()
    }

    override fun onCleared() {
        super.onCleared()
        recordingJob?.cancel()
        try {
            recorder.stop()
        } catch (e: Exception) {
            // Best effort: the app is going away.
        }
        player.release()
        engine.close()
    }

    // --- Models ---

    private fun checkModels() {
        viewModelScope.launch(Dispatchers.IO) {
            // Drop the dead MeanVC2 files (~461 MB) left over from before
            // the kNN-VC swap, before deciding what still needs downloading.
            downloader.deleteLegacyMeanVc2Files()
            // Drop the pre-fine-tune stock vocoder files (~52 MB): the
            // engine now loads only the fine-tuned vocoder, so a phone
            // that already downloaded the stock one must fetch the new
            // file instead of reporting the models as present.
            downloader.deleteLegacyVocoderFiles()
            val present = downloader.allModelsPresent()
            _uiState.update {
                it.copy(
                    modelsState = if (present) ModelsState.Ready else ModelsState.NotDownloaded,
                    modelsProgress = if (present) {
                        1f
                    } else {
                        downloader.downloadedBytes().toFloat() / ModelFiles.TOTAL_BYTES
                    }
                )
            }
        }
    }

    fun downloadModels() {
        if (!downloader.isOnWifi()) {
            _uiState.update {
                it.copy(
                    modelsState = ModelsState.NeedsWifi,
                    status = "Connect to Wi-Fi to download the models (~168 MB)."
                )
            }
            return
        }
        _uiState.update {
            it.copy(
                modelsState = ModelsState.Downloading,
                modelsProgress = 0f,
                status = "Downloading models…"
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                downloader.downloadAll { done, total, file ->
                    _uiState.update {
                        it.copy(
                            modelsProgress = done.toFloat() / total,
                            modelsCurrentFile = file
                        )
                    }
                }
                _uiState.update {
                    it.copy(
                        modelsState = ModelsState.Ready,
                        modelsProgress = 1f,
                        status = "Models ready."
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        modelsState = ModelsState.Error,
                        status = "Download failed: ${e.message}"
                    )
                }
            }
        }
    }

    // --- Recording ---

    fun startRecording(purpose: RecordingPurpose = RecordingPurpose.Normal) {
        if (_uiState.value.isRecording) return
        if (purpose == RecordingPurpose.MaleReference &&
            _uiState.value.modelsState != ModelsState.Ready
        ) {
            _uiState.update {
                it.copy(status = "Download the models first — the Male reference needs the voice models.")
            }
            return
        }
        val file = File(
            context.filesDir,
            if (purpose == RecordingPurpose.MaleReference) {
                "male_reference.wav"
            } else {
                "original.wav"
            }
        )
        val maxSeconds = if (purpose == RecordingPurpose.MaleReference) 20 else 60
        val started = recorder.start(file, maxSeconds)
        if (!started) {
            _uiState.update {
                it.copy(status = "Could not start recording — mic busy or no permission.")
            }
            return
        }
        _uiState.update {
            it.copy(
                isRecording = true,
                recordingSeconds = 0,
                recordingPurpose = purpose,
                status = "Recording… tap Stop when done."
            )
        }
        recordingJob = viewModelScope.launch {
            delay(maxSeconds * 1000L)
            if (_uiState.value.isRecording) stopRecording()
        }
    }

    fun stopRecording() {
        recordingJob?.cancel()
        recordingJob = null
        val purpose = _uiState.value.recordingPurpose
        val file = recorder.stop()
        _uiState.update { it.copy(isRecording = false) }
        if (file == null || !file.exists()) {
            _uiState.update { it.copy(status = "No recording saved.") }
            return
        }
        when (purpose) {
            RecordingPurpose.Normal -> {
                val wav = WavFile.read(file)
                val seconds = wav.samples.size / KnnVcEngine.SAMPLE_RATE
                _uiState.update {
                    it.copy(
                        originalFile = file,
                        originalSeconds = seconds,
                        convertedFile = null,
                        status = "Recorded ${seconds}s. Pick a voice and tap Convert."
                    )
                }
            }
            RecordingPurpose.MaleReference -> {
                _uiState.update {
                    it.copy(
                        maleStatus = VoiceStatus.Working,
                        status = "Building your voice bank…"
                    )
                }
                viewModelScope.launch(Dispatchers.Default) {
                    try {
                        references.setMaleFromRecording(file)
                        refreshReferenceStatuses()
                        _uiState.update {
                            it.copy(status = "Male reference saved — your voice.")
                        }
                    } catch (e: Exception) {
                        _uiState.update {
                            it.copy(
                                maleStatus = VoiceStatus.Error,
                                status = "Could not use this recording: ${e.message}"
                            )
                        }
                    }
                }
            }
        }
    }

    // --- Conversion ---

    fun setTargetGender(gender: TargetGender) {
        _uiState.update { it.copy(targetGender = gender) }
    }

    fun convert() {
        val state = _uiState.value
        val original = state.originalFile
        if (original == null) {
            _uiState.update { it.copy(status = "Record something first.") }
            return
        }
        if (state.modelsState != ModelsState.Ready) {
            _uiState.update { it.copy(status = "Download the models first.") }
            return
        }
        val bank = when (state.targetGender) {
            TargetGender.FEMALE -> references.femaleBank()
            TargetGender.MALE -> references.maleBank()
        }
        if (bank == null) {
            _uiState.update {
                it.copy(
                    status = if (state.targetGender == TargetGender.FEMALE) {
                        "Set a Female reference first (Voice setup below)."
                    } else {
                        "Record your Male reference first (Voice setup below)."
                    }
                )
            }
            return
        }
        _uiState.update {
            it.copy(converting = true, convertProgress = 0f, status = "Converting…")
        }
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val samples = withContext(Dispatchers.IO) {
                    WavFile.read(original).samples
                }
                val converted = engine.convert(samples, bank) { progress ->
                    _uiState.update { it.copy(convertProgress = progress) }
                }
                val outFile = File(context.filesDir, "converted.wav")
                withContext(Dispatchers.IO) {
                    WavFile.write(outFile, converted, KnnVcEngine.SAMPLE_RATE)
                }
                _uiState.update {
                    it.copy(
                        converting = false,
                        convertProgress = 1f,
                        convertedFile = outFile,
                        status = "Done — tap Play converted to hear it."
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(converting = false, status = "Conversion failed: ${e.message}")
                }
            }
        }
    }

    // --- Playback ---

    fun playOriginal() {
        playFile(_uiState.value.originalFile, "original")
    }

    fun playConverted() {
        playFile(_uiState.value.convertedFile, "converted")
    }

    fun stopPlayback() {
        player.stop()
        _uiState.update { it.copy(playingFile = null) }
    }

    private fun playFile(file: File?, label: String) {
        if (file == null) return
        if (_uiState.value.playingFile == file) {
            stopPlayback()
            return
        }
        if (player.play(file)) {
            _uiState.update { it.copy(playingFile = file) }
        } else {
            _uiState.update { it.copy(status = "Could not play $label.") }
        }
    }

    // --- Share ---

    /**
     * Copy the converted WAV into shared storage (Music) and build a
     * share Intent for it. Returns null when there is nothing to share.
     */
    suspend fun shareConverted(): Intent? = withContext(Dispatchers.IO) {
        val file = _uiState.value.convertedFile ?: return@withContext null
        val values = ContentValues().apply {
            put(
                MediaStore.MediaColumns.DISPLAY_NAME,
                "voicechanger_${System.currentTimeMillis()}.wav"
            )
            put(MediaStore.MediaColumns.MIME_TYPE, "audio/wav")
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_MUSIC)
        }
        val uri = context.contentResolver.insert(
            MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, values
        ) ?: return@withContext null
        context.contentResolver.openOutputStream(uri)?.use { out ->
            file.inputStream().use { input -> input.copyTo(out) }
        } ?: return@withContext null
        Intent(Intent.ACTION_SEND).apply {
            type = "audio/wav"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }

    // --- Voice setup ---

    fun setCustomReference(gender: TargetGender, uri: Uri) {
        if (_uiState.value.modelsState != ModelsState.Ready) {
            _uiState.update {
                it.copy(status = "Download the models first — a reference needs the voice models.")
            }
            return
        }
        _uiState.update {
            if (gender == TargetGender.FEMALE) {
                it.copy(
                    femaleStatus = VoiceStatus.Working,
                    status = "Building the Female voice bank… (one-time)"
                )
            } else {
                it.copy(
                    maleStatus = VoiceStatus.Working,
                    status = "Building the Male voice bank… (one-time)"
                )
            }
        }
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val label = displayNameFor(uri) ?: "Custom voice"
                references.setCustomReference(gender, uri, label)
                refreshReferenceStatuses()
                _uiState.update { it.copy(status = "Reference saved: $label") }
            } catch (e: Exception) {
                _uiState.update {
                    if (gender == TargetGender.FEMALE) {
                        it.copy(
                            femaleStatus = VoiceStatus.Error,
                            status = "Could not use this clip: ${e.message}"
                        )
                    } else {
                        it.copy(
                            maleStatus = VoiceStatus.Error,
                            status = "Could not use this clip: ${e.message}"
                        )
                    }
                }
            }
        }
    }

    fun useFallbackFemale() {
        if (_uiState.value.modelsState != ModelsState.Ready) {
            _uiState.update {
                it.copy(status = "Download the models first — the built-in voice needs the voice models.")
            }
            return
        }
        _uiState.update {
            it.copy(
                femaleStatus = VoiceStatus.Working,
                status = "Setting up the built-in Female voice…"
            )
        }
        viewModelScope.launch(Dispatchers.Default) {
            try {
                references.ensureFallbackFemale()
                refreshReferenceStatuses()
                _uiState.update { it.copy(status = "Built-in Female voice ready.") }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        femaleStatus = VoiceStatus.Error,
                        status = "Could not set up the built-in voice: ${e.message}"
                    )
                }
            }
        }
    }

    fun clearReference(gender: TargetGender) {
        references.clearReference(gender)
        refreshReferenceStatuses()
        _uiState.update { it.copy(status = "Reference cleared.") }
    }

    private fun refreshReferenceStatuses() {
        _uiState.update {
            it.copy(
                femaleStatus = if (references.hasFemaleReference()) {
                    VoiceStatus.Ready
                } else {
                    VoiceStatus.None
                },
                femaleLabel = references.femaleLabel(),
                maleStatus = if (references.hasMaleReference()) {
                    VoiceStatus.Ready
                } else {
                    VoiceStatus.None
                },
                maleLabel = references.maleLabel()
            )
        }
    }

    private fun displayNameFor(uri: Uri): String? {
        return try {
            context.contentResolver.query(
                uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null
            )?.use { cursor ->
                if (cursor.moveToFirst()) cursor.getString(0) else null
            }
        } catch (e: Exception) {
            null
        }
    }
}
