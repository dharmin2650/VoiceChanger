package com.dharmin.voicechanger.ui

import android.content.Intent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.dharmin.voicechanger.engine.TargetGender
import kotlinx.coroutines.launch

/**
 * Step 1 UI: record, pick a target voice, convert, play, share.
 * Voice setup lives at the bottom: pick a custom reference clip
 * (.opus / .m4a / .wav) or use the built-in public-domain female voice.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VoiceChangerScreen(
    viewModel: VoiceChangerViewModel,
    onRecordClick: () -> Unit,
    onRecordMaleReferenceClick: () -> Unit,
    onPickReference: (TargetGender) -> Unit,
    onShareConverted: (Intent) -> Unit,
    modifier: Modifier = Modifier
) {
    val state by viewModel.uiState.collectAsState()
    val scope = rememberCoroutineScope()

    Scaffold(
        topBar = { TopAppBar(title = { Text("VoiceChanger") }) }
    ) { padding ->
        Column(
            modifier = modifier
                .fillMaxSize()
                .padding(padding)
                .padding(16.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (state.status.isNotEmpty()) {
                Text(state.status, style = MaterialTheme.typography.bodyMedium)
            }

            // --- Models ---
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text("Models", style = MaterialTheme.typography.titleMedium)
                    when (state.modelsState) {
                        ModelsState.Ready -> {
                            Text("Models ready.")
                        }
                        ModelsState.Downloading -> {
                            LinearProgressIndicator(
                                progress = { state.modelsProgress },
                                modifier = Modifier.fillMaxWidth()
                            )
                            Text(
                                "Downloading ${state.modelsCurrentFile} — " +
                                    "${(state.modelsProgress * 100).toInt()}%"
                            )
                        }
                        ModelsState.NotDownloaded -> {
                            Text("Models not downloaded yet (~128 MB, Wi-Fi only).")
                            Button(onClick = { viewModel.downloadModels() }) {
                                Text("Download models")
                            }
                        }
                        ModelsState.NeedsWifi -> {
                            Text("Connect to Wi-Fi to download the models (~128 MB).")
                            Button(onClick = { viewModel.downloadModels() }) {
                                Text("Retry download")
                            }
                        }
                        ModelsState.Error -> {
                            Text("Download failed. Check your connection and retry.")
                            Button(onClick = { viewModel.downloadModels() }) {
                                Text("Retry download")
                            }
                        }
                        ModelsState.Checking -> {
                            CircularProgressIndicator()
                        }
                    }
                }
            }

            // --- Record ---
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text("1. Record", style = MaterialTheme.typography.titleMedium)
                    if (state.isRecording) {
                        Text("Recording… ${state.recordingSeconds}s (max 60s)")
                        Button(onClick = { viewModel.stopRecording() }) {
                            Text("Stop")
                        }
                    } else {
                        Button(onClick = onRecordClick) {
                            Text("Record")
                        }
                    }
                    if (state.originalFile != null) {
                        Text("Original: ${state.originalSeconds}s")
                        OutlinedButton(onClick = { viewModel.playOriginal() }) {
                            Text(
                                if (state.playingFile == state.originalFile) {
                                    "Stop playing"
                                } else {
                                    "Play original"
                                }
                            )
                        }
                    }
                }
            }

            // --- Convert ---
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text("2. Convert", style = MaterialTheme.typography.titleMedium)
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        RadioButton(
                            selected = state.targetGender == TargetGender.FEMALE,
                            onClick = { viewModel.setTargetGender(TargetGender.FEMALE) }
                        )
                        Text("Female")
                        RadioButton(
                            selected = state.targetGender == TargetGender.MALE,
                            onClick = { viewModel.setTargetGender(TargetGender.MALE) }
                        )
                        Text("Male")
                    }
                    Button(
                        onClick = { viewModel.convert() },
                        enabled = !state.converting && state.originalFile != null
                    ) {
                        Text("Convert")
                    }
                    if (state.converting) {
                        LinearProgressIndicator(
                            progress = { state.convertProgress },
                            modifier = Modifier.fillMaxWidth()
                        )
                        Text("Converting… ${(state.convertProgress * 100).toInt()}%")
                    }
                    if (state.convertedFile != null) {
                        OutlinedButton(onClick = { viewModel.playConverted() }) {
                            Text(
                                if (state.playingFile == state.convertedFile) {
                                    "Stop playing"
                                } else {
                                    "Play converted"
                                }
                            )
                        }
                        OutlinedButton(
                            onClick = {
                                scope.launch {
                                    val intent = viewModel.shareConverted()
                                    if (intent != null) onShareConverted(intent)
                                }
                            }
                        ) {
                            Text("Share converted")
                        }
                    }
                }
            }

            // --- Voice setup ---
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text("Voice setup", style = MaterialTheme.typography.titleMedium)
                    Text(
                        "Female: " + when (state.femaleStatus) {
                            VoiceStatus.Ready -> "ready — ${state.femaleLabel}"
                            VoiceStatus.Working -> "working…"
                            VoiceStatus.Error -> "error — try again"
                            VoiceStatus.None -> "not set"
                        }
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            onClick = { onPickReference(TargetGender.FEMALE) },
                            enabled = state.femaleStatus != VoiceStatus.Working
                        ) {
                            Text("Pick a clip")
                        }
                        OutlinedButton(
                            onClick = { viewModel.useFallbackFemale() },
                            enabled = state.femaleStatus != VoiceStatus.Working &&
                                state.femaleStatus != VoiceStatus.Ready
                        ) {
                            Text("Use built-in voice")
                        }
                        OutlinedButton(
                            onClick = { viewModel.clearReference(TargetGender.FEMALE) },
                            enabled = state.femaleStatus == VoiceStatus.Ready
                        ) {
                            Text("Clear")
                        }
                    }
                    Text(
                        "Male: " + when (state.maleStatus) {
                            VoiceStatus.Ready -> "ready — ${state.maleLabel}"
                            VoiceStatus.Working -> "working…"
                            VoiceStatus.Error -> "error — try again"
                            VoiceStatus.None -> "not set"
                        }
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            onClick = onRecordMaleReferenceClick,
                            enabled = state.maleStatus != VoiceStatus.Working &&
                                !state.isRecording
                        ) {
                            Text("Record my voice")
                        }
                        OutlinedButton(
                            onClick = { onPickReference(TargetGender.MALE) },
                            enabled = state.maleStatus != VoiceStatus.Working
                        ) {
                            Text("Pick a clip")
                        }
                        OutlinedButton(
                            onClick = { viewModel.clearReference(TargetGender.MALE) },
                            enabled = state.maleStatus == VoiceStatus.Ready
                        ) {
                            Text("Clear")
                        }
                    }
                    Text(
                        "Reference voices must be used only with the speaker's " +
                            "consent, never to impersonate someone.",
                        style = MaterialTheme.typography.bodySmall
                    )
                }
            }
        }
    }
}
