package com.dharmin.voicechanger

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.material3.MaterialTheme
import androidx.core.content.ContextCompat
import com.dharmin.voicechanger.engine.TargetGender
import com.dharmin.voicechanger.ui.RecordingPurpose
import com.dharmin.voicechanger.ui.VoiceChangerScreen
import com.dharmin.voicechanger.ui.VoiceChangerViewModel

class MainActivity : ComponentActivity() {

    private val viewModel: VoiceChangerViewModel by viewModels()

    private var pendingRecordAction: (() -> Unit)? = null

    private val recordPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) pendingRecordAction?.invoke()
            pendingRecordAction = null
        }

    private var pendingGender = TargetGender.FEMALE

    private val pickAudioLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) viewModel.setCustomReference(pendingGender, uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                VoiceChangerScreen(
                    viewModel = viewModel,
                    onRecordClick = {
                        withRecordPermission {
                            viewModel.startRecording(RecordingPurpose.Normal)
                        }
                    },
                    onRecordMaleReferenceClick = {
                        withRecordPermission {
                            viewModel.startRecording(RecordingPurpose.MaleReference)
                        }
                    },
                    onPickReference = { gender ->
                        pendingGender = gender
                        pickAudioLauncher.launch(arrayOf("audio/*"))
                    },
                    onShareConverted = { intent ->
                        startActivity(Intent.createChooser(intent, "Share converted voice"))
                    }
                )
            }
        }
    }

    private fun withRecordPermission(action: () -> Unit) {
        if (
            ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
        ) {
            action()
        } else {
            pendingRecordAction = action
            recordPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }
}
