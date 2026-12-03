plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

import org.jetbrains.kotlin.gradle.dsl.JvmTarget

android {
    namespace = "com.dharmin.voicechanger"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.dharmin.voicechanger"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }
    // No composeOptions block: from Kotlin 2.0 the Compose compiler
    // comes from the org.jetbrains.kotlin.plugin.compose plugin at the
    // same version as Kotlin. Setting kotlinCompilerExtensionVersion
    // manually fights the plugin.
}

// kotlinOptions.jvmTarget = "17" is an error in Kotlin 2.4 — the
// String-based DSL was removed. Use compilerOptions instead.
kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    // Compose BOM 2024.06.00 and the AndroidX versions below are copied
    // from the Aero app (same toolchain, builds green with compileSdk 34).
    // Do NOT bump to the latest BOM (2026.11.01) or latest core-ktx
    // (1.19.x): both require compileSdk 37 (and AGP 9 for core-ktx).
    val composeBom = platform("androidx.compose:compose-bom:2024.06.00")
    implementation(composeBom)
    androidTestImplementation(composeBom)

    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-ktx:1.9.2")
    implementation("androidx.activity:activity-compose:1.9.2")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.5")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.5")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")

    // ONNX Runtime Android, PINNED to 1.32.0 (latest on Maven Central,
    // published 2026-11-14). Do NOT float this version: the kNN-VC int8
    // graphs were verified against 1.32.0 in the Dec 2026 PC listening
    // test (ORT 1.32.0 CPU), and int8 numerics shift between ORT
    // versions, so a new ORT version must be re-listened to before
    // adopting.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")

    debugImplementation("androidx.compose.ui:ui-tooling")
}
