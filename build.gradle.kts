// Top-level build file.
// Toolchain — same stack as the user's Aero app, which builds green:
// AGP 8.8.2 + Gradle 8.14.4 + Kotlin 2.4.21 + Compose compiler plugin 2.4.21
// (same version as Kotlin).
// Note: Aero's own build file comment says Gradle 8.10.2; this project
// uses Gradle 8.14.4 per the build brief. AGP 8.8.2 accepts Gradle 8.10+.
plugins {
    id("com.android.application") version "8.8.2" apply false
    id("org.jetbrains.kotlin.android") version "2.4.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.21" apply false
}
