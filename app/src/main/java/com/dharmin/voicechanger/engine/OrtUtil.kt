package com.dharmin.voicechanger.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Small helpers over the ONNX Runtime Java API (ai.onnxruntime).
 *
 * ORT values are AutoCloseable (not Closeable), so Kotlin's `use` does not
 * apply — [useOrt] is the equivalent. All tensor reads go through
 * [readFloats] / [tensorShape] so callers never hardcode output shapes
 * (the ASR int8 graph, for example, returns 4 BN frames per call while
 * the fp32 graph returns 1).
 */

/** Equivalent of `use` for ORT's AutoCloseable values. */
internal inline fun <T : AutoCloseable, R> T.useOrt(block: (T) -> R): R {
    try {
        return block(this)
    } finally {
        close()
    }
}

internal fun floatTensor(env: OrtEnvironment, data: FloatArray, vararg shape: Long): OnnxTensor =
    OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)

internal fun longScalarTensor(env: OrtEnvironment, value: Long): OnnxTensor =
    OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(value)), longArrayOf())

internal fun readFloats(tensor: OnnxTensor): FloatArray {
    val buffer = tensor.floatBuffer
    val out = FloatArray(buffer.remaining())
    buffer.get(out)
    return out
}

internal fun tensorShape(tensor: OnnxTensor): LongArray =
    (tensor.info as TensorInfo).shape

internal fun newOrtSession(env: OrtEnvironment, modelFile: File, threads: Int): OrtSession {
    val options = OrtSession.SessionOptions()
    options.setIntraOpNumThreads(threads)
    options.setInterOpNumThreads(1)
    options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
    options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    return env.createSession(modelFile.absolutePath, options)
}
