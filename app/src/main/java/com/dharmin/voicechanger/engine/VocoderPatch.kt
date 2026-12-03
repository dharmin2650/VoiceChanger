package com.dharmin.voicechanger.engine

import java.io.File

/**
 * Repairs the stock voiceclonnx kNN-VC HiFi-GAN export at download time.
 *
 * The defect (verified against upstream bshall/knn-vc and the ONNX graph):
 * the export builds the generator with upsample strides (8, 8, 2, 2) =
 * 256x, but the checkpoint was trained with upstream (10, 8, 2, 2) =
 * 320x, hop 320. The weights load silently (kernel sizes match; strides
 * are not weights), so the stock file turns 50 Hz WavLM frames into
 * 12.8 kHz-equivalent audio labelled 16 kHz: output 1.25x fast and
 * chipmunk-pitched (verified: 100 frames -> 25,600 samples instead of
 * 32,000). The stock file must never be shipped as-is.
 *
 * The repair restores the first ConvTranspose to the upstream geometry:
 * node "/ups.0/ConvTranspose", strides [8] -> [10], pads [6, 6] ->
 * [5, 5]. The weights are untouched (kernel 20 is already the upstream
 * kernel).
 *
 * Why patch bytes instead of downloading a fixed file: there is nowhere
 * to host a fixed file — the voiceclonnx repo only ships the broken
 * export, and this repo never commits model binaries (the GitHub API
 * used here cannot push binaries either). The patch is a minimal
 * protobuf walk that locates the one node by name and rewrites three
 * single-byte varints in place, so the file length never changes.
 *
 * The algorithm was validated in the sandbox before porting: the same
 * walk applied to the stock file produces a file byte-identical to the
 * repair done with the `onnx` library (sha256 3c7f8423…), the ONNX
 * checker passes, and 100 frames vocode to exactly 32,000 samples.
 * [KnnVcEngine] additionally runs that 100-frame shape check at load
 * time, so a bad patch can never silently reach a conversion.
 */
object VocoderPatch {

    const val TARGET_NODE = "/ups.0/ConvTranspose"

    /** Read [stockFile], apply the repair, write [fixedFile]. */
    fun patchFile(stockFile: File, fixedFile: File) {
        val patched = patchBytes(stockFile.readBytes())
        fixedFile.parentFile?.mkdirs()
        fixedFile.writeBytes(patched)
    }

    /**
     * Return a patched copy of the stock model bytes. Throws
     * [IllegalStateException] on any unexpected structure — a file that
     * does not look exactly like the pinned stock export is refused
     * rather than guessed at.
     */
    fun patchBytes(bytes: ByteArray): ByteArray {
        val patched = bytes.copyOf()
        var stridesPatched = 0
        var padsPatched = 0

        // ModelProto: field 7 is the graph.
        val graph = firstField(patched, 0, patched.size, 7, 2)
            ?: throw IllegalStateException("Vocoder model has no graph (field 7)")
        // GraphProto: field 1 repeats the nodes.
        forEachField(patched, graph.first, graph.second) { field, wire, start, end ->
            if (field != 1 || wire != 2) return@forEachField
            val nodeName = nodeName(patched, start, end) ?: return@forEachField
            if (nodeName != TARGET_NODE) return@forEachField
            // NodeProto: field 5 repeats the attributes.
            forEachField(patched, start, end) { attrField, attrWire, attrStart, attrEnd ->
                if (attrField != 5 || attrWire != 2) return@forEachField
                val attrName = attributeName(patched, attrStart, attrEnd)
                    ?: return@forEachField
                if (attrName != "strides" && attrName != "pads") return@forEachField
                val values = intValues(patched, attrStart, attrEnd)
                if (attrName == "strides") {
                    require(values.map { it.value } == listOf(8L)) {
                        "Expected $TARGET_NODE strides [8], got ${values.map { it.value }}"
                    }
                    val (value, offset, size) = values.single()
                    require(value == 8L && size == 1) {
                        "Strides varint is not a single byte — refusing to patch"
                    }
                    patched[offset] = 10
                    stridesPatched++
                } else {
                    require(values.map { it.value } == listOf(6L, 6L)) {
                        "Expected $TARGET_NODE pads [6, 6], got ${values.map { it.value }}"
                    }
                    for ((value, offset, size) in values) {
                        require(value == 6L && size == 1) {
                            "Pads varint is not a single byte — refusing to patch"
                        }
                        patched[offset] = 5
                    }
                    padsPatched++
                }
            }
        }
        require(stridesPatched == 1) {
            "Vocoder patch failed: strides patched $stridesPatched times, expected 1"
        }
        require(padsPatched == 1) {
            "Vocoder patch failed: pads patched $padsPatched times, expected 1"
        }
        return patched
    }

    // --- Minimal protobuf walk (no dependency; ONNX is protobuf) ---

    private data class FieldRange(val first: Int, val second: Int)

    private class Cursor(val bytes: ByteArray, var pos: Int, val end: Int) {
        /** Read one varint; returns (value, bytes consumed). */
        fun varint(): Pair<Long, Int> {
            var result = 0L
            var shift = 0
            val start = pos
            while (true) {
                require(pos < end) { "Truncated varint in vocoder model" }
                val b = bytes[pos++].toInt() and 0xFF
                result = result or ((b and 0x7F).toLong() shl shift)
                if (b and 0x80 == 0) return result to (pos - start)
                shift += 7
                require(shift < 64) { "Varint too long in vocoder model" }
            }
        }
    }

    /**
     * Walk every field in [start, end): [block] gets (field number, wire
     * type, value start, value end). Wire types 0 (varint), 1 (64-bit),
     * 2 (length-delimited) and 5 (32-bit) are supported; groups (3/4)
     * are refused — ONNX files do not use them.
     */
    private inline fun forEachField(
        bytes: ByteArray,
        start: Int,
        end: Int,
        block: (field: Int, wire: Int, valueStart: Int, valueEnd: Int) -> Unit
    ) {
        val cursor = Cursor(bytes, start, end)
        while (cursor.pos < end) {
            val (tag, _) = cursor.varint()
            val field = (tag shr 3).toInt()
            val wire = (tag and 7).toInt()
            when (wire) {
                0 -> {
                    val valueStart = cursor.pos
                    cursor.varint()
                    block(field, wire, valueStart, cursor.pos)
                }
                1 -> {
                    val valueStart = cursor.pos
                    cursor.pos += 8
                    require(cursor.pos <= end) { "Truncated 64-bit field" }
                    block(field, wire, valueStart, cursor.pos)
                }
                2 -> {
                    val (length, _) = cursor.varint()
                    val valueStart = cursor.pos
                    cursor.pos += length.toInt()
                    require(cursor.pos <= end) { "Truncated length-delimited field" }
                    block(field, wire, valueStart, cursor.pos)
                }
                5 -> {
                    val valueStart = cursor.pos
                    cursor.pos += 4
                    require(cursor.pos <= end) { "Truncated 32-bit field" }
                    block(field, wire, valueStart, cursor.pos)
                }
                else -> throw IllegalStateException(
                    "Unsupported protobuf wire type $wire in vocoder model"
                )
            }
        }
    }

    private fun firstField(
        bytes: ByteArray, start: Int, end: Int, wantField: Int, wantWire: Int
    ): FieldRange? {
        var found: FieldRange? = null
        forEachField(bytes, start, end) { field, wire, valueStart, valueEnd ->
            if (found == null && field == wantField && wire == wantWire) {
                found = FieldRange(valueStart, valueEnd)
            }
        }
        return found
    }

    /** NodeProto field 3 (name), as a string, or null when absent. */
    private fun nodeName(bytes: ByteArray, start: Int, end: Int): String? {
        var name: String? = null
        forEachField(bytes, start, end) { field, wire, valueStart, valueEnd ->
            if (field == 3 && wire == 2) {
                name = bytes.decodeToString(valueStart, valueEnd)
            }
        }
        return name
    }

    /** AttributeProto field 1 (name), as a string, or null when absent. */
    private fun attributeName(bytes: ByteArray, start: Int, end: Int): String? {
        var name: String? = null
        forEachField(bytes, start, end) { field, wire, valueStart, valueEnd ->
            if (field == 1 && wire == 2) {
                name = bytes.decodeToString(valueStart, valueEnd)
            }
        }
        return name
    }

    private data class IntValue(val value: Long, val offset: Int, val size: Int)

    /**
     * All field-8 ("ints") values of an AttributeProto, in order, with
     * each value's byte offset and encoded size. Handles both encodings:
     * unpacked varints (wire type 0, one per occurrence — what this
     * export uses) and packed blobs (wire type 2).
     */
    private fun intValues(bytes: ByteArray, start: Int, end: Int): List<IntValue> {
        val out = ArrayList<IntValue>()
        forEachField(bytes, start, end) { field, wire, valueStart, valueEnd ->
            if (field != 8) return@forEachField
            when (wire) {
                0 -> {
                    val cursor = Cursor(bytes, valueStart, valueEnd)
                    val (value, size) = cursor.varint()
                    out.add(IntValue(value, valueStart, size))
                }
                2 -> {
                    val cursor = Cursor(bytes, valueStart, valueEnd)
                    while (cursor.pos < valueEnd) {
                        val offset = cursor.pos
                        val (value, size) = cursor.varint()
                        out.add(IntValue(value, offset, size))
                    }
                }
                else -> throw IllegalStateException(
                    "Unexpected wire type $wire for attribute ints"
                )
            }
        }
        return out
    }
}
