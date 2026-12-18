package com.clashai.app

import android.content.res.AssetManager
import android.media.Image
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal data class ArenaDetection(
    val name: String,
    val category: String,
    val confidence: Float,
    val arenaX: Float,
    val arenaY: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val side: String = "unknown"
)

/**
 * One local YOLO detector for the full arena. It returns real object boxes,
 * then the service separates troop and spell detections for their own tracking.
 */
internal class OnnxArenaDetector(
    private val assets: AssetManager,
    private val modelCacheDirectory: File,
    private val cardDatabase: CardDatabase
) : AutoCloseable {
    companion object {
        private const val INPUT_SIZE = 800
        private const val CANDIDATE_COUNT = 13125
        private const val EXPECTED_MODEL_SIZE = 45_105_647L
        private const val CONFIDENCE_THRESHOLD = 0.25f
        private const val NMS_IOU_THRESHOLD = 0.55f
        private const val MAX_DETECTIONS = 40
    }

    private data class Geometry(
        val data: FloatArray,
        val resizedWidth: Int,
        val resizedHeight: Int,
        val padLeft: Int,
        val padTop: Int
    )

    private val environment = OrtEnvironment.getEnvironment()
    private val labels = assets.open("card_labels.txt").bufferedReader(Charsets.UTF_8).useLines { lines ->
        lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
    }
    private val inputData = FloatArray(3 * INPUT_SIZE * INPUT_SIZE)
    private val session: OrtSession
    private val inputName: String
    private val outputName: String

    init {
        require(labels.size == 187) { "Arena model labels mismatch: expected 187, found ${labels.size}." }
        require(labels.toSet().size == labels.size) { "Arena model labels contain duplicate names." }
        require(labels.any { cardDatabase.classifyModelLabel(it) == "troop" }) {
            "The supplied card catalog does not map any model labels to troops."
        }
        val modelFile = materializeModel()
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val createdSession = try {
            environment.createSession(modelFile.absolutePath, options)
        } finally {
            options.close()
        }
        try {
            require(createdSession.inputNames.size == 1 && createdSession.outputNames.size == 1) {
                "187-class ONNX model must expose one input and one output."
            }
            val input = createdSession.inputInfo[createdSession.inputNames.first()]?.info as? TensorInfo
                ?: error("187-class ONNX model input is not a tensor.")
            val output = createdSession.outputInfo[createdSession.outputNames.first()]?.info as? TensorInfo
                ?: error("187-class ONNX model output is not a tensor.")
            require(input.type == OnnxJavaType.FLOAT &&
                input.shape.contentEquals(longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()))
            ) {
                "187-class model input mismatch: ${input.type} ${input.shape.contentToString()}."
            }
            require(output.type == OnnxJavaType.FLOAT &&
                output.shape.contentEquals(longArrayOf(1, 191, CANDIDATE_COUNT.toLong()))
            ) {
                "187-class model output mismatch: ${output.type} ${output.shape.contentToString()}."
            }
        } catch (exception: Exception) {
            createdSession.close()
            throw exception
        }
        session = createdSession
        inputName = session.inputNames.first()
        outputName = session.outputNames.first()
    }

    private fun materializeModel(): File {
        if (!modelCacheDirectory.exists() && !modelCacheDirectory.mkdirs()) {
            error("Could not create the local model directory.")
        }
        val target = File(modelCacheDirectory, "clash_v10_best.onnx")
        if (target.isFile && target.length() == EXPECTED_MODEL_SIZE) return target
        if (target.exists() && !target.delete()) {
            error("Could not replace the incomplete local 187-class model.")
        }
        val temporary = File(modelCacheDirectory, "clash_v10_best.onnx.part")
        if (temporary.exists() && !temporary.delete()) {
            error("Could not remove the incomplete model copy.")
        }
        assets.open("clash_v10_best.onnx").use { input ->
            temporary.outputStream().buffered().use { output -> input.copyTo(output) }
        }
        require(temporary.length() == EXPECTED_MODEL_SIZE) {
            "187-class model asset has the wrong size: ${temporary.length()} bytes."
        }
        require(temporary.renameTo(target)) { "Could not finalize the local ONNX model copy." }
        return target
    }

    @Synchronized
    fun detect(image: Image): List<ArenaDetection> {
        val geometry = preprocess(image)
        val inputTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(geometry.data),
            longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        )
        try {
            session.run(mapOf(inputName to inputTensor)).use { outputs ->
                val tensor = outputs.get(outputName).orElseThrow {
                    IllegalStateException("187-class ONNX output tensor is missing.")
                } as? OnnxTensor ?: error("187-class ONNX output is not a tensor.")
                val output = tensor.floatBuffer
                val expected = 191 * CANDIDATE_COUNT
                require(output.capacity() == expected) {
                    "Arena model output mismatch: expected $expected values, got ${output.capacity()}."
                }
                return decode(output, geometry)
            }
        } finally {
            inputTensor.close()
        }
    }

    private fun preprocess(image: Image): Geometry {
        val plane = image.planes.firstOrNull()
            ?: throw IllegalArgumentException("Screen frame has no image plane.")
        val buffer = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        require(image.width > 0 && image.height > 0 && pixelStride >= 3)

        val cropLeft = (image.width * 0.025f).roundToInt().coerceIn(0, image.width - 1)
        val cropRight = (image.width * 0.975f).roundToInt().coerceIn(cropLeft + 1, image.width)
        val cropTop = (image.height * 0.115f).roundToInt().coerceIn(0, image.height - 1)
        val cropBottom = (image.height * 0.842f).roundToInt().coerceIn(cropTop + 1, image.height)
        val cropWidth = cropRight - cropLeft
        val cropHeight = cropBottom - cropTop
        val scale = min(INPUT_SIZE.toFloat() / cropWidth, INPUT_SIZE.toFloat() / cropHeight)
        val resizedWidth = (cropWidth * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val resizedHeight = (cropHeight * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val padLeft = (INPUT_SIZE - resizedWidth) / 2
        val padTop = (INPUT_SIZE - resizedHeight) / 2

        val planeBytes = buffer.limit()
        val channelSize = INPUT_SIZE * INPUT_SIZE
        val data = inputData
        data.fill(114f / 255f)

        for (y in 0 until resizedHeight) {
            val sourceY = cropTop + min(cropHeight - 1, ((y + 0.5f) / scale).toInt())
            val targetY = y + padTop
            for (x in 0 until resizedWidth) {
                val sourceX = cropLeft + min(cropWidth - 1, ((x + 0.5f) / scale).toInt())
                val sourceIndex = sourceY * rowStride + sourceX * pixelStride
                if (sourceIndex < 0 || sourceIndex + 2 >= planeBytes) continue
                val targetIndex = targetY * INPUT_SIZE + x + padLeft
                data[targetIndex] = (buffer.get(sourceIndex).toInt() and 0xFF) / 255f
                data[channelSize + targetIndex] = (buffer.get(sourceIndex + 1).toInt() and 0xFF) / 255f
                data[2 * channelSize + targetIndex] = (buffer.get(sourceIndex + 2).toInt() and 0xFF) / 255f
            }
        }
        return Geometry(data, resizedWidth, resizedHeight, padLeft, padTop)
    }

    private fun decode(output: FloatBuffer, geometry: Geometry): List<ArenaDetection> {
        val candidates = ArrayList<ArenaDetection>()
        for (index in 0 until CANDIDATE_COUNT) {
            var bestClass = -1
            var bestConfidence = 0f
            for (classIndex in labels.indices) {
                val score = output.get((4 + classIndex) * CANDIDATE_COUNT + index)
                if (score > bestConfidence) {
                    bestConfidence = score
                    bestClass = classIndex
                }
            }
            if (bestClass < 0 || bestConfidence < CONFIDENCE_THRESHOLD) continue

            val rawName = labels[bestClass]
            val category = cardDatabase.classifyModelLabel(rawName)

            val cx = output.get(index)
            val cy = output.get(CANDIDATE_COUNT + index)
            val boxWidth = output.get(2 * CANDIDATE_COUNT + index)
            val boxHeight = output.get(3 * CANDIDATE_COUNT + index)
            if (!cx.isFinite() || !cy.isFinite() || !boxWidth.isFinite() || !boxHeight.isFinite() ||
                boxWidth <= 0f || boxHeight <= 0f) continue

            val arenaX = (cx - geometry.padLeft) / geometry.resizedWidth
            val arenaY = (cy - geometry.padTop) / geometry.resizedHeight
            if (arenaX !in 0f..1f || arenaY !in 0f..1f) continue

            val left = ((cx - boxWidth / 2f - geometry.padLeft) / geometry.resizedWidth).coerceIn(0f, 1f)
            val top = ((cy - boxHeight / 2f - geometry.padTop) / geometry.resizedHeight).coerceIn(0f, 1f)
            val right = ((cx + boxWidth / 2f - geometry.padLeft) / geometry.resizedWidth).coerceIn(0f, 1f)
            val bottom = ((cy + boxHeight / 2f - geometry.padTop) / geometry.resizedHeight).coerceIn(0f, 1f)
            if (right <= left || bottom <= top) continue

            candidates.add(
                ArenaDetection(
                    name = rawName.replace('-', '_'),
                    category = category,
                    confidence = bestConfidence,
                    arenaX = arenaX,
                    arenaY = arenaY,
                    left = left,
                    top = top,
                    right = right,
                    bottom = bottom
                )
            )
        }
        return classAwareNms(candidates)
    }

    private fun classAwareNms(candidates: List<ArenaDetection>): List<ArenaDetection> {
        val remaining = candidates.sortedByDescending { it.confidence }.toMutableList()
        val kept = ArrayList<ArenaDetection>()
        while (remaining.isNotEmpty() && kept.size < MAX_DETECTIONS) {
            val best = remaining.removeAt(0)
            kept.add(best)
            val iterator = remaining.iterator()
            while (iterator.hasNext()) {
                val other = iterator.next()
                if (best.name == other.name && iou(best, other) > NMS_IOU_THRESHOLD) iterator.remove()
            }
        }
        return kept
    }

    private fun iou(a: ArenaDetection, b: ArenaDetection): Float {
        val iw = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val ih = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val intersection = iw * ih
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        val union = areaA + areaB - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    override fun close() {
        session.close()
    }
}
