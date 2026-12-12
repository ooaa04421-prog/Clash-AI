package com.clashai.app

import android.content.Context
import android.media.Image
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal data class CardDetection(
    val name: String,
    val confidence: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

/**
 * Local YOLOv8 ONNX detector. Class count is driven by card_labels.txt.
 *
 * Input: RGB float tensor [1, 3, 640, 640], values normalized to 0..1.
 * Output: YOLOv8 raw head [1, 4 + classCount, 8400].
 * The model and labels must be trained/exported with the same class order.
 */
internal class OnnxCardDetector(context: Context) : AutoCloseable {
    companion object {
        private const val INPUT_SIZE = 800
        private const val CANDIDATE_COUNT = 13125
        private const val CONFIDENCE_THRESHOLD = 0.40f
        private const val NMS_IOU_THRESHOLD = 0.70f
        private const val MAX_DETECTIONS = 30
        private const val ARENA_LEFT = 0.025f
        private const val ARENA_RIGHT = 0.975f
        private const val ARENA_TOP = 0.115f
        private const val ARENA_BOTTOM = 0.842f
    }

    private val environment = OrtEnvironment.getEnvironment()
    private val labels: List<String> = context.assets.open("card_labels.txt")
        .bufferedReader(Charsets.UTF_8).useLines { lines ->
            lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
        }
    private val session: OrtSession

    init {
        require(labels.isNotEmpty()) { "card_labels.txt contains no class labels." }
        val modelBytes = context.assets.open("best.onnx").use { it.readBytes() }
        val options = OrtSession.SessionOptions()
        options.setIntraOpNumThreads(2)
        options.setInterOpNumThreads(1)
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        session = environment.createSession(modelBytes, options)
        options.close()
        require(session.inputNames.isNotEmpty()) { "ONNX model has no input." }
        require(session.outputNames.isNotEmpty()) { "ONNX model has no output." }
    }

    fun detect(image: Image): List<CardDetection> {
        val inputData = preprocess(image)
        val inputName = session.inputNames.first()
        val inputTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(inputData),
            longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        )
        try {
            val outputs = session.run(mapOf(inputName to inputTensor))
            try {
                val outputTensor = outputs[0] as? OnnxTensor
                    ?: return emptyList()
                val output = outputTensor.floatBuffer
                val expectedValues = (4 + labels.size) * CANDIDATE_COUNT
                if (output.capacity() != expectedValues) {
                    throw IllegalStateException(
                        "Model output does not match labels: expected $expectedValues values for ${labels.size} classes, got ${output.capacity()}."
                    )
                }
                if (output.capacity() < (4 + labels.size) * CANDIDATE_COUNT) {
                    return emptyList()
                }
                return decode(output)
            } finally {
                outputs.close()
            }
        } finally {
            inputTensor.close()
        }
    }

    private fun preprocess(image: Image): FloatArray {
        val plane = image.planes.firstOrNull()
            ?: throw IllegalArgumentException("Screen frame has no image plane.")
        val buffer = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val frameWidth = image.width
        val frameHeight = image.height
        require(frameWidth > 0 && frameHeight > 0 && pixelStride >= 3)

        val cropLeft = (frameWidth * ARENA_LEFT).roundToInt().coerceIn(0, frameWidth - 1)
        val cropRight = (frameWidth * ARENA_RIGHT).roundToInt().coerceIn(cropLeft + 1, frameWidth)
        val cropTop = (frameHeight * ARENA_TOP).roundToInt().coerceIn(0, frameHeight - 1)
        val cropBottom = (frameHeight * ARENA_BOTTOM).roundToInt().coerceIn(cropTop + 1, frameHeight)
        val cropWidth = cropRight - cropLeft
        val cropHeight = cropBottom - cropTop

        val scale = min(
            INPUT_SIZE.toFloat() / cropWidth,
            INPUT_SIZE.toFloat() / cropHeight
        )
        val resizedWidth = (cropWidth * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val resizedHeight = (cropHeight * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val padLeft = (INPUT_SIZE - resizedWidth) / 2
        val padTop = (INPUT_SIZE - resizedHeight) / 2

        val planeBytes = buffer.limit()
        val planeData = FloatArray(3 * INPUT_SIZE * INPUT_SIZE)
        val channelSize = INPUT_SIZE * INPUT_SIZE
        val paddingValue = 114f / 255f
        planeData.fill(paddingValue)

        for (y in 0 until resizedHeight) {
            val sourceY = cropTop + min(
                cropHeight - 1,
                ((y + 0.5f) / scale).toInt()
            )
            val targetY = y + padTop
            for (x in 0 until resizedWidth) {
                val sourceX = cropLeft + min(
                    cropWidth - 1,
                    ((x + 0.5f) / scale).toInt()
                )
                val targetX = x + padLeft
                val sourceIndex = sourceY * rowStride + sourceX * pixelStride
                if (sourceIndex < 0 || sourceIndex + 2 >= planeBytes) continue

                val targetIndex = targetY * INPUT_SIZE + targetX
                val red = (buffer.get(sourceIndex).toInt() and 0xFF) / 255f
                val green = (buffer.get(sourceIndex + 1).toInt() and 0xFF) / 255f
                val blue = (buffer.get(sourceIndex + 2).toInt() and 0xFF) / 255f
                planeData[targetIndex] = red
                planeData[channelSize + targetIndex] = green
                planeData[2 * channelSize + targetIndex] = blue
            }
        }
        return planeData
    }

    private fun decode(output: FloatBuffer): List<CardDetection> {
        val candidates = ArrayList<CardDetection>()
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

            val centerX = output.get(index)
            val centerY = output.get(CANDIDATE_COUNT + index)
            val width = output.get(2 * CANDIDATE_COUNT + index)
            val height = output.get(3 * CANDIDATE_COUNT + index)
            if (!centerX.isFinite() || !centerY.isFinite() ||
                !width.isFinite() || !height.isFinite() ||
                width <= 0f || height <= 0f) continue

            val left = (centerX - width / 2f).coerceIn(0f, INPUT_SIZE.toFloat())
            val top = (centerY - height / 2f).coerceIn(0f, INPUT_SIZE.toFloat())
            val right = (centerX + width / 2f).coerceIn(0f, INPUT_SIZE.toFloat())
            val bottom = (centerY + height / 2f).coerceIn(0f, INPUT_SIZE.toFloat())
            if (right <= left || bottom <= top) continue

            candidates.add(
                CardDetection(labels[bestClass], bestConfidence, left, top, right, bottom)
            )
        }
        return classAwareNms(candidates)
    }

    private fun classAwareNms(candidates: List<CardDetection>): List<CardDetection> {
        val remaining = candidates.sortedByDescending { it.confidence }.toMutableList()
        val kept = ArrayList<CardDetection>()
        while (remaining.isNotEmpty() && kept.size < MAX_DETECTIONS) {
            val best = remaining.removeAt(0)
            kept.add(best)
            val iterator = remaining.iterator()
            while (iterator.hasNext()) {
                val other = iterator.next()
                if (best.name == other.name && intersectionOverUnion(best, other) > NMS_IOU_THRESHOLD) {
                    iterator.remove()
                }
            }
        }
        return kept
    }

    private fun intersectionOverUnion(a: CardDetection, b: CardDetection): Float {
        val intersectionWidth = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val intersectionHeight = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val intersection = intersectionWidth * intersectionHeight
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        val union = areaA + areaB - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    override fun close() {
        session.close()
    }
}
