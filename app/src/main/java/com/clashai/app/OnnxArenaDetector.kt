package com.clashai.app

import android.content.res.AssetManager
import android.media.Image
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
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
internal class OnnxArenaDetector(assets: AssetManager) : AutoCloseable {
    companion object {
        private const val INPUT_SIZE = 800
        private const val CANDIDATE_COUNT = 13125

        // The source model's published phone-frame evaluation uses 0.25.
        // 0.43 discarded too many small/partly-obscured troops before tracking
        // had a chance to confirm them across consecutive frames.
        private const val CONFIDENCE_THRESHOLD = 0.25f
        private const val NMS_IOU_THRESHOLD = 0.55f
        private const val MAX_DETECTIONS = 40

        private val SPELL_NAMES = setOf(
            "arrows", "barbarian-barrel", "clone", "earthquake", "fireball",
            "freeze", "giant-snowball", "goblin-barrel", "goblin-curse",
            "graveyard", "lightning", "poison", "rage", "rocket",
            "royal-delivery", "the-log", "tornado", "zap", "vines", "void"
        )

        private val NON_TROOP_NAMES = setOf(
            "barbarian-hut", "bomb-tower", "cannon", "cannon-evolution",
            "elixir-collector", "furnace", "furnace-evolution", "goblin-cage",
            "goblin-cage-evolution", "goblin-drill", "goblin-drill-evolution",
            "goblin-hut", "inferno-tower", "mortar", "mortar-evolution",
            "tesla", "tesla-evolution", "tombstone", "x-bow", "party-hut",
            "rocket-silo", "king-tower", "queen-tower", "cannoneer-tower",
            "dagger-duchess-tower", "clock", "elixir", "dirt", "axe", "bomb",
            "goblin-ball", "skeleton-king-skill"
        )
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
    private val session: OrtSession

    init {
        // v8 best_185 ships with 185 classes; tolerate 185..190 label files.
        require(labels.size in 180..190) {
            "Arena model labels mismatch: expected ~185, found ${labels.size}."
        }
        // Prefer the explicit v8 asset when present; fall back to legacy name.
        val modelBytes = try {
            assets.open("best_185.onnx").use { it.readBytes() }
        } catch (_: Exception) {
            assets.open("spell_detector.onnx").use { it.readBytes() }
        }
        val options = OrtSession.SessionOptions()
        options.setIntraOpNumThreads(2)
        options.setInterOpNumThreads(1)
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        session = environment.createSession(modelBytes, options)
        options.close()
        require(session.inputNames.isNotEmpty() && session.outputNames.isNotEmpty()) {
            "Arena ONNX model has missing input/output tensors."
        }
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
            session.run(mapOf(session.inputNames.first() to inputTensor)).use { outputs ->
                val tensor = outputs[0] as? OnnxTensor ?: return emptyList()
                val output = tensor.floatBuffer
                val expected = (4 + labels.size) * CANDIDATE_COUNT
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
        val data = FloatArray(3 * channelSize)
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
            val category = when {
                rawName in SPELL_NAMES -> "spell"
                rawName in NON_TROOP_NAMES -> "other"
                else -> "troop"
            }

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
                    bottom = bottom,
                    side = if (arenaY <= 0.5f) "enemy" else "ally"
                )
            )
        }
        return ArenaPostProcessor.classAgnosticNms(candidates, NMS_IOU_THRESHOLD, MAX_DETECTIONS)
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
