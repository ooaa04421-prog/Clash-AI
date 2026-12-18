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

internal data class SpellDetection(
    val name: String,
    val confidence: Float,
    val arenaX: Float,
    val arenaY: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

/**
 * Secondary local YOLOv8 detector dedicated to visible spell effects/projectiles.
 * The v10 model has 187 classes; only classes with usable spell labels are returned.
 * Coordinates are normalized to the arena crop (0..1), not the phone screen.
 */
internal class OnnxSpellDetector(assets: AssetManager) : AutoCloseable {
    companion object {
        private const val INPUT_SIZE = 800
        private const val CANDIDATE_COUNT = 13125
        private const val CONFIDENCE_THRESHOLD = 0.58f
        private const val NMS_IOU_THRESHOLD = 0.55f
        private const val MAX_DETECTIONS = 16

        // Classes that have visible, documented spell annotations in the source dataset.
        // Very short/ambiguous classes (Zap, Rocket, Vines, Heal Spirit, Mirror) are excluded.
        private val SPELL_CARDS = mapOf(
            "arrows" to "arrows",
            "barbarian-barrel" to "barbarian_barrel",
            "clone" to "clone",
            "earthquake" to "earthquake",
            "fireball" to "fireball",
            "freeze" to "freeze",
            "giant-snowball" to "giant_snowball",
            "goblin-barrel" to "goblin_barrel",
            "goblin-curse" to "goblin_curse",
            "graveyard" to "graveyard",
            "lightning" to "lightning",
            "poison" to "poison",
            "rage" to "rage",
            "royal-delivery" to "royal_delivery",
            "the-log" to "the_log",
            "tornado" to "tornado",
            "void" to "void"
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
    private val spellIndices = labels.indices.filter { labels[it] in SPELL_CARDS }
    private val session: OrtSession

    init {
        require(labels.size == 187) { "Spell model labels mismatch: expected 187, found ${labels.size}." }
        require(spellIndices.isNotEmpty()) { "No supported spell labels were found." }
        val modelBytes = assets.open("spell_detector.onnx").use { it.readBytes() }
        val options = OrtSession.SessionOptions()
        options.setIntraOpNumThreads(2)
        options.setInterOpNumThreads(1)
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        session = environment.createSession(modelBytes, options)
        options.close()
        require(session.inputNames.isNotEmpty() && session.outputNames.isNotEmpty()) {
            "Spell ONNX model has missing input/output tensors."
        }
    }

    fun detect(image: Image): List<SpellDetection> {
        val geometry = preprocess(image)
        val inputTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(geometry.data),
            longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        )
        try {
            val outputs = session.run(mapOf(session.inputNames.first() to inputTensor))
            try {
                val tensor = outputs[0] as? OnnxTensor ?: return emptyList()
                val output = tensor.floatBuffer
                val expected = (4 + labels.size) * CANDIDATE_COUNT
                require(output.capacity() == expected) {
                    "Spell model output mismatch: expected $expected values, got ${output.capacity()}."
                }
                return decode(output, geometry)
            } finally {
                outputs.close()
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

    private fun decode(output: FloatBuffer, geometry: Geometry): List<SpellDetection> {
        val candidates = ArrayList<SpellDetection>()
        for (index in 0 until CANDIDATE_COUNT) {
            var bestClass = -1
            var bestConfidence = 0f
            // Compare against every class so a troop/UI class cannot be mistaken for a spell.
            for (classIndex in labels.indices) {
                val score = output.get((4 + classIndex) * CANDIDATE_COUNT + index)
                if (score > bestConfidence) {
                    bestConfidence = score
                    bestClass = classIndex
                }
            }
            if (bestClass < 0 || labels[bestClass] !in SPELL_CARDS ||
                bestConfidence < CONFIDENCE_THRESHOLD) continue

            val cx = output.get(index)
            val cy = output.get(CANDIDATE_COUNT + index)
            val width = output.get(2 * CANDIDATE_COUNT + index)
            val height = output.get(3 * CANDIDATE_COUNT + index)
            if (!cx.isFinite() || !cy.isFinite() || !width.isFinite() || !height.isFinite() ||
                width <= 0f || height <= 0f) continue

            val arenaX = (cx - geometry.padLeft) / geometry.resizedWidth
            val arenaY = (cy - geometry.padTop) / geometry.resizedHeight
            if (arenaX !in 0f..1f || arenaY !in 0f..1f) continue

            val left = ((cx - width / 2f - geometry.padLeft) / geometry.resizedWidth).coerceIn(0f, 1f)
            val top = ((cy - height / 2f - geometry.padTop) / geometry.resizedHeight).coerceIn(0f, 1f)
            val right = ((cx + width / 2f - geometry.padLeft) / geometry.resizedWidth).coerceIn(0f, 1f)
            val bottom = ((cy + height / 2f - geometry.padTop) / geometry.resizedHeight).coerceIn(0f, 1f)
            if (right <= left || bottom <= top) continue

            candidates.add(
                SpellDetection(
                    SPELL_CARDS.getValue(labels[bestClass]),
                    bestConfidence,
                    arenaX,
                    arenaY,
                    left,
                    top,
                    right,
                    bottom
                )
            )
        }
        return classAwareNms(candidates)
    }

    private fun classAwareNms(candidates: List<SpellDetection>): List<SpellDetection> {
        val remaining = candidates.sortedByDescending { it.confidence }.toMutableList()
        val kept = ArrayList<SpellDetection>()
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

    private fun iou(a: SpellDetection, b: SpellDetection): Float {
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
