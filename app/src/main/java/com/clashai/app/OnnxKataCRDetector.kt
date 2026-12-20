package com.clashai.app

import android.content.res.AssetManager
import android.media.Image
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.FloatBuffer
import org.json.JSONArray
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * KataCR dual detector. Both networks use the portrait arena tensor [1,3,896,576]
 * and emit [xywh, 84 class scores, belong]. Belong 0=friendly, 1=enemy.
 */
internal class OnnxKataCRDetector(assets: AssetManager) : AutoCloseable {
    companion object {
        private const val INPUT_WIDTH = 576
        private const val INPUT_HEIGHT = 896
        private const val CANDIDATES = 10584
        private const val CHANNELS = 89
        private const val CONFIDENCE = 0.25f
        private const val BELONG_THRESHOLD = 0.5f
        private const val NMS_IOU = 0.55f
        private const val MAX_DETECTIONS = 60

        // KataCR's training crop: part2_2.22 from the source dataset.
        private const val CROP_LEFT = 0.020f
        private const val CROP_RIGHT = 0.980f
        private const val CROP_TOP = 0.070f
        private const val CROP_BOTTOM = 0.760f

        // Convert boxes back to the app's existing arena coordinate system.
        private const val APP_CROP_LEFT = 0.025f
        private const val APP_CROP_WIDTH = 0.950f
        private const val APP_CROP_TOP = 0.115f
        private const val APP_CROP_HEIGHT = 0.727f

        private val SPELLS = setOf(
            "arrows", "barbarian-barrel", "clone", "earthquake", "fireball",
            "freeze", "giant-snowball", "goblin-barrel", "graveyard", "lightning",
            "poison", "rage", "rocket", "royal-delivery", "the-log", "tornado",
            "zap", "skeleton-king-skill"
        )
        private val NON_TROOPS = setOf(
            "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower",
            "dagger-duchess-tower-bar", "tower-bar", "king-tower-bar", "bar",
            "bar-level", "clock", "emote", "elixir", "dirt", "axe", "bomb",
            "goblin-ball", "evolution-symbol", "ice-spirit-evolution-symbol",
            "phoenix-egg", "skeleton-king-bar", "royal-guardian",
            "tesla", "mortar", "barbarian-hut", "bomb-tower",
            "cannon", "elixir-collector", "furnace", "goblin-cage", "goblin-drill",
            "goblin-hut", "inferno-tower", "tombstone", "x-bow"
        )
    }

    private data class Geometry(
        val data: FloatArray,
        val resizedWidth: Int,
        val resizedHeight: Int,
        val padLeft: Int,
        val padTop: Int
    )

    private data class Candidate(val detection: ArenaDetection)

    private val env = OrtEnvironment.getEnvironment()
    private val labels1 = readLabels(assets, "detector1_labels.json")
    private val labels2 = readLabels(assets, "detector2_labels.json")
    private val session1: OrtSession
    private val session2: OrtSession

    init {
        require(labels1.size == 84 && labels2.size == 84) {
            "KataCR label assets must each contain exactly 84 classes."
        }
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        try {
            session1 = env.createSession(assets.open("detector1.onnx").use { it.readBytes() }, options)
            session2 = env.createSession(assets.open("detector2.onnx").use { it.readBytes() }, options)
        } finally {
            options.close()
        }
        validateSession(session1, "detector1")
        validateSession(session2, "detector2")
    }

    private fun readLabels(assets: AssetManager, file: String): List<String> {
        val json = assets.open(file).bufferedReader(Charsets.UTF_8).use { it.readText() }
        val array = JSONArray(json)
        return (0 until array.length()).map { array.getString(it) }
    }

    private fun validateSession(session: OrtSession, name: String) {
        val input = session.inputInfo.values.firstOrNull()?.info as? TensorInfo
            ?: error("$name has no tensor input.")
        val output = session.outputInfo.values.firstOrNull()?.info as? TensorInfo
            ?: error("$name has no tensor output.")
        require(input.shape.contentEquals(longArrayOf(1, 3, INPUT_HEIGHT.toLong(), INPUT_WIDTH.toLong()))) {
            "$name input shape mismatch: ${input.shape.contentToString()}"
        }
        require(output.shape.contentEquals(longArrayOf(1, CHANNELS.toLong(), CANDIDATES.toLong()))) {
            "$name output shape mismatch: ${output.shape.contentToString()}"
        }
    }

    @Synchronized
    fun detect(image: Image): List<ArenaDetection> {
        val geometry = preprocess(image)
        val tensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(geometry.data),
            longArrayOf(1, 3, INPUT_HEIGHT.toLong(), INPUT_WIDTH.toLong())
        )
        try {
            val all = ArrayList<ArenaDetection>(MAX_DETECTIONS * 2)
            runDetector(session1, labels1, tensor, geometry, all)
            runDetector(session2, labels2, tensor, geometry, all)
            return ArenaPostProcessor.classAgnosticNms(all, NMS_IOU, MAX_DETECTIONS)
        } finally {
            tensor.close()
        }
    }

    private fun preprocess(image: Image): Geometry {
        val plane = image.planes.firstOrNull() ?: error("Missing screen image plane.")
        val buffer = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        require(image.width > 0 && image.height > 0 && pixelStride >= 3)

        val left = (image.width * CROP_LEFT).roundToInt().coerceIn(0, image.width - 1)
        val right = (image.width * CROP_RIGHT).roundToInt().coerceIn(left + 1, image.width)
        val top = (image.height * CROP_TOP).roundToInt().coerceIn(0, image.height - 1)
        val bottom = (image.height * CROP_BOTTOM).roundToInt().coerceIn(top + 1, image.height)
        val cropWidth = right - left
        val cropHeight = bottom - top
        val scale = min(INPUT_WIDTH.toFloat() / cropWidth, INPUT_HEIGHT.toFloat() / cropHeight)
        val resizedWidth = (cropWidth * scale).roundToInt().coerceIn(1, INPUT_WIDTH)
        val resizedHeight = (cropHeight * scale).roundToInt().coerceIn(1, INPUT_HEIGHT)
        val padLeft = (INPUT_WIDTH - resizedWidth) / 2
        val padTop = (INPUT_HEIGHT - resizedHeight) / 2
        val planeLimit = buffer.limit()
        val planeSize = INPUT_WIDTH * INPUT_HEIGHT
        val data = FloatArray(3 * planeSize)
        data.fill(114f / 255f)

        for (y in 0 until resizedHeight) {
            val sy = top + min(cropHeight - 1, ((y + 0.5f) / scale).toInt())
            for (x in 0 until resizedWidth) {
                val sx = left + min(cropWidth - 1, ((x + 0.5f) / scale).toInt())
                val source = sy * rowStride + sx * pixelStride
                if (source < 0 || source + 2 >= planeLimit) continue
                val target = (y + padTop) * INPUT_WIDTH + x + padLeft
                data[target] = (buffer.get(source).toInt() and 0xFF) / 255f
                data[planeSize + target] = (buffer.get(source + 1).toInt() and 0xFF) / 255f
                data[2 * planeSize + target] = (buffer.get(source + 2).toInt() and 0xFF) / 255f
            }
        }
        return Geometry(data, resizedWidth, resizedHeight, padLeft, padTop)
    }

    private fun runDetector(
        session: OrtSession,
        labels: List<String>,
        input: OnnxTensor,
        geometry: Geometry,
        destination: MutableList<ArenaDetection>
    ) {
        session.run(mapOf(session.inputNames.first() to input)).use { result ->
            val output = result[0] as? OnnxTensor ?: error("KataCR output is not a tensor.")
            val values = output.floatBuffer
            require(values.capacity() == CHANNELS * CANDIDATES) {
                "KataCR output length mismatch: ${values.capacity()}"
            }
            for (i in 0 until CANDIDATES) {
                var bestClass = -1
                var bestScore = 0f
                for (c in labels.indices) {
                    val score = values.get((4 + c) * CANDIDATES + i)
                    if (score > bestScore) {
                        bestScore = score
                        bestClass = c
                    }
                }
                if (bestClass < 0 || bestScore < CONFIDENCE) continue
                val rawName = labels[bestClass]
                if (rawName.startsWith("padding_")) continue

                val cx = values.get(i)
                val cy = values.get(CANDIDATES + i)
                val bw = values.get(2 * CANDIDATES + i)
                val bh = values.get(3 * CANDIDATES + i)
                val belong = values.get((CHANNELS - 1) * CANDIDATES + i)
                if (!cx.isFinite() || !cy.isFinite() || !bw.isFinite() || !bh.isFinite() ||
                    !belong.isFinite() || bw <= 0f || bh <= 0f) continue

                val modelX = (cx - geometry.padLeft) / geometry.resizedWidth
                val modelY = (cy - geometry.padTop) / geometry.resizedHeight
                if (modelX !in 0f..1f || modelY !in 0f..1f) continue
                val modelL = ((cx - bw / 2f - geometry.padLeft) / geometry.resizedWidth).coerceIn(0f, 1f)
                val modelT = ((cy - bh / 2f - geometry.padTop) / geometry.resizedHeight).coerceIn(0f, 1f)
                val modelR = ((cx + bw / 2f - geometry.padLeft) / geometry.resizedWidth).coerceIn(0f, 1f)
                val modelB = ((cy + bh / 2f - geometry.padTop) / geometry.resizedHeight).coerceIn(0f, 1f)
                if (modelR <= modelL || modelB <= modelT) continue

                // Translate KataCR's original dataset crop into the coordinate crop
                // already used by the overlay and tracker, preserving exact screen boxes.
                val x = ((CROP_LEFT + modelX * (CROP_RIGHT - CROP_LEFT) - APP_CROP_LEFT) /
                    APP_CROP_WIDTH).coerceIn(0f, 1f)
                val y = ((CROP_TOP + modelY * (CROP_BOTTOM - CROP_TOP) - APP_CROP_TOP) /
                    APP_CROP_HEIGHT).coerceIn(0f, 1f)
                val l = ((CROP_LEFT + modelL * (CROP_RIGHT - CROP_LEFT) - APP_CROP_LEFT) /
                    APP_CROP_WIDTH).coerceIn(0f, 1f)
                val t = ((CROP_TOP + modelT * (CROP_BOTTOM - CROP_TOP) - APP_CROP_TOP) /
                    APP_CROP_HEIGHT).coerceIn(0f, 1f)
                val r = ((CROP_LEFT + modelR * (CROP_RIGHT - CROP_LEFT) - APP_CROP_LEFT) /
                    APP_CROP_WIDTH).coerceIn(0f, 1f)
                val b = ((CROP_TOP + modelB * (CROP_BOTTOM - CROP_TOP) - APP_CROP_TOP) /
                    APP_CROP_HEIGHT).coerceIn(0f, 1f)
                if (r <= l || b <= t) continue

                val category = when {
                    rawName in SPELLS -> "spell"
                    rawName in NON_TROOPS -> "other"
                    else -> "troop"
                }
                destination.add(
                    ArenaDetection(
                        name = rawName.replace('-', '_'),
                        category = category,
                        confidence = bestScore,
                        arenaX = x,
                        arenaY = y,
                        left = l,
                        top = t,
                        right = r,
                        bottom = b,
                        side = if (belong >= BELONG_THRESHOLD) "enemy" else "ally"
                    )
                )
            }
        }
    }

    private fun classAwareNms(items: List<ArenaDetection>): List<ArenaDetection> {
        val sorted = items.sortedByDescending { it.confidence }.toMutableList()
        val kept = ArrayList<ArenaDetection>()
        while (sorted.isNotEmpty() && kept.size < MAX_DETECTIONS) {
            val best = sorted.removeAt(0)
            kept.add(best)
            val iterator = sorted.iterator()
            while (iterator.hasNext()) {
                val other = iterator.next()
                if (best.name == other.name && iou(best, other) > NMS_IOU) iterator.remove()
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
        session1.close()
        session2.close()
    }
}
