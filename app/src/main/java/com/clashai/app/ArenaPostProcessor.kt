package com.clashai.app

import kotlin.math.max
import kotlin.math.min

/** Normalized crop rectangle in the original screen image. */
internal data class NormalizedCrop(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    init {
        require(left.isFinite() && top.isFinite() && right.isFinite() && bottom.isFinite())
        require(left >= 0f && top >= 0f && right <= 1f && bottom <= 1f)
        require(right > left && bottom > top)
    }
}

/** A detection box expressed relative to an arena crop. */
internal data class NormalizedArenaBox(
    val centerX: Float,
    val centerY: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

/**
 * Shared geometry and post-processing for all arena detectors.
 * Coordinates are normalized and independent of the device resolution.
 */
internal object ArenaPostProcessor {
    fun mapBoxBetweenCrops(
        box: NormalizedArenaBox,
        sourceCrop: NormalizedCrop,
        targetCrop: NormalizedCrop
    ): NormalizedArenaBox? {
        val values = floatArrayOf(
            box.centerX, box.centerY, box.left, box.top, box.right, box.bottom
        )
        if (values.any { !it.isFinite() }) return null
        if (box.right <= box.left || box.bottom <= box.top) return null

        fun mapX(x: Float): Float =
            ((sourceCrop.left + x * (sourceCrop.right - sourceCrop.left) - targetCrop.left) /
                (targetCrop.right - targetCrop.left)).coerceIn(0f, 1f)

        fun mapY(y: Float): Float =
            ((sourceCrop.top + y * (sourceCrop.bottom - sourceCrop.top) - targetCrop.top) /
                (targetCrop.bottom - targetCrop.top)).coerceIn(0f, 1f)

        val mapped = NormalizedArenaBox(
            centerX = mapX(box.centerX),
            centerY = mapY(box.centerY),
            left = mapX(box.left),
            top = mapY(box.top),
            right = mapX(box.right),
            bottom = mapY(box.bottom)
        )
        return if (mapped.right > mapped.left && mapped.bottom > mapped.top) mapped else null
    }

    /**
     * Greedy class-agnostic NMS. The highest-confidence box wins regardless of
     * its class label, preventing duplicate boxes from independent detectors.
     */
    fun classAgnosticNms(
        detections: List<ArenaDetection>,
        iouThreshold: Float,
        maxDetections: Int
    ): List<ArenaDetection> {
        require(iouThreshold in 0f..1f)
        require(maxDetections > 0)
        val remaining = detections
            .filter { isValid(it) }
            .sortedByDescending { it.confidence }
            .toMutableList()
        val kept = ArrayList<ArenaDetection>(min(maxDetections, remaining.size))

        while (remaining.isNotEmpty() && kept.size < maxDetections) {
            val best = remaining.removeAt(0)
            kept.add(best)
            val iterator = remaining.iterator()
            while (iterator.hasNext()) {
                if (intersectionOverUnion(best, iterator.next()) > iouThreshold) {
                    iterator.remove()
                }
            }
        }
        return kept
    }

    private fun isValid(d: ArenaDetection): Boolean =
        d.confidence.isFinite() && d.left.isFinite() && d.top.isFinite() &&
            d.right.isFinite() && d.bottom.isFinite() &&
            d.right > d.left && d.bottom > d.top

    private fun intersectionOverUnion(a: ArenaDetection, b: ArenaDetection): Float {
        val intersectionWidth = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val intersectionHeight = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val intersection = intersectionWidth * intersectionHeight
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        val union = areaA + areaB - intersection
        return if (union <= 0f) 0f else intersection / union
    }
}
