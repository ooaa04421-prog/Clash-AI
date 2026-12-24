package com.clashai.app

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

internal data class TrackedUnit(
    val id: Long,
    val name: String?,
    val side: String,
    val confidence: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

internal class UnitTracker(
    private val maxTrackAgeMs: Long = 900L,
    private val visibleGraceMs: Long = 360L,
    private val newTrackThreshold: Float = 0.35f
) {
    companion object {
        private const val MAX_TRACKS = 80
    }

    private data class Track(
        val id: Long,
        val filter: ConstantVelocityFilter,
        var left: Float,
        var top: Float,
        var right: Float,
        var bottom: Float,
        var boxCenterX: Float,
        var boxCenterY: Float,
        var side: String,
        var confidence: Float,
        var lastSeen: Long,
        var hits: Int,
        val classEvidence: MutableMap<String, Float>
    )

    private val tracks = ArrayList<Track>()
    private var nextId = 1L

    fun update(detections: List<ArenaDetection>, now: Long): List<TrackedUnit> {
        tracks.forEach { it.filter.predict(now) }
        tracks.removeAll { now - it.lastSeen > maxTrackAgeMs }

        val candidates = removeDuplicateHypotheses(detections.filter {
            it.category == "troop" &&
                it.confidence.isFinite() &&
                it.confidence >= newTrackThreshold &&
                validBox(it)
        })
        val assignedDetections = BooleanArray(candidates.size)

        if (tracks.isNotEmpty()) {
            val dummyCost = 0.88
            val costs = Array(tracks.size) { trackIndex ->
                DoubleArray(candidates.size + tracks.size) { column ->
                    if (column >= candidates.size) {
                        dummyCost + (column - candidates.size) * 0.000001
                    } else {
                        associationCost(tracks[trackIndex], candidates[column]) ?: 1_000_000.0
                    }
                }
            }
            val assignment = Hungarian.solve(costs)
            for (trackIndex in assignment.indices) {
                val detectionIndex = assignment[trackIndex]
                if (detectionIndex !in candidates.indices) continue
                val cost = costs[trackIndex][detectionIndex]
                if (cost >= dummyCost) continue
                assignedDetections[detectionIndex] = true
                updateTrack(tracks[trackIndex], candidates[detectionIndex], now)
            }
        }

        for (index in candidates.indices) {
            if (assignedDetections[index]) continue
            val detection = candidates[index]
            if (tracks.size >= MAX_TRACKS) {
                tracks.minByOrNull { it.lastSeen }?.let { oldest -> tracks.remove(oldest) }
            }
            tracks += newTrack(detection, now)
        }

        return tracks.asSequence()
            .filter { now - it.lastSeen <= visibleGraceMs && (it.hits >= 2 || it.confidence >= 0.78f) }
            .map(::snapshot)
            .toList()
    }

    private fun removeDuplicateHypotheses(detections: List<ArenaDetection>): List<ArenaDetection> {
        val kept = ArrayList<ArenaDetection>(detections.size)
        for (detection in detections.sortedByDescending { it.confidence }) {
            val duplicate = kept.any { existing ->
                if (existing.name == detection.name) {
                    false
                } else {
                    val overlap = boxIou(
                        existing.left, existing.top, existing.right, existing.bottom,
                        detection.left, detection.top, detection.right, detection.bottom
                    )
                    val centerDistance = hypot(
                        (existing.arenaX - detection.arenaX).toDouble(),
                        (existing.arenaY - detection.arenaY).toDouble()
                    )
                    overlap >= 0.92f && centerDistance <= 0.018
                }
            }
            if (!duplicate) kept += detection
        }
        return kept
    }

    private fun newTrack(detection: ArenaDetection, now: Long): Track {
        val boxCenterX = (detection.left + detection.right) / 2f
        val boxCenterY = (detection.top + detection.bottom) / 2f
        return Track(
            id = nextId++,
            filter = ConstantVelocityFilter(detection.arenaX, detection.arenaY, now),
            left = detection.left,
            top = detection.top,
            right = detection.right,
            bottom = detection.bottom,
            boxCenterX = boxCenterX,
            boxCenterY = boxCenterY,
            side = detection.side,
            confidence = detection.confidence,
            lastSeen = now,
            hits = 1,
            classEvidence = mutableMapOf(detection.name to detection.confidence)
        )
    }

    private fun updateTrack(track: Track, detection: ArenaDetection, now: Long) {
        track.filter.update(detection.arenaX, detection.arenaY)
        track.classEvidence.replaceAll { _, score -> score * 0.78f }
        track.classEvidence[detection.name] =
            track.classEvidence.getOrDefault(detection.name, 0f) + detection.confidence

        val smoothing = 0.75f
        track.left += (detection.left - track.left) * smoothing
        track.top += (detection.top - track.top) * smoothing
        track.right += (detection.right - track.right) * smoothing
        track.bottom += (detection.bottom - track.bottom) * smoothing
        track.boxCenterX = (track.left + track.right) / 2f
        track.boxCenterY = (track.top + track.bottom) / 2f
        if (detection.side != "unknown") track.side = detection.side
        track.confidence = detection.confidence
        track.lastSeen = now
        track.hits++
    }

    private fun associationCost(track: Track, detection: ArenaDetection): Double? {
        val predictedX = track.filter.x.toFloat()
        val predictedY = track.filter.y.toFloat()
        val distance = hypot(
            (predictedX - detection.arenaX).toDouble(),
            (predictedY - detection.arenaY).toDouble()
        ).toFloat()
        val shiftX = predictedX - track.boxCenterX
        val shiftY = predictedY - track.boxCenterY
        val predictedLeft = track.left + shiftX
        val predictedTop = track.top + shiftY
        val predictedRight = track.right + shiftX
        val predictedBottom = track.bottom + shiftY
        val iou = boxIou(
            predictedLeft, predictedTop, predictedRight, predictedBottom,
            detection.left, detection.top, detection.right, detection.bottom
        )
        if (distance > 0.30f && iou < 0.01f) return null

        var cost = 0.62 * (1.0 - iou) + 0.38 * (distance / 0.30f).coerceAtMost(1f)
        if (track.side != "unknown" && detection.side != "unknown" && track.side != detection.side) {
            cost += 0.08
        }
        if (track.classEvidence.keys.none { it == detection.name }) {
            cost += 0.035
        }
        return cost
    }

    private fun snapshot(track: Track): TrackedUnit {
        val ranked = track.classEvidence.entries.sortedByDescending { it.value }
        val best = ranked.firstOrNull()
        val total = ranked.sumOf { it.value.toDouble() }.toFloat()
        val secondScore = ranked.getOrNull(1)?.value ?: 0f
        val name = best?.key?.takeIf {
            track.hits >= 2 &&
                best.value >= 0.48f &&
                total > 0f &&
                best.value / total >= 0.68f &&
                best.value - secondScore >= 0.15f
        }

        val centerX = track.filter.x.toFloat()
        val centerY = track.filter.y.toFloat()
        val shiftX = centerX - track.boxCenterX
        val shiftY = centerY - track.boxCenterY
        return TrackedUnit(
            id = track.id,
            name = name,
            side = track.side,
            confidence = track.confidence,
            left = (track.left + shiftX).coerceIn(0f, 1f),
            top = (track.top + shiftY).coerceIn(0f, 1f),
            right = (track.right + shiftX).coerceIn(0f, 1f),
            bottom = (track.bottom + shiftY).coerceIn(0f, 1f)
        )
    }

    private fun validBox(detection: ArenaDetection): Boolean =
        detection.left.isFinite() && detection.top.isFinite() &&
            detection.right.isFinite() && detection.bottom.isFinite() &&
            detection.left >= 0f && detection.top >= 0f &&
            detection.right <= 1f && detection.bottom <= 1f &&
            detection.right > detection.left && detection.bottom > detection.top

    private fun boxIou(
        leftA: Float, topA: Float, rightA: Float, bottomA: Float,
        leftB: Float, topB: Float, rightB: Float, bottomB: Float
    ): Float {
        val intersectionWidth = max(0f, min(rightA, rightB) - max(leftA, leftB))
        val intersectionHeight = max(0f, min(bottomA, bottomB) - max(topA, topB))
        val intersection = intersectionWidth * intersectionHeight
        val areaA = max(0f, rightA - leftA) * max(0f, bottomA - topA)
        val areaB = max(0f, rightB - leftB) * max(0f, bottomB - topB)
        val union = areaA + areaB - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    private class ConstantVelocityFilter(x: Float, y: Float, timestamp: Long) {
        private val state = doubleArrayOf(x.toDouble(), y.toDouble(), 0.0, 0.0)
        private var covariance = Array(4) { row ->
            DoubleArray(4) { column ->
                when {
                    row != column -> 0.0
                    row < 2 -> 0.02
                    else -> 0.12
                }
            }
        }
        private var lastPrediction = timestamp
        val x: Double get() = state[0]
        val y: Double get() = state[1]

        fun predict(timestamp: Long) {
            val delta = ((timestamp - lastPrediction).coerceAtLeast(0L) / 1000.0)
                .coerceAtMost(0.75)
            if (delta <= 0.0) return

            val transition = identity(4).apply {
                this[0][2] = delta
                this[1][3] = delta
            }
            val predictedState = DoubleArray(4)
            for (row in 0..3) {
                for (column in 0..3) {
                    predictedState[row] += transition[row][column] * state[column]
                }
            }
            predictedState.copyInto(state)
            val predicted = multiply(multiply(transition, covariance), transpose(transition))
            val q = 0.18
            val d2 = delta * delta
            val d3 = d2 * delta
            val d4 = d2 * d2
            predicted[0][0] += q * d4 / 4.0
            predicted[0][2] += q * d3 / 2.0
            predicted[2][0] += q * d3 / 2.0
            predicted[2][2] += q * d2
            predicted[1][1] += q * d4 / 4.0
            predicted[1][3] += q * d3 / 2.0
            predicted[3][1] += q * d3 / 2.0
            predicted[3][3] += q * d2
            covariance = predicted
            lastPrediction = timestamp
        }

        fun update(measuredX: Float, measuredY: Float) {
            val measurementVariance = 0.006
            val s00 = covariance[0][0] + measurementVariance
            val s01 = covariance[0][1]
            val s10 = covariance[1][0]
            val s11 = covariance[1][1] + measurementVariance
            val determinant = s00 * s11 - s01 * s10
            if (abs(determinant) < 1e-12) return
            val inverse00 = s11 / determinant
            val inverse01 = -s01 / determinant
            val inverse10 = -s10 / determinant
            val inverse11 = s00 / determinant

            val gain = Array(4) { row ->
                doubleArrayOf(
                    covariance[row][0] * inverse00 + covariance[row][1] * inverse10,
                    covariance[row][0] * inverse01 + covariance[row][1] * inverse11
                )
            }
            val residualX = measuredX - state[0]
            val residualY = measuredY - state[1]
            for (row in 0..3) {
                state[row] += gain[row][0] * residualX + gain[row][1] * residualY
            }

            val adjustment = identity(4).apply {
                for (row in 0..3) {
                    this[row][0] -= gain[row][0]
                    this[row][1] -= gain[row][1]
                }
            }
            val updated = multiply(adjustment, covariance)
            for (row in 0..3) {
                for (column in row until 4) {
                    val symmetric = (updated[row][column] + updated[column][row]) / 2.0
                    updated[row][column] = symmetric
                    updated[column][row] = symmetric
                }
            }
            covariance = updated
        }

        private fun identity(size: Int): Array<DoubleArray> =
            Array(size) { row -> DoubleArray(size) { column -> if (row == column) 1.0 else 0.0 } }

        private fun transpose(matrix: Array<DoubleArray>): Array<DoubleArray> =
            Array(matrix[0].size) { row ->
                DoubleArray(matrix.size) { column -> matrix[column][row] }
            }

        private fun multiply(
            left: Array<DoubleArray>,
            right: Array<DoubleArray>
        ): Array<DoubleArray> =
            Array(left.size) { row ->
                DoubleArray(right[0].size) { column ->
                    var sum = 0.0
                    for (index in right.indices) sum += left[row][index] * right[index][column]
                    sum
                }
            }
    }

    private object Hungarian {
        fun solve(costs: Array<DoubleArray>): IntArray {
            if (costs.isEmpty()) return IntArray(0)
            val rows = costs.size
            val columns = costs[0].size
            require(columns >= rows)
            val rowPotential = DoubleArray(rows + 1)
            val columnPotential = DoubleArray(columns + 1)
            val columnOwner = IntArray(columns + 1)
            val previousColumn = IntArray(columns + 1)

            for (row in 1..rows) {
                columnOwner[0] = row
                var currentColumn = 0
                val minimum = DoubleArray(columns + 1) { Double.POSITIVE_INFINITY }
                val used = BooleanArray(columns + 1)
                do {
                    used[currentColumn] = true
                    val currentRow = columnOwner[currentColumn]
                    var delta = Double.POSITIVE_INFINITY
                    var nextColumn = 0
                    for (column in 1..columns) {
                        if (used[column]) continue
                        val reduced = costs[currentRow - 1][column - 1] -
                            rowPotential[currentRow] - columnPotential[column]
                        if (reduced < minimum[column]) {
                            minimum[column] = reduced
                            previousColumn[column] = currentColumn
                        }
                        if (minimum[column] < delta) {
                            delta = minimum[column]
                            nextColumn = column
                        }
                    }
                    for (column in 0..columns) {
                        if (used[column]) {
                            rowPotential[columnOwner[column]] += delta
                            columnPotential[column] -= delta
                        } else {
                            minimum[column] -= delta
                        }
                    }
                    currentColumn = nextColumn
                } while (columnOwner[currentColumn] != 0)

                do {
                    val nextColumn = previousColumn[currentColumn]
                    columnOwner[currentColumn] = columnOwner[nextColumn]
                    currentColumn = nextColumn
                } while (currentColumn != 0)
            }

            val result = IntArray(rows) { -1 }
            for (column in 1..columns) {
                val row = columnOwner[column]
                if (row != 0) result[row - 1] = column - 1
            }
            return result
        }
    }
}
