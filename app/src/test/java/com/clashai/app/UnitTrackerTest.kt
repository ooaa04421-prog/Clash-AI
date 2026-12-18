package com.clashai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UnitTrackerTest {
    @Test
    fun keepsIdentityWhenDetectorClassFlips() {
        val tracker = UnitTracker()
        val first = tracker.update(listOf(detection("archer", 0.72f, 0.40f)), 1_000L)
        assertTrue(first.isEmpty())

        val second = tracker.update(listOf(detection("knight", 0.72f, 0.41f)), 1_300L)
        assertEquals(1, second.size)
        val id = second.single().id
        assertNull(second.single().name)

        val third = tracker.update(listOf(detection("archer", 0.82f, 0.42f)), 1_600L)
        assertEquals(1, third.size)
        assertEquals(id, third.single().id)
        assertEquals("archer", third.single().name)
    }

    @Test
    fun maintainsSeparateTracksForTwoNearbyUnits() {
        val tracker = UnitTracker()
        val first = tracker.update(
            listOf(
                detection("skeleton", 0.85f, 0.35f),
                detection("skeleton", 0.85f, 0.62f)
            ),
            2_000L
        )
        assertEquals(2, first.size)
        assertNotEquals(first[0].id, first[1].id)

        val second = tracker.update(
            listOf(
                detection("skeleton-evolution", 0.78f, 0.36f),
                detection("skeleton", 0.80f, 0.61f)
            ),
            2_300L
        )
        assertEquals(2, second.size)
        assertEquals(first.map { it.id }.toSet(), second.map { it.id }.toSet())
    }

    @Test
    fun suppressesOverlappingDifferentClassHypotheses() {
        val tracker = UnitTracker()
        val result = tracker.update(
            listOf(
                detection("archer", 0.82f, 0.50f),
                detection("musketeer", 0.78f, 0.50f)
            ),
            2_500L
        )
        assertEquals(1, result.size)
    }

    @Test
    fun removesMarkerAfterDetectionDisappears() {
        val tracker = UnitTracker()
        tracker.update(listOf(detection("musketeer", 0.9f, 0.5f)), 3_000L)
        assertEquals(1, tracker.update(emptyList(), 3_100L).size)
        assertTrue(tracker.update(emptyList(), 3_500L).isEmpty())
    }

    private fun detection(name: String, confidence: Float, x: Float) = ArenaDetection(
        name = name,
        category = "troop",
        confidence = confidence,
        arenaX = x,
        arenaY = 0.45f,
        left = x - 0.035f,
        top = 0.40f,
        right = x + 0.035f,
        bottom = 0.50f
    )
}
