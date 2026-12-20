package com.clashai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class ArenaPostProcessorTest {
    private fun detection(
        name: String,
        confidence: Float,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float
    ) = ArenaDetection(
        name = name,
        category = "troop",
        confidence = confidence,
        arenaX = (left + right) / 2f,
        arenaY = (top + bottom) / 2f,
        left = left,
        top = top,
        right = right,
        bottom = bottom
    )

    @Test
    fun mapsKataCropIntoAppArenaCoordinates() {
        val source = NormalizedCrop(0.02f, 0.07f, 0.98f, 0.76f)
        val target = NormalizedCrop(0.025f, 0.115f, 0.975f, 0.842f)
        val input = NormalizedArenaBox(0.5f, 0.5f, 0.4f, 0.4f, 0.6f, 0.6f)

        val mapped = ArenaPostProcessor.mapBoxBetweenCrops(input, source, target)

        assertNotNull(mapped)
        assertEquals(0.5f, mapped!!.centerX, 0.0001f)
        assertEquals((0.07f + 0.5f * 0.69f - 0.115f) / 0.727f, mapped.centerY, 0.0001f)
    }

    @Test
    fun classAgnosticNmsSuppressesOverlappingDifferentLabels() {
        val high = detection("knight", 0.91f, 0.1f, 0.1f, 0.5f, 0.5f)
        val duplicate = detection("ice_wizard", 0.82f, 0.11f, 0.11f, 0.49f, 0.49f)

        val result = ArenaPostProcessor.classAgnosticNms(listOf(duplicate, high), 0.55f, 40)

        assertEquals(1, result.size)
        assertEquals("knight", result.single().name)
    }

    @Test
    fun classAgnosticNmsKeepsSeparateUnitsAndHonorsLimit() {
        val first = detection("knight", 0.9f, 0.05f, 0.05f, 0.2f, 0.2f)
        val second = detection("hog_rider", 0.8f, 0.7f, 0.7f, 0.9f, 0.9f)

        val result = ArenaPostProcessor.classAgnosticNms(listOf(first, second), 0.55f, 1)

        assertEquals(1, result.size)
        assertEquals("knight", result.single().name)
    }

    @Test
    fun rejectsDegenerateMappedBoxes() {
        val source = NormalizedCrop(0.2f, 0.2f, 0.8f, 0.8f)
        val target = NormalizedCrop(0.2f, 0.2f, 0.8f, 0.8f)
        val invalid = NormalizedArenaBox(0.5f, 0.5f, 0.6f, 0.6f, 0.4f, 0.4f)

        assertNull(ArenaPostProcessor.mapBoxBetweenCrops(invalid, source, target))
    }
}
