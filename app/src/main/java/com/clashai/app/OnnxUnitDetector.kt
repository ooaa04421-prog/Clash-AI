package com.clashai.app

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.floor
import kotlin.math.hypot

data class UnitDetectionResult(
    val name: String,
    val side: String,
    val confidence: Float,
    val x: Float,
    val y: Float,
    val showMarker: Boolean = true,
    val left: Float = 0f,
    val top: Float = 0f,
    val right: Float = 1f,
    val bottom: Float = 1f
)

class OnnxUnitDetector(
    private val assetManager: android.content.res.AssetManager
) : AutoCloseable {

    companion object {
        private const val INPUT_WIDTH = 352
        private const val INPUT_HEIGHT = 480
        private const val ROWS = 32
        private const val COLS = 18
        private const val MODEL_ROWS = 64
        private const val MODEL_COLS = 36
        private const val CHANNELS = 220
        private const val THRESHOLD = 0.40f
        private const val MERGE_RADIUS = 0.60f

        private val UNITS = listOf(
        "archer",
        "archer_queen",
        "balloon",
        "bandit",
        "barbarian",
        "barbarian_hut",
        "bat",
        "battle_healer",
        "battle_ram",
        "bomb_tower",
        "bomber",
        "bowler",
        "brawler",
        "cannon",
        "cannon_cart",
        "dark_prince",
        "dart_goblin",
        "electro_dragon",
        "electro_giant",
        "electro_spirit",
        "electro_wizard",
        "elite_barbarian",
        "elixir_collector",
        "elixir_golem_large",
        "elixir_golem_medium",
        "elixir_golem_small",
        "executioner",
        "fire_spirit",
        "firecracker",
        "fisherman",
        "flying_machine",
        "furnace",
        "giant",
        "giant_skeleton",
        "giant_snowball",
        "goblin",
        "goblin_cage",
        "goblin_drill",
        "goblin_hut",
        "golden_knight",
        "golem",
        "golemite",
        "guard",
        "heal_spirit",
        "hog",
        "hog_rider",
        "baby_dragon",
        "hunter",
        "ice_golem",
        "ice_spirit",
        "ice_wizard",
        "inferno_dragon",
        "inferno_tower",
        "knight",
        "lava_hound",
        "lava_pup",
        "little_prince",
        "lumberjack",
        "magic_archer",
        "mega_knight",
        "mega_minion",
        "mighty_miner",
        "miner",
        "minion",
        "minipekka",
        "monk",
        "mortar",
        "mother_witch",
        "musketeer",
        "night_witch",
        "pekka",
        "phoenix_egg",
        "phoenix_large",
        "phoenix_small",
        "prince",
        "princess",
        "ram_rider",
        "rascal_boy",
        "rascal_girl",
        "royal_ghost",
        "royal_giant",
        "royal_guardian",
        "royal_hog",
        "royal_recruit",
        "skeleton",
        "skeleton_dragon",
        "skeleton_king",
        "sparky",
        "spear_goblin",
        "tesla",
        "tombstone",
        "valkyrie",
        "wall_breaker",
        "witch",
        "wizard",
        "x_bow",
        "zappy",
        "berserker",
        "boss_bandit",
        "goblin_demolisher",
        "goblin_giant",
        "goblin_machine",
        "goblinstein",
        "goblinstein_doctor",
        "rune_giant",
        "skeleton_barrel",
        "spirit_empress",
        "spirit_empress_mounted",
        "suspicious_bush",
        "bomb"
        )

        // Buildings are retained for opponent-card history but never drawn as troops.
        private val BUILDING_UNITS = setOf(
            "barbarian_hut", "bomb_tower", "cannon", "elixir_collector", "furnace",
            "goblin_cage", "goblin_drill", "goblin_hut", "inferno_tower",
            "mortar", "tesla", "tombstone", "x_bow"
        )
        // Visual effects and dropped objects are not independent cards.
        private val NON_TROOP_UNITS = setOf("bomb", "giant_snowball")
    }

    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val modelBytes = assetManager.open("units_tiles.onnx").use { it.readBytes() }
        session = environment.createSession(modelBytes)
    }

    @Synchronized
    fun detect(rgb: ByteArray): List<UnitDetectionResult> {
        require(rgb.size == INPUT_WIDTH * INPUT_HEIGHT * 3) {
            "Expected RGB input 352x480"
        }

        val buffer = ByteBuffer.allocateDirect(rgb.size)
            .order(ByteOrder.nativeOrder())
        buffer.put(rgb)
        buffer.rewind()

        val tensor = OnnxTensor.createTensor(
            environment,
            buffer,
            longArrayOf(1, INPUT_HEIGHT.toLong(), INPUT_WIDTH.toLong(), 3),
            OnnxJavaType.UINT8
        )

        try {
            session.run(mapOf("images" to tensor)).use { result ->
                val probsTensor = result.get("tile_probs").orElseThrow() as OnnxTensor
                val offsetsTensor = result.get("foot_offsets").orElseThrow() as OnnxTensor

                val probs = FloatArray(CHANNELS * MODEL_ROWS * MODEL_COLS)
                val offsets = FloatArray(2 * MODEL_ROWS * MODEL_COLS)

                probsTensor.floatBuffer.get(probs)
                offsetsTensor.floatBuffer.get(offsets)

                return decode(probs, offsets)
            }
        } finally {
            tensor.close()
        }
    }

    private fun decode(
        probs: FloatArray,
        offsets: FloatArray
    ): List<UnitDetectionResult> {
        data class Candidate(
            val channel: Int,
            val score: Float,
            val footRow: Float,
            val footCol: Float
        )

        val candidates = ArrayList<Candidate>()

        for (channel in 0 until CHANNELS) {
            for (row in 0 until MODEL_ROWS) {
                for (col in 0 until MODEL_COLS) {
                    val index = (channel * MODEL_ROWS + row) * MODEL_COLS + col
                    val score = probs[index]
                    if (score < THRESHOLD) continue

                    val cell = row * MODEL_COLS + col
                    val footRow = (row + offsets[cell]) / 2f
                    val footCol = (col + offsets[MODEL_ROWS * MODEL_COLS + cell]) / 2f

                    if (!footRow.isFinite() || !footCol.isFinite()) continue
                    if (footRow < 0f || footRow >= ROWS ||
                        footCol < 0f || footCol >= COLS) continue

                    candidates.add(Candidate(channel, score, footRow, footCol))
                }
            }
        }

        candidates.sortByDescending { it.score }

        val kept = ArrayList<Candidate>()
        for (candidate in candidates) {
            val side = candidate.channel % 2
            val tooClose = kept.any {
                it.channel == candidate.channel &&
                hypot(
                    (it.footRow - candidate.footRow).toDouble(),
                    (it.footCol - candidate.footCol).toDouble()
                ) < MERGE_RADIUS
            }
            if (!tooClose) kept.add(candidate)
        }

        return kept
            .filter { candidate ->
                val name = UNITS[candidate.channel / 2]
                name !in NON_TROOP_UNITS || name in BUILDING_UNITS
            }
            .map { item ->
                val unitIndex = item.channel / 2
                val name = UNITS[unitIndex]
                UnitDetectionResult(
                    name = name,
                    side = if (item.channel % 2 == 0) "ally" else "enemy",
                    confidence = item.score,
                    x = item.footCol - 0.5f,
                    y = ROWS - 0.5f - item.footRow,
                    showMarker = name !in BUILDING_UNITS
                )
            }
    }

    override fun close() {
        session.close()
    }
}
