package com.clashai.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.GradientDrawable
import org.json.JSONObject
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import java.nio.ByteBuffer
import kotlin.math.hypot

class OverlayCaptureService : Service() {
    companion object {
        const val EXTRA_RESULT_CODE = "projection_result_code"
        const val EXTRA_RESULT_DATA = "projection_result_data"
        private const val CHANNEL_ID = "clash_ai_capture"
        private const val NOTIFICATION_ID = 73
        private const val MODEL_SCREEN_WIDTH = 368
        private const val MODEL_SCREEN_HEIGHT = 652
        private const val CROP_LEFT = 8
        private const val CROP_TOP = 33
        private const val CROP_WIDTH = 352
        private const val CROP_HEIGHT = 480
        private const val INFERENCE_INTERVAL_MS = 300L
    }

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var windowManager: WindowManager? = null
    private var overlay: View? = null
    private var markersOverlay: View? = null
    private var markersView: UnitMarkersView? = null
    private var elixirText: TextView? = null
    private val segmentViews = mutableListOf<ElixirSegmentView>()
    private val enemyCardSlots = mutableListOf<TextView>()
    private val playedEnemyCards = mutableListOf<String>()
    private val unitToCards = mutableMapOf<String, MutableList<String>>()
    private val cardDisplayNames = mutableMapOf<String, String>()
    private var detector: OnnxArenaDetector? = null
    private var kataDetector: OnnxKataCRDetector? = null
    private var unitDetector: OnnxUnitDetector? = null
    // Load the legacy detector once, only when KataCR returns no troop detections.
    private var fallbackInitializationAttempted = false
    private val spellTracks = mutableListOf<SpellTrack>()
    private val spellCardCooldowns = mutableMapOf<String, Long>()

    private data class UnitTrack(
        var name: String, val side: String,
        var x: Float, var y: Float,
        var vx: Float, var vy: Float,
        var confidence: Float, var hits: Int,
        var lastSeen: Long,
        var showMarker: Boolean,
        var left: Float, var top: Float, var right: Float, var bottom: Float,
        val nameScores: MutableMap<String, Float> = mutableMapOf()
    )
    private data class EnemyTrack(var name: String, var x: Float, var y: Float, var lastSeen: Long, var hits: Int = 1, var maxConfidence: Float = 0f, var charged: Boolean = false)
    private data class SpellTrack(var name: String, var x: Float, var y: Float, val startY: Float, var lowestY: Float, var lastSeen: Long, var hits: Int = 1, var maxConfidence: Float = 0f, var charged: Boolean = false)
    private val unitTracks = mutableListOf<UnitTrack>()
    private val enemyTracks = mutableListOf<EnemyTrack>()
    private var estimatedElixir = 5f
    private var lastElixirUpdate = 0L
    private val elixirCosts = mapOf(
        "archer" to 3,"archer_queen" to 5,"balloon" to 5,"bandit" to 3,"barbarian" to 5,
        "bat" to 2,"battle_healer" to 4,"battle_ram" to 4,"bomber" to 2,"bowler" to 5,
        "brawler" to 4,"cannon_cart" to 5,"dark_prince" to 4,"dart_goblin" to 3,
        "electro_dragon" to 5,"electro_giant" to 7,"electro_spirit" to 1,"electro_wizard" to 4,
        "elite_barbarian" to 6,"elixir_golem_large" to 3,"elixir_golem_medium" to 3,
        "elixir_golem_small" to 3,"executioner" to 5,"fire_spirit" to 1,"firecracker" to 3,
        "fisherman" to 4,"flying_machine" to 4,"giant" to 5,"giant_skeleton" to 6,
        "goblin" to 2,"golden_knight" to 4,"golem" to 8,"golemite" to 2,"guard" to 3,
        "heal_spirit" to 1,"hog" to 4,"hog_rider" to 4,"baby_dragon" to 4,"hunter" to 4,
        "ice_golem" to 2,"ice_spirit" to 1,"ice_wizard" to 3,"inferno_dragon" to 4,
        "knight" to 3,"lava_hound" to 7,"lava_pup" to 1,"little_prince" to 3,
        "lumberjack" to 4,"magic_archer" to 4,"mega_knight" to 7,"mega_minion" to 3,
        "mighty_miner" to 4,"miner" to 3,"minion" to 3,"minipekka" to 4,"monk" to 5,
        "mother_witch" to 4,"musketeer" to 4,"night_witch" to 4,"pekka" to 7,
        "phoenix_large" to 4,"phoenix_small" to 4,"prince" to 5,"princess" to 3,
        "ram_rider" to 5,"rascal_boy" to 3,"rascal_girl" to 3,"royal_ghost" to 3,
        "royal_giant" to 6,"royal_guardian" to 3,"royal_hog" to 5,"royal_recruit" to 7,
        "skeleton" to 1,"skeleton_dragon" to 4,"skeleton_king" to 4,"sparky" to 6,
        "spear_goblin" to 2,"valkyrie" to 4,"wall_breaker" to 2,"witch" to 5,
        "wizard" to 5,"zappy" to 4,"berserker" to 2,"boss_bandit" to 6,
        "goblin_demolisher" to 4,"goblin_giant" to 6,"goblin_machine" to 5,
        "goblinstein" to 5,"goblinstein_doctor" to 2,"rune_giant" to 5,
        "skeleton_barrel" to 3,"spirit_empress" to 6,"spirit_empress_mounted" to 6,
        "suspicious_bush" to 2
    )

    private var analysisThread: HandlerThread? = null
    private var analysisHandler: Handler? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private var lastInferenceAt = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        createNotificationChannel()
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(
                NOTIFICATION_ID, notification,
                android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            )
        } else startForeground(NOTIFICATION_ID, notification)

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, 0) ?: 0
        val resultData = intent?.getParcelableExtra<Intent>(EXTRA_RESULT_DATA)
        if (resultCode != 0 && resultData != null) startCapture(resultCode, resultData)
        return START_NOT_STICKY
    }

    private fun startCapture(resultCode: Int, resultData: Intent) {
        try {
            // ONNX models are large. Never create sessions or read model assets on
            // the service's main thread: doing so can trigger an Android ANR.
            analysisThread = HandlerThread("ClashAI-UnitAnalysis").apply { start() }
            analysisHandler = Handler(analysisThread!!.looper)

            // Create the visible overlay before loading any large ONNX model.
            // This keeps the controls available even if model initialization fails.
            val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            projection = manager.getMediaProjection(resultCode, resultData)
            projection?.registerCallback(object : MediaProjection.Callback() {
                override fun onStop() { stopSelf() }
            }, mainHandler)

            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            (getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(metrics)
            val width = metrics.widthPixels.coerceAtLeast(1)
            val height = metrics.heightPixels.coerceAtLeast(1)
            val density = metrics.densityDpi

            imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2)
            imageReader?.setOnImageAvailableListener({ reader ->
                val image = try { reader.acquireLatestImage() } catch (_: Exception) { null }
                    ?: return@setOnImageAvailableListener
                val now = SystemClock.elapsedRealtime()
                if (now - lastInferenceAt < INFERENCE_INTERVAL_MS) {
                    image.close()
                    return@setOnImageAvailableListener
                }
                lastInferenceAt = now
                try {
                    // Prefer KataCR, but do not treat an empty prediction as a successful
                    // troop scan. In that case, lazily run the legacy arena detector.
                    val kataArena = try {
                        kataDetector?.detect(image).orEmpty()
                    } catch (modelError: Throwable) {
                        showAnalysisError("تعذر تحليل إطار KataCR: ${modelError.message ?: modelError.javaClass.simpleName}")
                        emptyList()
                    }
                    val kataTroops = buildKataCRTroopDetections(kataArena)
                    var fallbackArena: List<ArenaDetection> = emptyList()
                    val raw = if (kataDetector == null) {
                        fallbackArena = detector?.detect(image).orEmpty()
                        buildVerifiedTroopDetections(fallbackArena, image)
                    } else if (kataTroops.isNotEmpty()) {
                        kataTroops
                    } else {
                        if (detector == null && !fallbackInitializationAttempted) {
                            fallbackInitializationAttempted = true
                            try {
                                detector = OnnxArenaDetector(assets)
                            } catch (fallbackError: Throwable) {
                                showAnalysisError("لم يكتشف KataCR جنوداً وتعذر تشغيل النموذج الاحتياطي: ${fallbackError.message ?: fallbackError.javaClass.simpleName}")
                            }
                        }
                        fallbackArena = try {
                            detector?.detect(image).orEmpty()
                        } catch (fallbackError: Throwable) {
                            showAnalysisError("تعذر تشغيل الكشف الاحتياطي: ${fallbackError.message ?: fallbackError.javaClass.simpleName}")
                            emptyList()
                        }
                        val fallbackTroops = buildVerifiedTroopDetections(fallbackArena, image)
                        if (fallbackTroops.isNotEmpty()) fallbackTroops else kataTroops
                    }
                    val detections = confirmDetections(raw, now)
                    updateElixirEstimate(detections, now)
                    updateSpellHistory((kataArena + fallbackArena).filter { it.category == "spell" }, now)
                    showDetections(detections, image.width, image.height)
                } catch (e: Exception) {
                    showAnalysisError(e.message ?: "تعذر تحليل الصورة")
                } finally {
                    image.close()
                }
            }, analysisHandler)

            showOverlay(width, height)

            virtualDisplay = projection?.createVirtualDisplay(
                "ClashAI-ScreenCapture", width, height, density,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                imageReader?.surface, null, analysisHandler
            )

            // Load models only after the overlay is already visible. A model failure
            // must not terminate the capture service or remove the overlay.
            analysisHandler?.post {
                try {
                    kataDetector = try {
                        OnnxKataCRDetector(assets)
                    } catch (modelError: Throwable) {
                        showAnalysisError("تعذر تحميل نموذج KataCR: ${modelError.message ?: modelError.javaClass.simpleName}")
                        null
                    }
                    if (kataDetector == null) {
                        try {
                            detector = OnnxArenaDetector(assets)
                            unitDetector = OnnxUnitDetector(assets)
                        } catch (fallbackError: Throwable) {
                            detector?.close()
                            detector = null
                            unitDetector?.close()
                            unitDetector = null
                            showAnalysisError("الشريط يعمل، لكن تعذر تحميل نموذج الكشف: ${fallbackError.message ?: fallbackError.javaClass.simpleName}")
                        }
                    }
                    try { loadOpponentCardDatabase() } catch (_: Throwable) { }
                } catch (fatalModelError: Throwable) {
                    showAnalysisError("الشريط يعمل دون التعرف على الجنود: ${fatalModelError.message ?: fatalModelError.javaClass.simpleName}")
                }
            }
        } catch (e: Throwable) {
            showAnalysisError("تعذر تشغيل التقاط الشاشة: ${e.message ?: e.javaClass.simpleName}")
            stopSelf()
        }
    }

    private fun makeModelInput(image: Image): ByteArray {
        val plane = image.planes[0]
        val buffer: ByteBuffer = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val output = ByteArray(CROP_WIDTH * CROP_HEIGHT * 3)
        for (y in 0 until CROP_HEIGHT) {
            val sourceY = (((CROP_TOP + y + 0.5f) * image.height) / MODEL_SCREEN_HEIGHT)
                .toInt().coerceIn(0, image.height - 1)
            for (x in 0 until CROP_WIDTH) {
                val sourceX = (((CROP_LEFT + x + 0.5f) * image.width) / MODEL_SCREEN_WIDTH)
                    .toInt().coerceIn(0, image.width - 1)
                val sourceIndex = sourceY * rowStride + sourceX * pixelStride
                val targetIndex = (y * CROP_WIDTH + x) * 3
                output[targetIndex] = buffer.get(sourceIndex)
                output[targetIndex + 1] = buffer.get(sourceIndex + 1)
                output[targetIndex + 2] = buffer.get(sourceIndex + 2)
            }
        }
        return output
    }

    private fun canonicalUnitName(rawName: String): String {
        val name = rawName.replace('-', '_')
        return when (name) {
            "minipekka" -> "mini_pekka"
            "phoenix_large" -> "phoenix_big"
            "brawler" -> "goblin_brawler"
            "elixir_golem_large" -> "elixir_golem_big"
            "elixir_golem_medium" -> "elixir_golem_mid"
            else -> name
        }
    }

    private fun buildKataCRTroopDetections(arena: List<ArenaDetection>): List<UnitDetectionResult> {
        return arena.asSequence()
            .filter { it.category == "troop" && it.side != "unknown" }
            .map { d ->
                UnitDetectionResult(
                    name = canonicalUnitName(d.name),
                    side = d.side,
                    confidence = d.confidence,
                    x = (d.arenaX * 18f - 0.5f).coerceIn(0f, 17.5f),
                    y = (31.5f - d.arenaY * 32f).coerceIn(0f, 31.5f),
                    showMarker = true,
                    left = d.left,
                    top = d.top,
                    right = d.right,
                    bottom = d.bottom
                )
            }
            .toList()
    }

    private fun buildVerifiedTroopDetections(
        arena: List<ArenaDetection>,
        image: Image
    ): List<UnitDetectionResult> {
        // YOLO is the primary detector. The tile model is an optional verifier,
        // never a hard gate: a coordinate or label mismatch must not erase every troop.
        val yoloCandidates = arena.filter { it.category == "troop" }
        if (yoloCandidates.isEmpty()) return emptyList()

        // If the tile model fails on this frame, continue with YOLO detections.
        val unitCandidates = try {
            unitDetector?.detect(makeModelInput(image))
                ?.filter { it.showMarker && it.confidence >= 0.40f }
                .orEmpty()
        } catch (_: Exception) {
            emptyList()
        }

        val usedUnits = mutableSetOf<Int>()
        return yoloCandidates.map { yolo ->
            val side = if (yolo.arenaY <= 0.5f) "enemy" else "ally"
            val yoloName = canonicalUnitName(yolo.name.removeSuffix("_evolution"))
            val yoloGridX = yolo.arenaX * 18f - 0.5f
            val yoloGridY = 31.5f - yolo.arenaY * 32f

            val matchingUnit = unitCandidates.indices
                .filter { index ->
                    if (index in usedUnits) return@filter false
                    val unit = unitCandidates[index]
                    if (unit.side != side || canonicalUnitName(unit.name) != yoloName) {
                        return@filter false
                    }
                    val screenX = (CROP_LEFT + ((unit.x + 0.5f) / 18f) * CROP_WIDTH) / MODEL_SCREEN_WIDTH
                    val screenY = (CROP_TOP + ((31.5f - unit.y) / 32f) * CROP_HEIGHT) / MODEL_SCREEN_HEIGHT
                    val arenaX = (screenX - 0.025f) / 0.95f
                    val arenaY = (screenY - 0.115f) / 0.727f
                    if (arenaX !in 0f..1f || arenaY !in 0f..1f) return@filter false
                    val tileX = arenaX * 18f - 0.5f
                    val tileY = 31.5f - arenaY * 32f
                    hypot((tileX - yoloGridX).toDouble(), (tileY - yoloGridY).toDouble()) <= 3.75
                }
                .minByOrNull { index ->
                    val unit = unitCandidates[index]
                    val screenX = (CROP_LEFT + ((unit.x + 0.5f) / 18f) * CROP_WIDTH) / MODEL_SCREEN_WIDTH
                    val screenY = (CROP_TOP + ((31.5f - unit.y) / 32f) * CROP_HEIGHT) / MODEL_SCREEN_HEIGHT
                    val tileX = ((screenX - 0.025f) / 0.95f) * 18f - 0.5f
                    val tileY = 31.5f - ((screenY - 0.115f) / 0.727f) * 32f
                    hypot((tileX - yoloGridX).toDouble(), (tileY - yoloGridY).toDouble())
                }

            val tile = matchingUnit?.let { index ->
                usedUnits.add(index)
                unitCandidates[index]
            }
            // Keep YOLO's actual class and box. A tile match can reinforce confidence,
            // but lack of a match never suppresses a visible YOLO troop.
            val finalName = if (
                yolo.name.endsWith("_evolution") && yolo.confidence >= 0.70f
            ) yolo.name else yoloName

            UnitDetectionResult(
                name = finalName,
                side = side,
                confidence = if (tile != null) maxOf(yolo.confidence, tile.confidence)
                    else yolo.confidence,
                x = yoloGridX,
                y = yoloGridY,
                showMarker = true,
                left = yolo.left,
                top = yolo.top,
                right = yolo.right,
                bottom = yolo.bottom
            )
        }
    }

    // Match only the same class. Box overlap is preferred; center distance is a
    // fallback for fast movement between sampled frames.
    private fun boxIoU(a: UnitDetectionResult, b: UnitDetectionResult): Float {
        val iw = (minOf(a.right, b.right) - maxOf(a.left, b.left)).coerceAtLeast(0f)
        val ih = (minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)).coerceAtLeast(0f)
        val intersection = iw * ih
        val areaA = (a.right - a.left).coerceAtLeast(0f) * (a.bottom - a.top).coerceAtLeast(0f)
        val areaB = (b.right - b.left).coerceAtLeast(0f) * (b.bottom - b.top).coerceAtLeast(0f)
        val union = areaA + areaB - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    private fun confirmDetections(raw: List<UnitDetectionResult>, now: Long): List<UnitDetectionResult> {
        // Keep a short grace period only; stale boxes must not trail behind moving troops.
        unitTracks.removeAll { now - it.lastSeen > 650L }
        val used = mutableSetOf<Int>()

        for (d in raw) {
            val matchIndex = unitTracks.indices
                .filter { index ->
                    val t = unitTracks[index]
                    if (index in used || t.name != d.name || now - t.lastSeen > 550L) {
                        false
                    } else {
                        val age = ((now - t.lastSeen).coerceAtLeast(0L) / 1000f).coerceAtMost(0.55f)
                        val predictedX = t.x + t.vx * age
                        val predictedY = t.y + t.vy * age
                        val distance = hypot((predictedX - d.x).toDouble(), (predictedY - d.y).toDouble())
                        val overlap = boxIoU(
                            UnitDetectionResult(t.name, t.side, t.confidence, t.x, t.y,
                                t.showMarker, t.left, t.top, t.right, t.bottom),
                            d
                        )
                        overlap >= 0.025f || distance <= 1.65f
                    }
                }
                .maxByOrNull { index ->
                    val t = unitTracks[index]
                    val age = ((now - t.lastSeen).coerceAtLeast(0L) / 1000f).coerceAtMost(0.55f)
                    val predictedX = t.x + t.vx * age
                    val predictedY = t.y + t.vy * age
                    val distance = hypot((predictedX - d.x).toDouble(), (predictedY - d.y).toDouble())
                    val oldBox = UnitDetectionResult(t.name, t.side, t.confidence, t.x, t.y,
                        t.showMarker, t.left, t.top, t.right, t.bottom)
                    boxIoU(oldBox, d) * 3f - distance * 0.15f
                }

            if (matchIndex == null) {
                val track = UnitTrack(
                    name = d.name, side = d.side, x = d.x, y = d.y,
                    vx = 0f, vy = 0f, confidence = d.confidence, hits = 1,
                    lastSeen = now, showMarker = true,
                    left = d.left, top = d.top, right = d.right, bottom = d.bottom
                )
                unitTracks.add(track)
                used.add(unitTracks.lastIndex)
            } else {
                used.add(matchIndex)
                val t = unitTracks[matchIndex]
                val dt = ((now - t.lastSeen).coerceAtLeast(1L) / 1000f).coerceAtLeast(0.05f)
                val measuredVx = ((d.x - t.x) / dt).coerceIn(-7f, 7f)
                val measuredVy = ((d.y - t.y) / dt).coerceIn(-7f, 7f)
                t.vx = t.vx * 0.25f + measuredVx * 0.75f
                t.vy = t.vy * 0.25f + measuredVy * 0.75f
                t.x = t.x * 0.20f + d.x * 0.80f
                t.y = t.y * 0.20f + d.y * 0.80f

                // Use the newest detector box strongly so the outline follows the troop,
                // rather than lagging behind it through heavy smoothing.
                t.left = t.left * 0.15f + d.left * 0.85f
                t.top = t.top * 0.15f + d.top * 0.85f
                t.right = t.right * 0.15f + d.right * 0.85f
                t.bottom = t.bottom * 0.15f + d.bottom * 0.85f
                t.confidence = maxOf(d.confidence, t.confidence * 0.90f).coerceAtMost(0.99f)
                t.showMarker = true
                t.hits++
                t.lastSeen = now
            }
        }

        return unitTracks
            .filter { now - it.lastSeen <= 500L && (it.hits >= 2 || it.confidence >= 0.58f) }
            .map { t ->
                UnitDetectionResult(
                    name = t.name,
                    side = t.side,
                    confidence = t.confidence,
                    x = t.x.coerceIn(0f, 17.5f),
                    y = t.y.coerceIn(0f, 31.5f),
                    showMarker = t.showMarker,
                    left = t.left, top = t.top, right = t.right, bottom = t.bottom
                )
            }
    }

    // Keep opponent card history, but do not publish an elixir estimate until
    // a reliable elixir-bar recognizer is integrated and validated.
    private fun updateElixirEstimate(detections: List<UnitDetectionResult>, now: Long) {
        enemyTracks.removeAll { now - it.lastSeen > 3500L }
        for (d in detections.filter { it.side == "enemy" }) {
            val p = enemyTracks.firstOrNull {
                val distance = hypot((it.x - d.x).toDouble(), (it.y - d.y).toDouble())
                distance < 2.4 && (it.name == d.name || distance < 1.15)
            }
            if (p == null) {
                val track = EnemyTrack(d.name, d.x, d.y, now, maxConfidence = d.confidence)
                enemyTracks.add(track)
                if (d.confidence >= 0.75f) {
                    track.charged = true
                    recordEnemyCard(d.name)
                }
            } else {
                p.name = d.name
                p.x = d.x
                p.y = d.y
                p.lastSeen = now
                p.hits++
                p.maxConfidence = maxOf(p.maxConfidence, d.confidence)
                if (!p.charged && (p.hits >= 2 || p.maxConfidence >= 0.75f)) {
                    p.charged = true
                    recordEnemyCard(p.name)
                }
            }
        }
        mainHandler.post {
            elixirText?.text = "إكسير الخصم غير متاح حتى التحقق"
            segmentViews.forEach { it.fraction = 0f }
        }
    }

    // Card mapping adapted from ClashRoyaleBuildABot game data.
    // Spell cards are skipped until a dedicated spell recognizer is integrated.
    private fun loadOpponentCardDatabase() {
        if (unitToCards.isNotEmpty()) return
        val root = assets.open("game_data.json").bufferedReader().use { JSONObject(it.readText()) }
        val catalog = root.optJSONObject("catalog")
        val cards = root.getJSONObject("cards")
        val keys = cards.keys()
        while (keys.hasNext()) {
            val cardName = keys.next()
            val card = cards.getJSONObject(cardName)
            val metadata = catalog?.optJSONObject(card.optJSONObject("catalog")?.optString("key") ?: cardName)
            val embedded = card.optJSONObject("catalog")
            cardDisplayNames[cardName] = embedded?.optString("name")?.takeIf { !it.isNullOrBlank() }
                ?: metadata?.optString("name")?.takeIf { !it.isNullOrBlank() }
                ?: cardName.replace('_', ' ')
            if (card.optString("type") == "spell") continue
            val units = card.optJSONArray("units") ?: continue
            for (i in 0 until units.length()) {
                val unitName = units.optString(i)
                if (unitName.isNotBlank()) unitToCards.getOrPut(unitName) { mutableListOf() }.add(cardName)
            }
        }
    }

    private fun recordEnemyCard(unitName: String) {
        val baseName = unitName.removeSuffix("_evolution")
        val matches = unitToCards[unitName].orEmpty().ifEmpty { unitToCards[baseName].orEmpty() }
        val cardName = when {
            unitName in matches -> unitName
            matches.size == 1 -> matches.first()
            else -> null
        } ?: return
        appendEnemyCard(cardName)
    }

    private fun appendEnemyCard(cardName: String) {
        if (cardName in playedEnemyCards) return
        if (playedEnemyCards.size == 8) playedEnemyCards.removeAt(0)
        playedEnemyCards.add(cardName)
        mainHandler.post {
            enemyCardSlots.forEachIndexed { index, slot ->
                val value = playedEnemyCards.getOrNull(index)
                slot.text = value?.let { cardDisplayNames[it] ?: it.replace('_', ' ') } ?: "—"
                slot.alpha = if (value == null) 0.42f else 1f
                slot.contentDescription = value?.let { cardDisplayNames[it] ?: it } ?: "خانة فارغة"
            }
        }
    }

    // Only attribute visible projectile spells when they are tracked from the opponent
    // backfield and move down toward the player's side. Stationary effects are not attributed.
    private val directionalEnemySpells = setOf(
        "arrows", "barbarian_barrel", "fireball", "giant_snowball",
        "goblin_barrel", "royal_delivery", "the_log"
    )

    private fun updateSpellHistory(detections: List<ArenaDetection>, now: Long) {
        spellTracks.removeAll { now - it.lastSeen > 1800L }
        val used = mutableSetOf<Int>()

        for (d in detections) {
            if (d.name !in directionalEnemySpells || d.side != "enemy") continue

            val matchIndex = spellTracks.indices
                .filter { index ->
                    val t = spellTracks[index]
                    val distance = hypot((t.x - d.arenaX).toDouble(), (t.y - d.arenaY).toDouble())
                    index !in used && t.name == d.name &&
                        distance < 0.22 && now - t.lastSeen <= 1650L
                }
                .minByOrNull { index ->
                    val t = spellTracks[index]
                    hypot((t.x - d.arenaX).toDouble(), (t.y - d.arenaY).toDouble())
                }

            val track = if (matchIndex == null) {
                if (d.arenaY > 0.38f) continue
                SpellTrack(
                    name = d.name,
                    x = d.arenaX,
                    y = d.arenaY,
                    startY = d.arenaY,
                    lowestY = d.arenaY,
                    lastSeen = now,
                    maxConfidence = d.confidence
                ).also {
                    spellTracks.add(it)
                    used.add(spellTracks.lastIndex)
                }
            } else {
                used.add(matchIndex)
                spellTracks[matchIndex].also {
                    it.x = d.arenaX
                    it.y = d.arenaY
                    it.lowestY = maxOf(it.lowestY, d.arenaY)
                    it.lastSeen = now
                    it.hits++
                    it.maxConfidence = maxOf(it.maxConfidence, d.confidence)
                }
            }

            val travelledTowardPlayer = track.lowestY - track.startY
            val confirmed = track.hits >= 2 &&
                track.maxConfidence >= 0.64f &&
                travelledTowardPlayer >= 0.055f

            if (!track.charged && confirmed) {
                track.charged = true
                val last = spellCardCooldowns[d.name] ?: 0L
                if (now - last >= 4500L) {
                    spellCardCooldowns[d.name] = now
                    appendEnemyCard(d.name)
                }
            }
        }
    }

    private fun showDetections(detections: List<UnitDetectionResult>, imageWidth: Int, imageHeight: Int) {
        mainHandler.post {
            markersView?.update(detections.filter { it.showMarker }, imageWidth, imageHeight)
        }
    }

    private fun showAnalysisError(message: String) {
        mainHandler.post {
            elixirText?.text = message.take(180)
            android.widget.Toast.makeText(applicationContext, message.take(180), android.widget.Toast.LENGTH_LONG).show()
        }
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun showOverlay(screenWidth: Int, screenHeight: Int) {
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager

        // Transparent, non-touchable layer: one independently drawn marker for every troop.
        val markerLayer = UnitMarkersView(this)
        val markerParams = WindowManager.LayoutParams(
            screenWidth, screenHeight,
            if (Build.VERSION.SDK_INT >= 26) WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            else @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply { gravity = Gravity.TOP or Gravity.START }
        try {
            windowManager?.addView(markerLayer, markerParams)
            markersOverlay = markerLayer
            markersView = markerLayer
        } catch (markerError: Throwable) {
            markersView = null
            showAnalysisError("تعذر إنشاء طبقة الجنود: ${markerError.message ?: markerError.javaClass.simpleName}")
        }

        // Compact standalone elixir panel. No troop list or debug text in this panel.
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(9), dp(6), dp(9), dp(7))
            setBackgroundColor(0xD91A1428.toInt())
        }
        elixirText = TextView(this).apply {
            text = "إكسير الخصم • تقديري: بانتظار الرصد"
            textSize = 11f
            setTextColor(0xFFFFD36A.toInt())
            gravity = Gravity.CENTER
        }
        val segments = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(0, dp(5), 0, 0)
        }
        segmentViews.clear()
        repeat(10) {
            val segment = ElixirSegmentView(this)
            segmentViews.add(segment)
            val params = LinearLayout.LayoutParams(dp(13), dp(8))
            if (it > 0) params.leftMargin = dp(2)
            segments.addView(segment, params)
        }
        root.addView(elixirText)
        root.addView(segments)

        val cardsTitle = TextView(this).apply {
            text = "بطاقات الخصم المكتشفة"
            textSize = 9f
            setTextColor(0xFFE7DDF5.toInt())
            gravity = Gravity.CENTER
            setPadding(0, dp(5), 0, dp(3))
        }
        val cardsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        enemyCardSlots.clear()
        repeat(8) {
            val slot = TextView(this).apply {
                text = "—"
                textSize = 7f
                maxLines = 2
                gravity = Gravity.CENTER
                setTextColor(0xFFFFFFFF.toInt())
                setPadding(dp(1), dp(3), dp(1), dp(3))
                background = GradientDrawable().apply {
                    setColor(0xFF49375F.toInt())
                    cornerRadius = dp(4).toFloat()
                    setStroke(dp(1), 0xFF80649F.toInt())
                }
                alpha = 0.42f
            }
            enemyCardSlots.add(slot)
            val slotParams = LinearLayout.LayoutParams(0, dp(34), 1f)
            if (it > 0) slotParams.leftMargin = dp(3)
            cardsRow.addView(slot, slotParams)
        }
        root.addView(cardsTitle)
        root.addView(cardsRow)
        enemyCardSlots.forEachIndexed { index, slot ->
            val value = playedEnemyCards.getOrNull(index)
            slot.text = value?.replace('_', ' ') ?: "—"
            slot.alpha = if (value == null) 0.42f else 1f
            slot.contentDescription = value ?: "خانة فارغة"
        }

        val panelParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            if (Build.VERSION.SDK_INT >= 26) WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            else @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            y = dp(38)
        }
        try {
            windowManager?.addView(root, panelParams)
            overlay = root
        } catch (panelError: Throwable) {
            elixirText?.text = "تعذر إظهار الشريط: ${panelError.message ?: panelError.javaClass.simpleName}"
            showAnalysisError("تعذر إظهار لوحة الشريط: ${panelError.message ?: panelError.javaClass.simpleName}")
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            val channel = NotificationChannel(
                CHANNEL_ID, "Clash AI screen analysis", NotificationManager.IMPORTANCE_LOW
            )
            (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
                .createNotificationChannel(channel)
        }
    }

    private fun buildNotification(): Notification {
        val builder = if (Build.VERSION.SDK_INT >= 26)
            Notification.Builder(this, CHANNEL_ID) else Notification.Builder(this)
        return builder.setContentTitle("Clash AI يعمل")
            .setContentText("تحليل ساحة المعركة محلياً وعرض الجنود")
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setOngoing(true)
            .build()
    }

    override fun onDestroy() {
        imageReader?.setOnImageAvailableListener(null, null)
        analysisThread?.quitSafely()
        try { overlay?.let { windowManager?.removeView(it) } } catch (_: Exception) {}
        try { markersOverlay?.let { windowManager?.removeView(it) } } catch (_: Exception) {}
        virtualDisplay?.release()
        imageReader?.close()
        projection?.stop()
        kataDetector?.close()
        detector?.close()
        unitDetector?.close()
        super.onDestroy()
    }
}

private class ElixirSegmentView(context: Context) : View(context) {
    var fraction: Float = 0f
        set(value) {
            field = value.coerceIn(0f, 1f)
            invalidate()
        }
    private val backgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF392D50.toInt() }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFB64CFF.toInt() }
    private val rect = RectF()

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val radius = height / 2f
        rect.set(0f, 0f, width.toFloat(), height.toFloat())
        canvas.drawRoundRect(rect, radius, radius, backgroundPaint)
        if (fraction > 0f) {
            rect.set(0f, 0f, width * fraction, height.toFloat())
            canvas.drawRoundRect(rect, radius, radius, fillPaint)
        }
    }
}

private class UnitMarkersView(context: Context) : View(context) {
    companion object {
        private const val BASE_WIDTH = 368f
        private const val BASE_HEIGHT = 652f
        private const val LEFT = 8f
        private const val TOP = 33f
        private const val CROP_W = 352f
        private const val CROP_H = 480f
        private const val COLS = 18f
        private const val ROWS = 32f
    }

    @Volatile private var detections: List<UnitDetectionResult> = emptyList()
    @Volatile private var capturedWidth = 1
    @Volatile private var capturedHeight = 1

    private val enemyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFF3434.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 3.5f
    }
    private val allyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF38E878.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 3.5f
    }
    private val enemyText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFFFFF.toInt()
        textSize = 35f
        style = Paint.Style.FILL
        isFakeBoldText = true
        setShadowLayer(4f, 1f, 1f, 0xFF000000.toInt())
    }
    private val allyText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFFFFF.toInt()
        textSize = 35f
        style = Paint.Style.FILL
        isFakeBoldText = true
        setShadowLayer(4f, 1f, 1f, 0xFF000000.toInt())
    }
    private val rect = RectF()
    private val labelBackground = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xE6000000.toInt() }

    fun update(items: List<UnitDetectionResult>, width: Int, height: Int) {
        detections = items.toList()
        capturedWidth = width.coerceAtLeast(1)
        capturedHeight = height.coerceAtLeast(1)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val screenW = capturedWidth.toFloat()
        val screenH = capturedHeight.toFloat()

        for (unit in detections) {
            // The detector returns the actual YOLO box inside the arena crop.
            // Map that box directly to the captured screen instead of guessing troop size.
            val left = ((0.025f + unit.left * 0.95f) * screenW).coerceIn(1f, screenW - 1f)
            val top = ((0.115f + unit.top * 0.727f) * screenH).coerceIn(1f, screenH - 1f)
            val right = ((0.025f + unit.right * 0.95f) * screenW).coerceIn(left + 1f, screenW - 1f)
            val bottom = ((0.115f + unit.bottom * 0.727f) * screenH).coerceIn(top + 1f, screenH - 1f)
            rect.set(left, top, right, bottom)

            val isEnemy = unit.side == "enemy"
            canvas.drawRoundRect(rect, 8f, 8f, if (isEnemy) enemyPaint else allyPaint)
            val label = unit.name.replace('_', ' ')
            val textPaint = if (isEnemy) enemyText else allyText
            val labelWidth = textPaint.measureText(label) + 16f
            val labelLeft = rect.left.coerceAtMost((screenW - labelWidth - 2f).coerceAtLeast(2f))
            val labelBottom = (rect.top - 5f).coerceAtLeast(42f)
            val labelRect = RectF(
                labelLeft,
                (labelBottom - 38f).coerceAtLeast(2f),
                labelLeft + labelWidth,
                labelBottom
            )
            canvas.drawRoundRect(labelRect, 7f, 7f, labelBackground)
            canvas.drawText(label, labelLeft + 8f, labelBottom - 10f, textPaint)
        }
    }
}
