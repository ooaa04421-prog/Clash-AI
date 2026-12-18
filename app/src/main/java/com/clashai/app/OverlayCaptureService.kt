package com.clashai.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.PixelFormat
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
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.ProgressBar
import java.nio.ByteBuffer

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
        private const val INFERENCE_INTERVAL_MS = 500L
    }

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var windowManager: WindowManager? = null
    private var overlay: android.view.View? = null
    private var unitsText: TextView? = null
    private var statusText: TextView? = null
    private var elixirText: TextView? = null
    private var elixirBar: ProgressBar? = null
    private var detector: OnnxUnitDetector? = null
    private data class PendingUnit(val name:String,val side:String,var x:Float,var y:Float,var count:Int,var lastSeen:Long)
    private data class EnemyTrack(val name:String,var x:Float,var y:Float,var lastSeen:Long)
    private val pendingUnits = mutableListOf<PendingUnit>()
    private val enemyTracks = mutableListOf<EnemyTrack>()
    private var estimatedElixir = 5f
    private var lastElixirUpdate = 0L
    private val elixirCosts = mapOf(
        "archer" to 3,"archer_queen" to 5,"balloon" to 5,"bandit" to 3,"barbarian" to 5,
        "barbarian_hut" to 6,"bat" to 2,"battle_healer" to 4,"battle_ram" to 4,"bomb_tower" to 4,
        "bomber" to 2,"bowler" to 5,"cannon" to 3,"cannon_cart" to 5,"dark_prince" to 4,
        "dart_goblin" to 3,"electro_dragon" to 5,"electro_giant" to 7,"electro_spirit" to 1,
        "electro_wizard" to 4,"elite_barbarian" to 6,"elixir_collector" to 6,"elixir_golem_large" to 3,
        "executioner" to 5,"fire_spirit" to 1,"firecracker" to 3,"fisherman" to 3,"flying_machine" to 4,
        "furnace" to 4,"giant" to 5,"giant_skeleton" to 6,"goblin" to 2,"goblin_cage" to 4,
        "goblin_drill" to 4,"goblin_hut" to 4,"golden_knight" to 4,"golem" to 8,"guard" to 3,
        "heal_spirit" to 1,"hog_rider" to 4,"hunter" to 4,"ice_golem" to 2,"ice_spirit" to 1,
        "ice_wizard" to 3,"inferno_dragon" to 4,"inferno_tower" to 5,"knight" to 3,"lava_hound" to 7,
        "lumberjack" to 4,"magic_archer" to 4,"mega_knight" to 7,"mega_minion" to 3,"mighty_miner" to 4,
        "miner" to 3,"minion" to 3,"minipekka" to 4,"monk" to 5,"mortar" to 4,"mother_witch" to 4,
        "musketeer" to 4,"night_witch" to 4,"pekka" to 7,"phoenix_large" to 4,"prince" to 5,
        "princess" to 3,"ram_rider" to 5,"royal_ghost" to 3,"royal_giant" to 6,"royal_hog" to 5,
        "royal_recruit" to 7,"skeleton" to 1,"skeleton_dragon" to 4,"skeleton_king" to 4,"sparky" to 6,
        "spear_goblin" to 2,"tesla" to 4,"tombstone" to 3,"valkyrie" to 4,"wall_breaker" to 2,
        "witch" to 5,"wizard" to 5,"x_bow" to 6,"zappy" to 4,"goblin_demolisher" to 4,
        "goblin_giant" to 6,"goblin_machine" to 5,"skeleton_barrel" to 3,"suspicious_bush" to 2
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
                NOTIFICATION_ID,
                notification,
                android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, 0) ?: 0
        val resultData = intent?.getParcelableExtra<Intent>(EXTRA_RESULT_DATA)
        if (resultCode != 0 && resultData != null) startCapture(resultCode, resultData)
        return START_NOT_STICKY
    }

    private fun startCapture(resultCode: Int, resultData: Intent) {
        try {
            detector = OnnxUnitDetector(assets)
            analysisThread = HandlerThread("ClashAI-UnitAnalysis").apply { start() }
            analysisHandler = Handler(analysisThread!!.looper)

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
                    val plane = image.planes[0]
                    val raw = detector?.detect(makeModelInput(image)).orEmpty()
                    val detections = confirmDetections(raw, now)
                    updateElixirEstimate(detections, now)
                    showDetections(detections, image.width, image.height, plane.rowStride, plane.pixelStride)
                } catch (e: Exception) {
                    showAnalysisError(e.message ?: "تعذر تحليل الصورة")
                } finally {
                    image.close()
                }
            }, analysisHandler)

            virtualDisplay = projection?.createVirtualDisplay(
                "ClashAI-ScreenCapture", width, height, density,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                imageReader?.surface, null, analysisHandler
            )
            showOverlay()
            updateStatus("محرك كشف الجنود يعمل")
        } catch (e: Exception) {
            showAnalysisError(e.message ?: "تعذر تشغيل محرك الكشف")
            stopSelf()
        }
    }

    // Same 368x652 screen view and 352x480 arena crop used by the PBatch model.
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

    private fun confirmDetections(raw: List<UnitDetectionResult>, now: Long): List<UnitDetectionResult> {
        pendingUnits.removeAll { now - it.lastSeen > 1400L }
        val confirmed = mutableListOf<UnitDetectionResult>()
        for (d in raw) {
            val p = pendingUnits.firstOrNull {
                it.name == d.name && it.side == d.side &&
                kotlin.math.hypot((it.x-d.x).toDouble(),(it.y-d.y).toDouble()) < 1.8 &&
                now-it.lastSeen <= 1000L
            }
            if (p == null) pendingUnits.add(PendingUnit(d.name,d.side,d.x,d.y,1,now))
            else {
                p.x=d.x; p.y=d.y; p.count++; p.lastSeen=now
                if (p.count >= 2) confirmed.add(d)
            }
        }
        return confirmed
    }

    private fun updateElixirEstimate(detections: List<UnitDetectionResult>, now: Long) {
        if (lastElixirUpdate == 0L) lastElixirUpdate = now
        val elapsed = (now-lastElixirUpdate).coerceAtLeast(0L)/1000f
        estimatedElixir = (estimatedElixir + elapsed/2.8f).coerceAtMost(10f)
        lastElixirUpdate = now
        enemyTracks.removeAll { now-it.lastSeen > 3500L }
        for (d in detections.filter { it.side == "enemy" }) {
            val p = enemyTracks.firstOrNull {
                it.name == d.name && kotlin.math.hypot((it.x-d.x).toDouble(),(it.y-d.y).toDouble()) < 2.4
            }
            if (p == null) {
                elixirCosts[d.name]?.let { estimatedElixir = (estimatedElixir-it).coerceAtLeast(0f) }
                enemyTracks.add(EnemyTrack(d.name,d.x,d.y,now))
            } else { p.x=d.x; p.y=d.y; p.lastSeen=now }
        }
        val shown = estimatedElixir.coerceIn(0f,10f)
        mainHandler.post {
            elixirText?.text = "إكسير الخصم التقديري: " + "%.1f".format(shown) + " / 10"
            elixirBar?.progress = (shown*10).toInt()
        }
    }

    private fun showDetections(
        detections: List<UnitDetectionResult>,
        imageWidth: Int,
        imageHeight: Int,
        rowStride: Int,
        pixelStride: Int
    ) {
        val sorted = detections.sortedByDescending { it.confidence }
        val visible = sorted.take(3)
        val lines = visible.map {
            val side = if (it.side == "ally") "صديق" else "خصم"
            val name = it.name.replace('_', ' ')
            "$side: $name  ${"%.0f".format(it.confidence * 100)}%"
        }.toMutableList()
        if (sorted.size > visible.size) lines.add("و ${sorted.size - visible.size} آخرين...")
        val text = if (lines.isEmpty()) "لا توجد وحدات مؤكدة" else lines.joinToString("\\n")
        mainHandler.post {
            unitsText?.text = text
            statusText?.text = "الصورة: ${imageWidth}×${imageHeight} • row=${rowStride} • pixel=${pixelStride} • رصد=${detections.size}"
        }
    }

    private fun showAnalysisError(message: String) {
        mainHandler.post { statusText?.text = "خطأ في التحليل: $message" }
    }

    private fun updateStatus(message: String) {
        mainHandler.post { statusText?.text = message }
    }

    private fun showOverlay() {
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(12, 5, 12, 5)
            setBackgroundColor(0xEE17231F.toInt())
        }
        val title = TextView(this).apply {
            text = "إكسير الخصم التقديري (تجريبي)"
            textSize = 10f
            setTextColor(0xFFFFFFFF.toInt())
        }
        val heading = TextView(this).apply {
            text = "الجنود المكتشفة:"
            textSize = 11f
            setPadding(0, 3, 0, 1)
            setTextColor(0xFFB8D7C8.toInt())
        }
        unitsText = TextView(this).apply {
            text = "جارٍ تحليل ساحة المعركة..."
            textSize = 13f
            setTextColor(0xFFFFFFFF.toInt())
        }
        statusText = TextView(this).apply {
            text = "تهيئة محرك الكشف..."
            textSize = 8f
            setPadding(0, 3, 0, 0)
            setTextColor(0xFFB8D7C8.toInt())
        }
        elixirText = TextView(this).apply {
            text = "إكسير الخصم التقديري: بانتظار الرصد"
            textSize = 12f
            setPadding(0,2,0,1)
            setTextColor(0xFFFFD36A.toInt())
        }
        elixirBar = ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal).apply {
            max=100; progress=50; setPadding(0,0,0,4)
        }
        root.addView(title)
        root.addView(elixirText)
        root.addView(elixirBar)
        root.addView(heading)
        root.addView(unitsText)
        root.addView(statusText)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            if (Build.VERSION.SDK_INT >= 26) WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            else @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            y = 24
        }
        try {
            windowManager?.addView(root, params)
            overlay = root
        } catch (_: Exception) {
            stopSelf()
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
        virtualDisplay?.release()
        imageReader?.close()
        projection?.stop()
        detector?.close()
        super.onDestroy()
    }
}