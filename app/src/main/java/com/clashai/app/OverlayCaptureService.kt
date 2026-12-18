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
    private var detector: OnnxUnitDetector? = null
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
                    val detections = detector?.detect(makeModelInput(image)).orEmpty()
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

    private fun showDetections(
        detections: List<UnitDetectionResult>,
        imageWidth: Int,
        imageHeight: Int,
        rowStride: Int,
        pixelStride: Int
    ) {
        val visible = detections.sortedByDescending { it.confidence }.take(10)
        val text = if (visible.isEmpty()) "لم يتم رصد جنود في هذه اللقطة" else
            visible.joinToString("\n") {
                val side = if (it.side == "ally") "صديق" else "خصم"
                val name = it.name.replace('_', ' ')
                "$side: $name  ${"%.0f".format(it.confidence * 100)}%"
            }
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
            setPadding(18, 10, 18, 10)
            setBackgroundColor(0xEE17231F.toInt())
        }
        val title = TextView(this).apply {
            text = "إكسير الخصم غير متاح حتى التحقق"
            textSize = 14f
            setTextColor(0xFFFFFFFF.toInt())
        }
        val heading = TextView(this).apply {
            text = "الجنود المكتشفة:"
            textSize = 13f
            setPadding(0, 8, 0, 3)
            setTextColor(0xFFB8D7C8.toInt())
        }
        unitsText = TextView(this).apply {
            text = "جارٍ تحليل ساحة المعركة..."
            textSize = 13f
            setTextColor(0xFFFFFFFF.toInt())
        }
        statusText = TextView(this).apply {
            text = "تهيئة محرك الكشف..."
            textSize = 10f
            setPadding(0, 6, 0, 0)
            setTextColor(0xFFB8D7C8.toInt())
        }
        root.addView(title)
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