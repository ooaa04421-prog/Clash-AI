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
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView

class OverlayCaptureService : Service() {
    companion object {
        const val EXTRA_RESULT_CODE = "projection_result_code"
        const val EXTRA_RESULT_DATA = "projection_result_data"
        private const val CHANNEL_ID = "clash_ai_capture"
        private const val NOTIFICATION_ID = 73
    }

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var windowManager: WindowManager? = null
    private var overlay: android.view.View? = null
    private var statusText: TextView? = null
    private var cardsText: TextView? = null
    private var elixirText: TextView? = null
    private var elixirBar: ProgressBar? = null

    private var imageThread: HandlerThread? = null
    private var imageHandler: Handler? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private var lastProcessedAt = 0L
    private var processedFrames = 0L
    private var detector: OnnxCardDetector? = null
    private var detectorError: String? = null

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
            val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            projection = manager.getMediaProjection(resultCode, resultData)
            projection?.registerCallback(object : MediaProjection.Callback() {
                override fun onStop() {
                    stopSelf()
                }
            }, mainHandler)

            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            (getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(metrics)

            val width = metrics.widthPixels.coerceAtLeast(1)
            val height = metrics.heightPixels.coerceAtLeast(1)
            val density = metrics.densityDpi

            imageThread = HandlerThread("ClashAI-LocalImageProcessing").also { it.start() }
            imageHandler = Handler(imageThread!!.looper)

            imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2)
            imageReader?.setOnImageAvailableListener({ reader ->
                val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    processFrameLocally(image)
                } finally {
                    image.close()
                }
            }, imageHandler)

            virtualDisplay = projection?.createVirtualDisplay(
                "ClashAI-ScreenCapture",
                width, height, density,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                imageReader?.surface, null, imageHandler
            )
            showOverlay()
        } catch (_: Exception) {
            stopSelf()
        }
    }

    // Run the current 8-class ONNX model locally on the captured gameplay area.
    private fun processFrameLocally(image: Image) {
        val now = SystemClock.elapsedRealtime()
        if (now - lastProcessedAt < 500L) return
        lastProcessedAt = now

        try {
            if (detector == null && detectorError == null) {
                detector = OnnxCardDetector(applicationContext)
            }
            val engine = detector ?: return
            val detections = engine.detect(image)
            processedFrames++

            val summary = detections
                .groupBy { it.name }
                .map { (name, matches) -> name to (matches.maxOfOrNull { it.confidence } ?: 0f) }
                .sortedByDescending { it.second }
                .take(4)
                .joinToString(" • ") { (name, confidence) ->
                    "$name ${(confidence * 100).toInt()}%"
                }

            mainHandler.post {
                cardsText?.text = if (summary.isBlank()) {
                    "البطاقات المكتشفة: لا توجد قراءة واضحة"
                } else {
                    "البطاقات: $summary"
                }
                statusText?.text = "تعرف محلي يعمل • إطارات مفحوصة: $processedFrames"
            }
        } catch (error: Exception) {
            if (detector == null) {
                detectorError = error.message ?: "تعذر تحميل النموذج"
            }
            val message = detectorError ?: (error.message ?: "خطأ في التعرف")
            mainHandler.post {
                cardsText?.text = "تعذر تشغيل التعرف المحلي"
                statusText?.text = message.take(100)
            }
        }
    }

    private fun showOverlay() {
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        val density = resources.displayMetrics.density
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding((8 * density).toInt(), (5 * density).toInt(), (8 * density).toInt(), (5 * density).toInt())
            setBackgroundColor(0xE817231F.toInt())
        }
        val title = TextView(this).apply {
            text = "Clash AI"
            textSize = 11f
            setTextColor(0xFFFFFFFF.toInt())
        }
        elixirText = TextView(this).apply {
            text = "إكسير الخصم: بانتظار رصد لعب موثوق"
            textSize = 12f
            setTextColor(0xFFFFFFFF.toInt())
        }
        // Empty placeholder only; no false elixir value is displayed.
        elixirBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            progressTintList = android.content.res.ColorStateList.valueOf(0xFF8B96A8.toInt())
        }
        cardsText = TextView(this).apply {
            text = "البطاقات المكتشفة: جارٍ تحميل النموذج"
            textSize = 9f
            setTextColor(0xFFFFFFFF.toInt())
        }
        statusText = TextView(this).apply {
            text = "التقاط الشاشة محلياً يعمل — التعرف على البطاقات قيد التطوير"
            textSize = 9f
            setTextColor(0xFFB8D7C8.toInt())
        }
        root.addView(title)
        root.addView(elixirText)
        root.addView(cardsText)
        root.addView(elixirBar, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, (4 * density).toInt()
        ))
        root.addView(statusText)

        val params = WindowManager.LayoutParams(
            (240 * density).toInt(),
            WindowManager.LayoutParams.WRAP_CONTENT,
            if (Build.VERSION.SDK_INT >= 26)
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            else
                @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.END
            x = (6 * density).toInt()
            y = (24 * density).toInt()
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
        return builder
            .setContentTitle("Clash AI يعمل")
            .setContentText("التقاط الشاشة والمعالجة المحلية نشطان")
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setOngoing(true)
            .build()
    }

    override fun onDestroy() {
        try {
            overlay?.let { windowManager?.removeView(it) }
        } catch (_: Exception) {
        }
        statusText = null
        cardsText = null
        elixirText = null
        elixirBar = null
        virtualDisplay?.release()
        imageReader?.close()
        projection?.stop()
        imageHandler?.post {
            try { detector?.close() } catch (_: Exception) {}
            detector = null
        }
        imageThread?.quitSafely()
        imageThread = null
        imageHandler = null
        super.onDestroy()
    }
}
