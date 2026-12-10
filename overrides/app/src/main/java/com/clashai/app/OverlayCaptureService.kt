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
    private var elixirText: TextView? = null
    private var elixirBar: ProgressBar? = null

    private var imageThread: HandlerThread? = null
    private var imageHandler: Handler? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private var lastProcessedAt = 0L
    private var processedFrames = 0L

    // Card recognition and a reliable elixir estimate are not implemented yet.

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

    // Crop the gameplay arena using normalized bounds from the supplied
    // portrait screenshot. This is local preprocessing, not card detection.
    private fun processFrameLocally(image: Image) {
        val now = SystemClock.elapsedRealtime()
        if (now - lastProcessedAt < 500L) return
        lastProcessedAt = now

        val plane = image.planes.firstOrNull() ?: return
        val buffer = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val width = image.width
        val height = image.height
        if (width < 1 || height < 1 || rowStride < 1 || pixelStride < 3) return

        // Exclude the top player banner/timer and bottom cards/elixir bar.
        val left = (width * 0.025f).toInt().coerceIn(0, width - 1)
        val right = (width * 0.975f).toInt().coerceIn(left + 1, width)
        val top = (height * 0.115f).toInt().coerceIn(0, height - 1)
        val bottom = (height * 0.842f).toInt().coerceIn(top + 1, height)

        var totalLuminance = 0L
        var samples = 0
        val columns = 24
        val rows = 14
        for (row in 0 until rows) {
            val y = (top + (row + 1) * (bottom - top) / (rows + 1))
                .coerceIn(top, bottom - 1)
            for (column in 0 until columns) {
                val x = (left + (column + 1) * (right - left) / (columns + 1))
                    .coerceIn(left, right - 1)
                val index = y * rowStride + x * pixelStride
                if (index >= 0 && index + 2 < buffer.limit()) {
                    val red = buffer.get(index).toInt() and 0xFF
                    val green = buffer.get(index + 1).toInt() and 0xFF
                    val blue = buffer.get(index + 2).toInt() and 0xFF
                    totalLuminance += (0.299 * red + 0.587 * green + 0.114 * blue).toLong()
                    samples++
                }
            }
        }
        if (samples == 0) return
        val averageLuminance = (totalLuminance / samples).toInt()
        processedFrames++
        mainHandler.post {
            statusText?.text =
                "فحص الساحة محلياً • إطارات: $processedFrames • إضاءة: $averageLuminance"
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
            text = "إكسير الخصم: بانتظار التعرّف"
            textSize = 12f
            setTextColor(0xFFFFFFFF.toInt())
        }
        // Empty placeholder only; no false elixir value is displayed.
        elixirBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            progressTintList = android.content.res.ColorStateList.valueOf(0xFF8B96A8.toInt())
        }
        statusText = TextView(this).apply {
            text = "التقاط الشاشة محلياً يعمل — التعرف على البطاقات قيد التطوير"
            textSize = 9f
            setTextColor(0xFFB8D7C8.toInt())
        }
        root.addView(title)
        root.addView(elixirText)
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
        elixirText = null
        elixirBar = null
        virtualDisplay?.release()
        imageReader?.close()
        projection?.stop()
        imageThread?.quitSafely()
        imageThread = null
        imageHandler = null
        super.onDestroy()
    }
}
