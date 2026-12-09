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

    // Prototype estimate: start the overlay at the beginning of the match.
    private var matchStartedAt = 0L
    private val recordedOpponentCosts = mutableListOf<Int>()
    private val estimateTicker = object : Runnable {
        override fun run() {
            updateElixirEstimate()
            mainHandler.postDelayed(this, 500L)
        }
    }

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
            matchStartedAt = SystemClock.elapsedRealtime()
            mainHandler.post(estimateTicker)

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

    // Samples the captured luminance plane locally. This is a pipeline test only,
    // not card recognition and not an elixir measurement.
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
        if (width < 1 || height < 1 || rowStride < 1 || pixelStride < 1) return

        var total = 0L
        var samples = 0
        val columns = 24
        val rows = 14

        for (row in 0 until rows) {
            val y = ((row + 1) * height / (rows + 1)).coerceIn(0, height - 1)
            for (column in 0 until columns) {
                val x = ((column + 1) * width / (columns + 1)).coerceIn(0, width - 1)
                val index = y * rowStride + x * pixelStride
                if (index >= 0 && index < buffer.limit()) {
                    total += (buffer.get(index).toInt() and 0xFF)
                    samples++
                }
            }
        }

        if (samples == 0) return
        val averageLuminance = (total / samples).toInt()
        processedFrames++

        mainHandler.post {
            statusText?.text =
                "المعالجة المحلية تعمل • إطارات: $processedFrames • إضاءة الصورة: $averageLuminance"
        }
    }

    // Starts at 5 elixir; uses an estimated regeneration rate.
    // Opponent card costs are entered manually until automatic recognition is added.
    private fun updateElixirEstimate() {
        if (matchStartedAt == 0L) return
        val elapsed = ((SystemClock.elapsedRealtime() - matchStartedAt) / 1000L).coerceAtLeast(0L)
        val normalSeconds = elapsed.coerceAtMost(120L)
        val doubleSeconds = (elapsed - 120L).coerceAtLeast(0L)
        val generated = normalSeconds / 2.8 + doubleSeconds / 1.4
        val spent = recordedOpponentCosts.sum()
        val estimate = (5.0 + generated - spent).coerceIn(0.0, 10.0)
        elixirText?.text = "إكسير الخصم التقديري: " + String.format(java.util.Locale.US, "%.1f", estimate) + " / 10"
        elixirBar?.progress = (estimate * 10).toInt()
    }

    private fun showOverlay() {
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(18, 10, 18, 10)
            setBackgroundColor(0xEE17231F.toInt())
        }
        val title = TextView(this).apply {
            text = "Clash AI | فحص الشاشة محلياً"
            textSize = 14f
            setTextColor(0xFFFFFFFF.toInt())
        }
        elixirText = TextView(this).apply {
            text = "إكسير الخصم التقديري: 5.0 / 10"
            textSize = 19f
            setTextColor(0xFFFFFFFF.toInt())
        }
        elixirBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 50
        }
        val hint = TextView(this).apply {
            text = "عند لعب الخصم بطاقة، اضغط كلفتها لتسجيلها"
            textSize = 11f
            setTextColor(0xFFB8D7C8.toInt())
        }
        val costRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        for (cost in 1..8) {
            val button = Button(this).apply {
                text = "-$" + cost
                textSize = 11f
                setPadding(2, 0, 2, 0)
                minWidth = 0
                setOnClickListener {
                    recordedOpponentCosts.add(cost)
                    updateElixirEstimate()
                }
            }
            costRow.addView(button, LinearLayout.LayoutParams(0, 44, 1f))
        }
        val undoButton = Button(this).apply {
            text = "تراجع عن آخر بطاقة"
            textSize = 11f
            setOnClickListener {
                if (recordedOpponentCosts.isNotEmpty()) {
                    recordedOpponentCosts.removeAt(recordedOpponentCosts.lastIndex)
                    updateElixirEstimate()
                }
            }
        }
        statusText = TextView(this).apply {
            text = "بانتظار أول إطار للتحليل المحلي"
            textSize = 10f
            setTextColor(0xFFB8D7C8.toInt())
        }
        root.addView(title)
        root.addView(elixirText)
        root.addView(elixirBar)
        root.addView(hint)
        root.addView(costRow)
        root.addView(undoButton)
        root.addView(statusText)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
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
        return builder
            .setContentTitle("Clash AI يعمل")
            .setContentText("التقاط الشاشة والمعالجة المحلية نشطان")
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setOngoing(true)
            .build()
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(estimateTicker)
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
