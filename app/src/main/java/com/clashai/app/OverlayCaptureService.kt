package com.clashai.app

import ai.onnxruntime.OrtException
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Debug
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.provider.Settings
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.WindowManager.BadTokenException
import android.widget.LinearLayout
import android.widget.TextView
import java.io.IOException
import java.nio.BufferUnderflowException
import org.json.JSONException
import kotlin.math.max
import kotlin.math.min

private const val MODEL_CROP_LEFT = 0.025f
private const val MODEL_CROP_TOP = 0.115f
private const val MODEL_CROP_WIDTH = 0.950f
private const val MODEL_CROP_HEIGHT = 0.727f

class OverlayCaptureService : Service() {
    companion object {
        const val EXTRA_RESULT_CODE = "projection_result_code"
        const val EXTRA_RESULT_DATA = "projection_result_data"
        private const val CHANNEL_ID = "clash_ai_capture"
        private const val NOTIFICATION_ID = 73
        private const val INFERENCE_INTERVAL_MS = 300L

        private const val ACTION_SHOW = "com.clashai.app.action.SHOW"
        private const val ACTION_HIDE = "com.clashai.app.action.HIDE"
        private const val ACTION_STOP = "com.clashai.app.action.STOP"
    }

    @Volatile private var stopping = false
    private var terminalStatus: Pair<String, String>? = null
    private var projection: MediaProjection? = null
    private var projectionCallback: MediaProjection.Callback? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var analysisThread: HandlerThread? = null
    private var analysisHandler: Handler? = null
    private var windowManager: WindowManager? = null
    private var markerView: UnitMarkersView? = null
    private var markerWindow: View? = null
    private var controlWindow: LinearLayout? = null
    private var controlWindowParams: WindowManager.LayoutParams? = null
    private var detailText: TextView? = null
    private var collapsed = false
    private var overlayHidden = false
    private var detector: OnnxArenaDetector? = null
    private val tracker = UnitTracker()
    private val mainHandler = Handler(Looper.getMainLooper())
    private var lastInferenceAt = 0L
    private var consecutiveFrameErrors = 0
    private var capturedWidth = 0
    private var capturedHeight = 0
    private var performanceWindowStartAt = 0L
    private var performanceLogAt = 0L
    private var memorySampleAt = 0L
    private var performanceFrameCount = 0
    private var performanceLatencyTotalMs = 0L
    private var processPssKb = 0
    @Volatile private var performanceStatus = "جار قياس الأداء محلياً…"

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_SHOW -> {
                setOverlayHidden(false)
                return START_NOT_STICKY
            }
            ACTION_HIDE -> {
                setOverlayHidden(true)
                return START_NOT_STICKY
            }
            ACTION_STOP -> {
                terminalStatus = "idle" to "تم إيقاف التحليل بطلب المستخدم."
                stopSelf(startId)
                return START_NOT_STICKY
            }
        }

        if (projection != null || stopping) return START_NOT_STICKY

        try {
            createNotificationChannel()
            val notification = buildNotification()
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
        } catch (exception: SecurityException) {
            fail("لم يسمح Android ببدء خدمة التقاط الشاشة.", exception)
            return START_NOT_STICKY
        } catch (exception: IllegalArgumentException) {
            fail("تعذر تهيئة إشعار الخدمة الأمامية.", exception)
            return START_NOT_STICKY
        }

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, 0) ?: 0
        val resultData = readProjectionIntent(intent)
        if (resultCode == 0 || resultData == null) {
            fail("بيانات موافقة التقاط الشاشة غير صالحة؛ لم يبدأ الالتقاط.", null)
            return START_NOT_STICKY
        }
        if (!Settings.canDrawOverlays(this)) {
            fail("صلاحية الظهور فوق التطبيقات غير متاحة؛ لم يبدأ الالتقاط.", null)
            return START_NOT_STICKY
        }

        try {
            val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            projection = manager.getMediaProjection(resultCode, resultData)
                ?: error("Android did not create a MediaProjection.")
            projectionCallback = createProjectionCallback()
            projection?.registerCallback(projectionCallback!!, mainHandler)
        } catch (exception: SecurityException) {
            fail("رفض Android إذن التقاط الشاشة.", exception)
            return START_NOT_STICKY
        } catch (exception: IllegalStateException) {
            fail("انتهت صلاحية موافقة التقاط الشاشة أو استُخدمت مسبقاً.", exception)
            return START_NOT_STICKY
        } catch (exception: IllegalArgumentException) {
            fail("تعذر إنشاء جلسة التقاط الشاشة.", exception)
            return START_NOT_STICKY
        }

        AppDiagnostics.publishStatus(this, "loading_model", "تم تأكيد MediaProjection؛ يجري تحميل النموذج محلياً.")
        startAnalysisWorker()
        return START_NOT_STICKY
    }

    private fun readProjectionIntent(source: Intent?): Intent? {
        if (source == null) return null
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            source.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            source.getParcelableExtra(EXTRA_RESULT_DATA)
        }
    }

    private fun createProjectionCallback(): MediaProjection.Callback =
        object : MediaProjection.Callback() {
            override fun onStop() {
                mainHandler.post {
                    if (!stopping) {
                        terminalStatus = "idle" to "أُوقفت مشاركة الشاشة؛ انتهى التحليل."
                        stopSelf()
                    }
                }
            }

            override fun onCapturedContentResize(width: Int, height: Int) {
                if (width <= 0 || height <= 0) return
                mainHandler.post {
                    if (!stopping && (width != capturedWidth || height != capturedHeight)) {
                        val metrics = displayMetrics()
                        configureCapture(width, height, metrics.densityDpi)
                    }
                }
            }
        }

    private fun startAnalysisWorker() {
        val thread = HandlerThread("ClashAI-LocalInference").apply { start() }
        analysisThread = thread
        val handler = Handler(thread.looper)
        analysisHandler = handler
        handler.post {
            try {
                val catalog = CardDatabase.load(assets)
                val loadedDetector = OnnxArenaDetector(assets, filesDir, catalog)
                if (stopping) {
                    loadedDetector.close()
                    return@post
                }
                detector = loadedDetector
                mainHandler.post {
                    if (!stopping) initializeCapture()
                }
            } catch (exception: IOException) {
                fail("تعذر قراءة النموذج أو قاعدة البيانات المحلية.", exception)
            } catch (exception: JSONException) {
                fail("تعذر تحليل قاعدة البطاقات المحلية.", exception)
            } catch (exception: OrtException) {
                fail("فشل إنشاء جلسة ONNX Runtime للنموذج.", exception)
            } catch (exception: IllegalArgumentException) {
                fail("مواصفات النموذج أو البيانات لا تطابق النسخة المعتمدة.", exception)
            } catch (exception: IllegalStateException) {
                fail("تعذر تهيئة محرك الرؤية.", exception)
            }
        }
    }

    private fun initializeCapture() {
        if (stopping) return
        val metrics = displayMetrics()
        configureCapture(metrics.widthPixels, metrics.heightPixels, metrics.densityDpi)
    }

    private fun displayMetrics(): DisplayMetrics {
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        (getSystemService(Context.WINDOW_SERVICE) as WindowManager)
            .defaultDisplay.getRealMetrics(metrics)
        return metrics
    }

    private fun configureCapture(width: Int, height: Int, density: Int) {
        if (stopping) return
        if (!Settings.canDrawOverlays(this)) {
            fail("أُلغيت صلاحية الظهور فوق التطبيقات أثناء الجلسة.", null)
            return
        }
        val handler = analysisHandler
        if (handler == null || width <= 0 || height <= 0 || density <= 0) {
            fail("أبعاد الشاشة أو مسار التحليل غير صالحين.", null)
            return
        }

        val nextReader = try {
            ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2).also {
                it.setOnImageAvailableListener(frameListener, handler)
            }
        } catch (exception: IllegalArgumentException) {
            fail("تعذر إنشاء مخزن إطارات التقاط الشاشة.", exception)
            return
        }

        try {
            val activeProjection = projection
                ?: throw IllegalStateException("MediaProjection is no longer available.")
            val activeDisplay = virtualDisplay
            if (activeDisplay == null) {
                virtualDisplay = activeProjection.createVirtualDisplay(
                    "ClashAI-LocalCapture",
                    width,
                    height,
                    density,
                    DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                    nextReader.surface,
                    null,
                    handler
                ) ?: throw IllegalStateException("Android did not create a virtual display.")
            } else {
                activeDisplay.resize(width, height, density)
                activeDisplay.setSurface(nextReader.surface)
            }
            val oldReader = imageReader
            imageReader = nextReader
            capturedWidth = width
            capturedHeight = height
            oldReader?.setOnImageAvailableListener(null, null)
            if (oldReader != null) {
                handler.post { oldReader.close() }
            }

            if (controlWindow == null) showOverlay(width, height) else resizeMarkerWindow(width, height)
            AppDiagnostics.publishStatus(this, "running", "الالتقاط والمحرك المحلي يعملان؛ دقة الكشف لم تُعتمد بعد.")
        } catch (exception: SecurityException) {
            nextReader.close()
            fail("رفض Android إنشاء سطح التقاط الشاشة أو الشريط.", exception)
        } catch (exception: IllegalStateException) {
            nextReader.close()
            fail("انتهت جلسة MediaProjection أو تعذر إعداد الشاشة.", exception)
        } catch (exception: IllegalArgumentException) {
            nextReader.close()
            fail("أبعاد التقاط الشاشة غير مدعومة.", exception)
        } catch (exception: BadTokenException) {
            nextReader.close()
            fail("رفض Android إضافة طبقة الشريط العائم.", exception)
        }
    }

    private val frameListener = ImageReader.OnImageAvailableListener { reader ->
        val image = try {
            reader.acquireLatestImage()
        } catch (exception: IllegalStateException) {
            handleFrameFailure("تعذر استلام إطار الشاشة.", exception)
            null
        } ?: return@OnImageAvailableListener

        val now = SystemClock.elapsedRealtime()
        if (now - lastInferenceAt < INFERENCE_INTERVAL_MS) {
            image.close()
            return@OnImageAvailableListener
        }
        lastInferenceAt = now
        val frameWidth = image.width
        val frameHeight = image.height

        try {
            val activeDetector = detector
                ?: throw IllegalStateException("Detector session is not initialized.")
            val arena = activeDetector.detect(image)
            val troopDetections = arena.filter { it.category == "troop" }
            val tracked = tracker.update(troopDetections, now)
            consecutiveFrameErrors = 0
            updatePerformanceMetrics(now, SystemClock.elapsedRealtime() - now)
            mainHandler.post {
                if (!stopping) {
                    markerView?.update(tracked, frameWidth, frameHeight)
                    detailText?.text = buildString {
                        append("وحدات ظاهرة: ")
                        append(tracked.size)
                        append("\n")
                        append(performanceStatus)
                        append("\n")
                        append("إكسير الخصم غير متاح حتى التحقق")
                    }
                }
            }
        } catch (exception: OrtException) {
            handleFrameFailure("فشل استدلال ONNX على إطار الشاشة.", exception)
        } catch (exception: BufferUnderflowException) {
            handleFrameFailure("خرج النموذج أقصر من الأبعاد المتوقعة.", exception)
        } catch (exception: IndexOutOfBoundsException) {
            handleFrameFailure("خرج النموذج أو بيانات الإطار خارج الحدود.", exception)
        } catch (exception: IllegalArgumentException) {
            handleFrameFailure("تعذر تجهيز إطار الشاشة للنموذج.", exception)
        } catch (exception: IllegalStateException) {
            handleFrameFailure("جلسة محرك الرؤية غير صالحة.", exception)
        } finally {
            image.close()
        }
    }

    private fun updatePerformanceMetrics(now: Long, latencyMs: Long) {
        if (performanceWindowStartAt == 0L) performanceWindowStartAt = now
        performanceFrameCount++
        performanceLatencyTotalMs += latencyMs
        if (now - performanceWindowStartAt < 5_000L) return

        val duration = (now - performanceWindowStartAt).coerceAtLeast(1L)
        val fps = performanceFrameCount * 1_000f / duration
        val averageLatency = performanceLatencyTotalMs.toFloat() / performanceFrameCount
        if (now - memorySampleAt >= 30_000L) {
            val memory = Debug.MemoryInfo()
            Debug.getMemoryInfo(memory)
            processPssKb = memory.totalPss
            memorySampleAt = now
        }
        val thermalStatus = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            (getSystemService(POWER_SERVICE) as PowerManager).currentThermalStatus.toString()
        } else {
            "غير متاح"
        }
        val status = "FPS التحليل: ${"%.1f".format(java.util.Locale.ROOT, fps)}" +
            " · متوسط الإطار: ${"%.0f".format(java.util.Locale.ROOT, averageLatency)} ms" +
            if (processPssKb > 0) " · PSS: ${processPssKb} KB · حراري: $thermalStatus" else ""

        performanceStatus = status
        if (now - performanceLogAt >= 30_000L) {
            AppDiagnostics.record(this, "INFO", status)
            performanceLogAt = now
        }
        performanceWindowStartAt = now
        performanceFrameCount = 0
        performanceLatencyTotalMs = 0L
    }

    private fun handleFrameFailure(message: String, exception: Exception) {
        consecutiveFrameErrors++
        if (consecutiveFrameErrors == 1 || consecutiveFrameErrors >= 3) {
            AppDiagnostics.record(this, "ERROR", message, exception)
        }
        if (consecutiveFrameErrors >= 3) {
            fail("تكرر فشل تحليل الإطارات؛ أُوقف الالتقاط بدلاً من عرض نتائج غير موثوقة.", exception)
        }
    }

    private fun fail(message: String, exception: Exception?) {
        if (stopping) return
        stopping = true
        terminalStatus = "error" to message
        if (exception == null) {
            AppDiagnostics.record(this, "ERROR", message)
        } else {
            AppDiagnostics.record(this, "ERROR", message, exception)
        }
        AppDiagnostics.publishStatus(this, "error", message)
        mainHandler.post { stopSelf() }
    }

    private fun showOverlay(width: Int, height: Int) {
        if (!Settings.canDrawOverlays(this)) {
            throw SecurityException("Overlay permission was revoked.")
        }
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager

        val markers = UnitMarkersView(this)
        val markerParams = WindowManager.LayoutParams(
            width,
            height,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_SECURE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.LEFT
        }
        windowManager?.addView(markers, markerParams)
        markerView = markers
        markerWindow = markers

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_RTL
            setPadding(dp(7), dp(5), dp(7), dp(5))
            background = GradientDrawable().apply {
                setColor(0xE91A1428.toInt())
                cornerRadius = dp(10).toFloat()
                setStroke(dp(1), 0xFF80649F.toInt())
            }
        }
        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val title = TextView(this).apply {
            text = "Clash AI · محلي"
            textSize = 12f
            setTextColor(0xFFFFFFFF.toInt())
            setPadding(dp(5), dp(5), dp(5), dp(5))
        }
        headerRow.addView(title, LinearLayout.LayoutParams(0, dp(36), 1f))
        headerRow.addView(controlButton("−") { setCollapsed(!collapsed) })
        headerRow.addView(controlButton("إخفاء") { setOverlayHidden(true) })
        headerRow.addView(controlButton("إيقاف") {
            terminalStatus = "idle" to "تم إيقاف التحليل بطلب المستخدم."
            stopSelf()
        })
        root.addView(headerRow)

        detailText = TextView(this).apply {
            text = "تهيئة التقاط الشاشة…\nإكسير الخصم غير متاح حتى التحقق"
            textSize = 10f
            setTextColor(0xFFE7DDF5.toInt())
            setPadding(dp(7), dp(3), dp(7), dp(4))
        }
        root.addView(detailText)

        val panelParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_SECURE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.LEFT
            x = dp(12)
            y = dp(42)
        }
        windowManager?.addView(root, panelParams)
        controlWindow = root
        controlWindowParams = panelParams
        installDragHandle(title)
        if (overlayHidden) setOverlayHidden(false)
    }

    private fun controlButton(text: String, action: () -> Unit): TextView =
        TextView(this).apply {
            this.text = text
            textSize = 10f
            gravity = Gravity.CENTER
            setTextColor(0xFFFFFFFF.toInt())
            setPadding(dp(7), dp(8), dp(7), dp(8))
            setOnClickListener { action() }
        }

    private fun installDragHandle(handle: View) {
        var startRawX = 0f
        var startRawY = 0f
        var startX = 0
        var startY = 0
        handle.setOnTouchListener { _, event ->
            val params = controlWindowParams ?: return@setOnTouchListener false
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    startRawX = event.rawX
                    startRawY = event.rawY
                    startX = params.x
                    startY = params.y
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val metrics = displayMetrics()
                    params.x = (startX + (event.rawX - startRawX).toInt())
                        .coerceIn(0, (metrics.widthPixels - (controlWindow?.width ?: dp(200))).coerceAtLeast(0))
                    params.y = (startY + (event.rawY - startRawY).toInt())
                        .coerceIn(0, (metrics.heightPixels - (controlWindow?.height ?: dp(80))).coerceAtLeast(0))
                    try {
                        windowManager?.updateViewLayout(controlWindow, params)
                    } catch (exception: IllegalArgumentException) {
                        AppDiagnostics.record(this, "WARN", "تعذر تحديث موضع الشريط.", exception)
                    }
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> true
                else -> false
            }
        }
    }

    private fun setCollapsed(value: Boolean) {
        collapsed = value
        detailText?.visibility = if (value) View.GONE else View.VISIBLE
        val header = (controlWindow?.getChildAt(0) as? LinearLayout)
        (header?.getChildAt(1) as? TextView)?.text = if (value) "+" else "−"
        controlWindow?.requestLayout()
    }

    private fun setOverlayHidden(hidden: Boolean) {
        overlayHidden = hidden
        val visibility = if (hidden) View.GONE else View.VISIBLE
        controlWindow?.visibility = visibility
        markerWindow?.visibility = visibility
    }

    private fun resizeMarkerWindow(width: Int, height: Int) {
        val params = markerWindow?.layoutParams as? WindowManager.LayoutParams ?: return
        params.width = width
        params.height = height
        try {
            windowManager?.updateViewLayout(markerWindow, params)
        } catch (exception: IllegalArgumentException) {
            fail("تعذر تحديث مساحة طبقة التتبع بعد تغيير أبعاد الشاشة.", exception)
        } catch (exception: BadTokenException) {
            fail("أُزيلت نافذة التتبع أثناء تحديث الشاشة.", exception)
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Clash AI screen analysis",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "إشعار دائم لجلسة التقاط الشاشة والتحليل المحلي"
            setShowBadge(false)
        }
        (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
            .createNotificationChannel(channel)
    }

    private fun buildNotification(): Notification {
        val contentIntent = PendingIntent.getActivity(
            this,
            1,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val showIntent = servicePendingIntent(ACTION_SHOW, 2)
        val hideIntent = servicePendingIntent(ACTION_HIDE, 3)
        val stopIntent = servicePendingIntent(ACTION_STOP, 4)
        return Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("Clash AI يعمل محلياً")
            .setContentText("إكسير الخصم غير متاح حتى التحقق")
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setContentIntent(contentIntent)
            .setOngoing(true)
            .setShowWhen(false)
            .addAction(Notification.Action.Builder(null, "إظهار الشريط", showIntent).build())
            .addAction(Notification.Action.Builder(null, "إخفاء الشريط", hideIntent).build())
            .addAction(Notification.Action.Builder(null, "إيقاف", stopIntent).build())
            .build()
    }

    private fun servicePendingIntent(action: String, requestCode: Int): PendingIntent =
        PendingIntent.getService(
            this,
            requestCode,
            Intent(this, OverlayCaptureService::class.java).setAction(action),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        stopping = true
        val readerToClose = imageReader
        readerToClose?.setOnImageAvailableListener(null, null)
        projectionCallback?.let { callback ->
            try {
                projection?.unregisterCallback(callback)
            } catch (exception: IllegalStateException) {
                AppDiagnostics.record(this, "WARN", "تعذر إلغاء تسجيل رد MediaProjection.", exception)
            }
        }
        try {
            virtualDisplay?.setSurface(null)
            virtualDisplay?.release()
        } catch (exception: IllegalStateException) {
            AppDiagnostics.record(this, "WARN", "تعذر تحرير VirtualDisplay بصورة طبيعية.", exception)
        } catch (exception: IllegalArgumentException) {
            AppDiagnostics.record(this, "WARN", "تعذر تحرير سطح VirtualDisplay.", exception)
        }
        virtualDisplay = null
        imageReader = null
        try {
            projection?.stop()
        } catch (exception: IllegalStateException) {
            AppDiagnostics.record(this, "WARN", "انتهت MediaProjection أثناء التنظيف.", exception)
        }
        projection = null

        removeWindow(controlWindow)
        removeWindow(markerWindow)
        controlWindow = null
        markerWindow = null
        markerView = null
        detailText = null

        val handler = analysisHandler
        val thread = analysisThread
        val detectorToClose = detector
        detector = null
        if (handler != null && thread != null) {
            val accepted = handler.post {
                try {
                    try {
                        readerToClose?.close()
                    } catch (exception: IllegalStateException) {
                        AppDiagnostics.record(this, "WARN", "قارئ الإطارات أُغلق أثناء التنظيف.", exception)
                    }
                    try {
                        detectorToClose?.close()
                    } catch (exception: OrtException) {
                        AppDiagnostics.record(this, "ERROR", "تعذر إغلاق جلسة ONNX Runtime.", exception)
                    }
                } finally {
                    thread.quitSafely()
                }
            }
            if (!accepted) {
                try {
                    readerToClose?.close()
                } catch (exception: IllegalStateException) {
                    AppDiagnostics.record(this, "WARN", "قارئ الإطارات أُغلق أثناء التنظيف.", exception)
                }
                try {
                    detectorToClose?.close()
                } catch (exception: OrtException) {
                    AppDiagnostics.record(this, "ERROR", "تعذر إغلاق جلسة ONNX Runtime.", exception)
                }
                thread.quitSafely()
            }
        } else {
            try {
                readerToClose?.close()
            } catch (exception: IllegalStateException) {
                AppDiagnostics.record(this, "WARN", "قارئ الإطارات أُغلق أثناء التنظيف.", exception)
            }
            try {
                detectorToClose?.close()
            } catch (exception: OrtException) {
                AppDiagnostics.record(this, "ERROR", "تعذر إغلاق جلسة ONNX Runtime.", exception)
            }
            thread?.quitSafely()
        }
        stopForeground(STOP_FOREGROUND_REMOVE)

        val finalStatus = terminalStatus ?: ("idle" to "تم إيقاف التحليل.")
        AppDiagnostics.publishStatus(this, finalStatus.first, finalStatus.second)
        super.onDestroy()
    }

    private fun removeWindow(view: View?) {
        if (view == null) return
        try {
            windowManager?.removeView(view)
        } catch (exception: IllegalArgumentException) {
            AppDiagnostics.record(this, "WARN", "كانت نافذة الشريط قد أزيلت مسبقاً.", exception)
        }
    }
}

private class UnitMarkersView(context: Context) : View(context) {
    @Volatile private var units: List<TrackedUnit> = emptyList()
    @Volatile private var frameWidth = 1
    @Volatile private var frameHeight = 1

    private val enemyPaint = strokePaint(0xFFFF4545.toInt())
    private val allyPaint = strokePaint(0xFF38E878.toInt())
    private val unknownPaint = strokePaint(0xFFFFD166.toInt())
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFFFFF.toInt()
        textSize = 12f * resources.displayMetrics.density
        isFakeBoldText = true
        setShadowLayer(3f, 1f, 1f, 0xFF000000.toInt())
    }
    private val labelBackground = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xE6000000.toInt()
    }
    private val rect = RectF()

    fun update(items: List<TrackedUnit>, width: Int, height: Int) {
        units = items.toList()
        frameWidth = width.coerceAtLeast(1)
        frameHeight = height.coerceAtLeast(1)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val width = frameWidth.toFloat()
        val height = frameHeight.toFloat()
        val padding = 5f * resources.displayMetrics.density

        for (unit in units) {
            val left = (MODEL_CROP_LEFT + unit.left * MODEL_CROP_WIDTH) * width
            val top = (MODEL_CROP_TOP + unit.top * MODEL_CROP_HEIGHT) * height
            val right = (MODEL_CROP_LEFT + unit.right * MODEL_CROP_WIDTH) * width
            val bottom = (MODEL_CROP_TOP + unit.bottom * MODEL_CROP_HEIGHT) * height
            if (right <= left || bottom <= top) continue
            rect.set(left.coerceIn(0f, width), top.coerceIn(0f, height),
                right.coerceIn(0f, width), bottom.coerceIn(0f, height))
            val paint = when (unit.side) {
                "enemy" -> enemyPaint
                "ally" -> allyPaint
                else -> unknownPaint
            }
            canvas.drawRoundRect(rect, padding, padding, paint)

            val visibleName = unit.name?.replace('_', ' ') ?: "غير مؤكد"
            val label = "$visibleName  #${unit.id}"
            val labelWidth = textPaint.measureText(label) + padding * 2
            val labelHeight = textPaint.textSize + padding * 1.5f
            val labelLeft = rect.left.coerceIn(0f, (width - labelWidth).coerceAtLeast(0f))
            val labelTop = (rect.top - labelHeight).coerceAtLeast(0f)
            canvas.drawRoundRect(
                labelLeft,
                labelTop,
                labelLeft + labelWidth,
                labelTop + labelHeight,
                padding,
                padding,
                labelBackground
            )
            canvas.drawText(
                label,
                labelLeft + padding,
                labelTop + textPaint.textSize + padding / 2,
                textPaint
            )
        }
    }

    private fun strokePaint(color: Int) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = color
        style = Paint.Style.STROKE
        strokeWidth = 2f * resources.displayMetrics.density
    }
}
