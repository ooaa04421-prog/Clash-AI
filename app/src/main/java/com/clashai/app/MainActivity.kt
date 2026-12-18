package com.clashai.app

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.ActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import org.json.JSONException
import java.io.IOException

class MainActivity : ComponentActivity() {
    private lateinit var permissionStatus: TextView
    private lateinit var serviceStatus: TextView
    private lateinit var catalogStatus: TextView
    private lateinit var diagnostics: TextView
    private var startAfterOverlayPermission = false

    private val projectionLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            handleProjectionResult(result)
        }

    private val overlaySettingsLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
            if (Settings.canDrawOverlays(this)) {
                if (startAfterOverlayPermission) {
                    startAfterOverlayPermission = false
                    requestNotificationPermissionOrCapture()
                }
            } else {
                startAfterOverlayPermission = false
                AppDiagnostics.publishStatus(this, "idle", "لم تُمنح صلاحية الظهور فوق التطبيقات.")
                refreshStatus()
            }
        }

    private val notificationPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (!granted) {
                AppDiagnostics.record(
                    this,
                    "WARN",
                    "رُفض إذن الإشعارات؛ سيحاول التطبيق بدء الخدمة مع بقاء إشعار الخدمة خاضعاً لإعدادات النظام."
                )
            }
            requestScreenCapture()
        }

    private val statusReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            refreshStatus(
                intent.getStringExtra("service_status"),
                intent.getStringExtra("service_detail")
            )
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(createContent())
        loadCatalogStatus()
        refreshStatus()
    }

    override fun onStart() {
        super.onStart()
        val filter = IntentFilter(AppDiagnostics.ACTION_STATUS)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(statusReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            registerReceiver(statusReceiver, filter)
        }
        refreshStatus()
    }

    override fun onStop() {
        unregisterReceiver(statusReceiver)
        super.onStop()
    }

    override fun onResume() {
        super.onResume()
        updatePermissionStatus()
        refreshDiagnostics()
    }

    private fun createContent(): View {
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_RTL
            setPadding(dp(22), dp(28), dp(22), dp(24))
            setBackgroundColor(0xFFF6F4FA.toInt())
        }
        page.addView(TextView(this).apply {
            text = "Clash AI"
            textSize = 30f
            setTextColor(0xFF241632.toInt())
        })
        page.addView(TextView(this).apply {
            text = "مساعد محلي لتحليل وحدات ساحة المعركة. لا تُرسل صور الشاشة إلى خادم."
            textSize = 16f
            setTextColor(0xFF493F54.toInt())
            setPadding(0, dp(10), 0, dp(18))
        })

        permissionStatus = statusText()
        page.addView(sectionTitle("الصلاحيات"))
        page.addView(permissionStatus)
        page.addView(actionButton("إعداد الظهور فوق التطبيقات") { openOverlaySettings() })
        page.addView(actionButton("تشغيل التحليل") { beginStartFlow() })
        page.addView(actionButton("إيقاف التحليل") { stopAnalysis() })

        page.addView(sectionTitle("الحالة"))
        serviceStatus = statusText()
        page.addView(serviceStatus)
        page.addView(TextView(this).apply {
            text = "إكسير الخصم غير متاح حتى التحقق"
            textSize = 15f
            setTextColor(0xFF66532A.toInt())
            setPadding(0, dp(12), 0, dp(8))
        })
        catalogStatus = statusText()
        page.addView(sectionTitle("قاعدة البيانات المحلية"))
        page.addView(catalogStatus)
        page.addView(TextView(this).apply {
            text = "الصور المرجعية غير موجودة في الملفات المتاحة، لذلك لا يعرض التطبيق صوراً بديلة أو مولّدة."
            textSize = 13f
            setTextColor(0xFF665E6D.toInt())
            setPadding(0, dp(5), 0, dp(12))
        })

        page.addView(sectionTitle("التشخيص"))
        diagnostics = statusText().apply { textSize = 12f }
        page.addView(diagnostics)
        page.addView(actionButton("تحديث السجل") { refreshDiagnostics() })

        val scroll = ScrollView(this).apply {
            isFillViewport = true
            addView(page)
        }
        return scroll
    }

    private fun sectionTitle(title: String): TextView =
        TextView(this).apply {
            text = title
            textSize = 18f
            setTextColor(0xFF352447.toInt())
            setPadding(0, dp(18), 0, dp(5))
        }

    private fun statusText(): TextView =
        TextView(this).apply {
            textSize = 14f
            setTextColor(0xFF493F54.toInt())
            gravity = Gravity.START
            setPadding(dp(4), dp(5), dp(4), dp(8))
        }

    private fun actionButton(title: String, action: () -> Unit): Button =
        Button(this).apply {
            text = title
            setOnClickListener { action() }
        }

    private fun beginStartFlow() {
        if (!Settings.canDrawOverlays(this)) {
            startAfterOverlayPermission = true
            openOverlaySettings()
            Toast.makeText(this, "اسمح بالظهور فوق التطبيقات ثم ارجع إلى Clash AI.", Toast.LENGTH_LONG).show()
            return
        }
        requestNotificationPermissionOrCapture()
    }

    private fun openOverlaySettings() {
        val settingsIntent = Intent(
            Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
            Uri.parse("package:$packageName")
        )
        overlaySettingsLauncher.launch(settingsIntent)
    }

    private fun requestNotificationPermissionOrCapture() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            requestScreenCapture()
        }
    }

    private fun requestScreenCapture() {
        val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projectionLauncher.launch(manager.createScreenCaptureIntent())
    }

    private fun handleProjectionResult(result: ActivityResult) {
        val data = result.data
        if (result.resultCode != RESULT_OK || data == null) {
            AppDiagnostics.publishStatus(this, "idle", "أُلغي طلب التقاط الشاشة؛ لم يبدأ التحليل.")
            refreshStatus()
            return
        }
        if (!Settings.canDrawOverlays(this)) {
            AppDiagnostics.publishStatus(this, "error", "تعذر البدء: صلاحية الظهور فوق التطبيقات غير متاحة.")
            refreshStatus()
            return
        }

        val serviceIntent = Intent(this, OverlayCaptureService::class.java).apply {
            putExtra(OverlayCaptureService.EXTRA_RESULT_CODE, result.resultCode)
            putExtra(OverlayCaptureService.EXTRA_RESULT_DATA, data)
        }
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(serviceIntent)
            } else {
                startService(serviceIntent)
            }
            AppDiagnostics.publishStatus(this, "starting", "تم قبول الإذن؛ يجري تهيئة المحرك المحلي.")
        } catch (exception: SecurityException) {
            AppDiagnostics.record(this, "ERROR", "تعذر تشغيل خدمة التقاط الشاشة.", exception)
            AppDiagnostics.publishStatus(this, "error", "رفض النظام تشغيل خدمة التقاط الشاشة.")
        } catch (exception: IllegalStateException) {
            AppDiagnostics.record(this, "ERROR", "لم يُسمح ببدء الخدمة الأمامية في الحالة الحالية.", exception)
            AppDiagnostics.publishStatus(this, "error", "لم يسمح Android ببدء الخدمة الآن.")
        }
        refreshStatus()
    }

    private fun stopAnalysis() {
        stopService(Intent(this, OverlayCaptureService::class.java))
        AppDiagnostics.publishStatus(this, "stopping", "جارٍ إيقاف الالتقاط وإزالة الشريط.")
        refreshStatus()
    }

    private fun updatePermissionStatus() {
        val overlayAllowed = Settings.canDrawOverlays(this)
        val notificationAllowed = Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        permissionStatus.text = buildString {
            append("الظهور فوق التطبيقات: ")
            append(if (overlayAllowed) "مسموح" else "غير مسموح")
            append("\nالإشعارات: ")
            append(if (notificationAllowed) "مسموحة" else "غير مسموحة")
            append("\nالتقاط الشاشة: يتطلب موافقتك في كل جلسة.")
        }
    }

    private fun refreshStatus(status: String? = null, detail: String? = null) {
        if (!::serviceStatus.isInitialized) return
        val persisted = AppDiagnostics.status(this)
        val state = status ?: persisted.first
        val description = detail ?: persisted.second
        serviceStatus.text = "حالة الخدمة: ${localizedState(state)}\n$description"
        updatePermissionStatus()
        refreshDiagnostics()
    }

    private fun localizedState(status: String): String = when (status) {
        "starting" -> "قيد التهيئة"
        "running" -> "يعمل"
        "loading_model" -> "تحميل النموذج محلياً"
        "error" -> "خطأ"
        "stopping" -> "قيد الإيقاف"
        else -> "متوقف"
    }

    private fun loadCatalogStatus() {
        try {
            val catalog = CardDatabase.load(assets)
            catalogStatus.text =
                "تم تحميل ${catalog.cards.size} بطاقة و${catalog.supportedTroopCount} تعريف وحدة من البيانات المرفقة."
        } catch (exception: IOException) {
            AppDiagnostics.record(this, "ERROR", "تعذر قراءة قاعدة البطاقات المحلية.", exception)
            catalogStatus.text = "قاعدة البطاقات غير متاحة؛ لن تُعرض بيانات بديلة."
        } catch (exception: JSONException) {
            AppDiagnostics.record(this, "ERROR", "صيغة قاعدة البطاقات المحلية غير صالحة.", exception)
            catalogStatus.text = "تعذر التحقق من قاعدة البطاقات."
        } catch (exception: IllegalArgumentException) {
            AppDiagnostics.record(this, "ERROR", "بيانات قاعدة البطاقات غير مكتملة.", exception)
            catalogStatus.text = "تعذر التحقق من قاعدة البطاقات."
        }
    }

    private fun refreshDiagnostics() {
        if (!::diagnostics.isInitialized) return
        diagnostics.text = AppDiagnostics.recent(this).takeLast(8)
            .ifEmpty { listOf("لا توجد أخطاء مسجلة.") }
            .joinToString("\n")
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()
}
