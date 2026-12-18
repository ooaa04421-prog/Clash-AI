package com.clashai.app

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast

class MainActivity : Activity() {
    private val captureRequest = 4101

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(36, 48, 36, 36)
        }
        page.addView(TextView(this).apply {
            text = "Clash AI"
            textSize = 28f
        })
        page.addView(TextView(this).apply {
            text = "محرك محلي لاكتشاف جنود ساحة المعركة وتتبع مواقعهم وعرض بطاقات الخصم المرصودة. قراءة الإكسير غير متاحة حتى التحقق."
            textSize = 16f
            setPadding(0, 20, 0, 28)
        })
        page.addView(Button(this).apply {
            text = "تشغيل الشريط العائم"
            setOnClickListener { beginSetup() }
        })
        page.addView(Button(this).apply {
            text = "إيقاف المساعد"
            setOnClickListener {
                stopService(Intent(this@MainActivity, OverlayCaptureService::class.java))
                Toast.makeText(this@MainActivity, "تم طلب إيقاف المساعد", Toast.LENGTH_SHORT).show()
            }
        })
        setContentView(page)
    }

    private fun beginSetup() {
        if (!Settings.canDrawOverlays(this)) {
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")
            )
            startActivity(intent)
            Toast.makeText(this, "فعّل السماح بالظهور فوق التطبيقات ثم ارجع واضغط تشغيل", Toast.LENGTH_LONG).show()
            return
        }
        val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        startActivityForResult(manager.createScreenCaptureIntent(), captureRequest)
    }

    @Deprecated("Deprecated by Android API; retained for broad device compatibility")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == captureRequest && resultCode == RESULT_OK && data != null) {
            val serviceIntent = Intent(this, OverlayCaptureService::class.java).apply {
                putExtra(OverlayCaptureService.EXTRA_RESULT_CODE, resultCode)
                putExtra(OverlayCaptureService.EXTRA_RESULT_DATA, data)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) startForegroundService(serviceIntent)
            else startService(serviceIntent)
            Toast.makeText(this, "بدأ التقاط الشاشة وعرض الشريط", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onResume() {
        super.onResume()
        // Returning from overlay permission settings: user can press Start again.
    }
}
