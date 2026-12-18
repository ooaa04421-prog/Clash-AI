package com.clashai.app

import android.content.Context
import android.content.Intent
import android.util.Log
import org.json.JSONArray
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

internal object AppDiagnostics {
    const val ACTION_STATUS = "com.clashai.app.ACTION_STATUS"
    private const val TAG = "ClashAI"
    private const val PREFERENCES = "clash_ai_diagnostics"
    private const val STATUS_KEY = "service_status"
    private const val DETAIL_KEY = "service_detail"
    private const val LOG_KEY = "events"
    private const val MAX_LOG_ENTRIES = 30

    fun publishStatus(context: Context, status: String, detail: String) {
        context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
            .edit()
            .putString(STATUS_KEY, status)
            .putString(DETAIL_KEY, detail)
            .apply()

        context.sendBroadcast(
            Intent(ACTION_STATUS)
                .setPackage(context.packageName)
                .putExtra(STATUS_KEY, status)
                .putExtra(DETAIL_KEY, detail)
        )
    }

    fun status(context: Context): Pair<String, String> {
        val preferences = context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
        return preferences.getString(STATUS_KEY, "idle").orEmpty() to
            preferences.getString(DETAIL_KEY, "متوقف").orEmpty()
    }

    fun record(context: Context, level: String, message: String, error: Throwable? = null) {
        val time = SimpleDateFormat("HH:mm:ss", Locale.ROOT).format(Date())
        val detail = error?.let { "${it.javaClass.simpleName}: ${it.message.orEmpty()}" }
        val line = "[$time] $level: ${message.take(220)}" +
            (detail?.let { " — ${it.take(220)}" } ?: "")

        when (level) {
            "ERROR" -> Log.e(TAG, line, error)
            "WARN" -> Log.w(TAG, line, error)
            else -> Log.i(TAG, line, error)
        }

        val preferences = context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
        val stored = preferences.getString(LOG_KEY, "[]").orEmpty()
        val entries = try {
            JSONArray(stored)
        } catch (exception: org.json.JSONException) {
            Log.e(TAG, "Stored diagnostics were malformed; starting a new log.", exception)
            JSONArray()
        }
        entries.put(line)
        val trimmed = JSONArray()
        for (index in (entries.length() - MAX_LOG_ENTRIES).coerceAtLeast(0) until entries.length()) {
            trimmed.put(entries.getString(index))
        }
        preferences.edit().putString(LOG_KEY, trimmed.toString()).apply()
    }

    fun recent(context: Context): List<String> {
        val stored = context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
            .getString(LOG_KEY, "[]").orEmpty()
        val entries = try {
            JSONArray(stored)
        } catch (exception: org.json.JSONException) {
            Log.e(TAG, "Stored diagnostics could not be read.", exception)
            return listOf("تعذر قراءة سجل التشخيص.")
        }
        return (0 until entries.length()).mapNotNull { entries.optString(it).takeIf(String::isNotBlank) }
    }

    fun clear(context: Context) {
        context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
            .edit()
            .remove(LOG_KEY)
            .apply()
    }
}
