package com.clashai.app

import android.content.res.AssetManager
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import org.json.JSONTokener
import java.io.ByteArrayInputStream
import java.util.zip.GZIPInputStream

/**
 * On-device reference-data adapter for FirstLight_CR.
 *
 * Card/form compatibility is used as metadata only: it never claims an evolution
 * or hero form was visually detected. Effect/projectile catalogs are loaded and
 * validated locally, ready for a dedicated visual evidence recognizer.
 */
class FirstLightBattleKnowledge(assets: AssetManager) {
    private val formAvailabilityByCardId = mutableMapOf<Int, Int>()
    private val formEvidenceByCardId = mutableMapOf<Int, Int>()

    val supportedCardCount: Int
    val formEvidenceCount: Int
    val effectCatalogEntries: Int
    val projectileCatalogEntries: Int

    init {
        val support = assets.open("firstlight_card_support.json")
            .bufferedReader().use { JSONObject(it.readText()) }
        val supported = support.optJSONArray("supported_cards") ?: JSONArray()
        supportedCardCount = supported.length()
        for (i in 0 until supported.length()) {
            val item = supported.optJSONObject(i) ?: continue
            val id = item.optInt("card_id", -1)
            if (id > 0) formAvailabilityByCardId[id] = item.optInt("form_availability", 0)
        }

        val forms = assets.open("firstlight_form_evidence.json")
            .bufferedReader().use { JSONObject(it.readText()) }
        val evidence = forms.optJSONObject("evidence")?.optJSONArray("cards") ?: JSONArray()
        formEvidenceCount = evidence.length()
        for (i in 0 until evidence.length()) {
            val item = evidence.optJSONObject(i) ?: continue
            val id = item.optInt("card_id", -1)
            if (id > 0) {
                formAvailabilityByCardId[id] = maxOf(
                    formAvailabilityByCardId[id] ?: 0,
                    item.optInt("allowed_form_availability", 0)
                )
                formEvidenceByCardId[id] =
                    item.optJSONArray("evidence_refs")?.length() ?: 0
            }
        }

        effectCatalogEntries = loadCompressedJson(assets, "firstlight_effects.json.gz.b64")
        projectileCatalogEntries = loadCompressedJson(assets, "firstlight_projectiles.json.gz.b64")
    }

    fun supportsCard(cardId: Int): Boolean = formAvailabilityByCardId.containsKey(cardId)

    fun formAvailability(cardId: Int): Int? = formAvailabilityByCardId[cardId]

    fun hasFormEvidence(cardId: Int): Boolean = (formEvidenceByCardId[cardId] ?: 0) > 0

    private fun loadCompressedJson(assets: AssetManager, assetName: String): Int {
        val encoded = assets.open(assetName).bufferedReader().use { it.readText() }
        val compressed = Base64.decode(encoded, Base64.DEFAULT)
        val json = GZIPInputStream(ByteArrayInputStream(compressed))
            .bufferedReader(Charsets.UTF_8).use { it.readText() }
        val root = JSONTokener(json).nextValue()
        return when (root) {
            is JSONObject -> root.length()
            is JSONArray -> root.length()
            else -> 0
        }
    }
}
