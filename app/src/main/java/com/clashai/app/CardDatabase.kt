package com.clashai.app

import android.content.res.AssetManager
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject

internal data class SummonedUnit(
    val unitName: String,
    val count: Int?
)

internal data class CardRecord(
    val key: String,
    val displayName: String,
    val elixirCost: Int?,
    val type: String,
    val rarity: String?,
    val evolutionKey: String?,
    val units: List<String>,
    val summons: List<SummonedUnit>,
    val imageReference: String?
)

internal data class UnitRecord(
    val key: String,
    val gameName: String?,
    val isBuilding: Boolean,
    val isFlying: Boolean
)

internal class CardDatabase private constructor(
    val cards: List<CardRecord>,
    private val units: Map<String, UnitRecord>,
    private val cardsByKey: Map<String, CardRecord>
) {
    private val cardsByUnit: Map<String, List<CardRecord>> = buildMap {
        for (card in cards) {
            (card.units + card.summons.map { it.unitName })
                .map(::canonicalName)
                .distinct()
                .forEach { unit -> put(unit, get(unit).orEmpty() + card) }
        }
    }

    val supportedTroopCount: Int
        get() = units.values.count { !it.isBuilding }

    fun cardsForUnit(unitName: String): List<CardRecord> =
        cardsByUnit[canonicalName(unitName)].orEmpty()

    fun classifyModelLabel(label: String): String {
        val normalized = canonicalName(label)
        val card = cardsByKey[normalized]
        if (card?.type == "spell") return "spell"

        val unitKey = canonicalName(normalized.removeSuffix("_evolution"))
        val unit = units[unitKey] ?: units[canonicalName(alias(unitKey))]
        if (unit != null) return if (unit.isBuilding) "building" else "troop"

        if (card?.type == "building") return "building"
        return "unsupported"
    }

    companion object {
        // Model labels use these names; the local catalog stores the corresponding
        // unit records under different canonical keys.
        private val ALIASES = mapOf(
            "goblin_brawler" to "brawler",
            "elixir_golem_big" to "elixir_golem_large",
            "elixir_golem_mid" to "elixir_golem_medium",
            "mini_pekka" to "minipekka",
            "phoenix_big" to "phoenix_large"
        )

        fun load(assets: AssetManager): CardDatabase {
            val root = assets.open("game_data.json").bufferedReader(Charsets.UTF_8).use {
                JSONObject(it.readText())
            }
            val cardObject = root.getJSONObject("cards")
            val catalogObject = root.optJSONObject("catalog")
            val records = ArrayList<CardRecord>(cardObject.length())
            val keys = cardObject.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                val value = cardObject.getJSONObject(key)
                val embeddedCatalog = value.optJSONObject("catalog")
                val catalogKey = embeddedCatalog?.optString("key")
                    ?.takeIf(String::isNotBlank) ?: key
                val catalogEntry = catalogObject?.optJSONObject(catalogKey)
                val name = embeddedCatalog?.optString("name")
                    ?.takeIf(String::isNotBlank)
                    ?: catalogEntry?.optString("name")?.takeIf(String::isNotBlank)
                    ?: key.replace('_', ' ')
                val cost = value.optInt("cost", -1)
                    .takeIf { it in 0..10 }
                    ?: embeddedCatalog?.optInt("elixir", -1)?.takeIf { it in 0..10 }
                val units = value.optJSONArray("units").toStringList()
                val summons = value.optJSONArray("summons").toSummons()
                val evolutionKey = embeddedCatalog?.optString("evolution_key")
                    ?.takeIf(String::isNotBlank)
                    ?: catalogEntry?.optString("evolution_key")?.takeIf(String::isNotBlank)
                val image = embeddedCatalog?.optString("image")
                    ?.takeIf(String::isNotBlank)
                    ?: embeddedCatalog?.optString("image_url")?.takeIf(String::isNotBlank)

                records += CardRecord(
                    key = key,
                    displayName = name,
                    elixirCost = cost,
                    type = value.optString("type", "unknown"),
                    rarity = value.optString("rarity").takeIf(String::isNotBlank),
                    evolutionKey = evolutionKey,
                    units = units,
                    summons = summons,
                    imageReference = image
                )
            }

            val unitObject = root.getJSONObject("units")
            val unitRecords = LinkedHashMap<String, UnitRecord>(unitObject.length())
            val unitKeys = unitObject.keys()
            while (unitKeys.hasNext()) {
                val key = unitKeys.next()
                val value = unitObject.getJSONObject(key)
                val canonicalKey = canonicalName(key)
                unitRecords[canonicalKey] = UnitRecord(
                    key = canonicalKey,
                    gameName = value.optString("game_name").takeIf(String::isNotBlank),
                    isBuilding = value.optBoolean("building", false),
                    isFlying = value.optBoolean("flying", false)
                )
            }
            return CardDatabase(records, unitRecords, records.associateBy { canonicalName(it.key) })
        }

        private fun canonicalName(value: String): String = value.trim().lowercase()
            .replace('-', '_')
            .replace(' ', '_')

        private fun alias(value: String): String = ALIASES[value] ?: value

        private fun JSONArray?.toStringList(): List<String> {
            if (this == null) return emptyList()
            return (0 until length()).mapNotNull { index ->
                optString(index).takeIf(String::isNotBlank)
            }
        }

        private fun JSONArray?.toSummons(): List<SummonedUnit> {
            if (this == null) return emptyList()
            return (0 until length()).mapNotNull { index ->
                val summon = optJSONObject(index) ?: return@mapNotNull null
                val name = summon.optString("unit").takeIf(String::isNotBlank)
                    ?: return@mapNotNull null
                SummonedUnit(name, summon.optInt("count", -1).takeIf { it > 0 })
            }
        }
    }
}
