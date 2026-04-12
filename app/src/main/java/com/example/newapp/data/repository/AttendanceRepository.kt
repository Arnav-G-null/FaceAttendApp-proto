package com.example.newapp.data.repository

import android.util.Log
import com.example.newapp.AppServerConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

class AttendanceRepository {

    private fun getServerUrl() = AppServerConfig.serverUrl

    suspend fun registerUser(
        registrationNumber: String,
        name: String,
        embedding: FloatArray,
        photoBase64: String? = null
    ): RegistrationResult = registerUserBatch(
        registrationNumber = registrationNumber,
        name = name,
        embeddings = listOf(embedding),
        photoBase64 = photoBase64
    )

    /**
     * Register one or more face embeddings for the same user.
     */
    suspend fun registerUserBatch(
        registrationNumber: String,
        name: String,
        embeddings: List<FloatArray>,
        photoBase64: String? = null
    ): RegistrationResult = withContext(Dispatchers.IO) {
        try {
            val embeddingsJson = JSONArray().apply {
                embeddings.forEach { emb ->
                    put(JSONArray(emb.toList()))
                }
            }

            val json = JSONObject().apply {
                put("reg_no", registrationNumber)
                put("embeddings", embeddingsJson)
                // Backward compatibility (server can still read single embedding field)
                if (embeddings.isNotEmpty()) {
                    put("embedding", JSONArray(embeddings.first().toList()))
                }
            }

            Log.d("Repository", "Registering: $registrationNumber with ${embeddings.size} samples")
            val result = sendPostRequest("${getServerUrl()}/register", json)

            if (result.statusCode in 200..299) {
                val responseJson = JSONObject(result.body.ifBlank { "{}" })
                RegistrationResult(
                    success = responseJson.optBoolean("success", true),
                    message = responseJson.optString("message", "Registration successful")
                )
            } else {
                val responseJson = JSONObject(result.body.ifBlank { "{}" })
                RegistrationResult(
                    success = false,
                    message = responseJson.optString("message", "Registration failed: ${result.statusCode}")
                )
            }
        } catch (e: Exception) {
            Log.e("Repository", "registerUserBatch error: ${e.message}", e)
            RegistrationResult(false, "Error: ${e.message ?: "Unknown error"}")
        }
    }

    suspend fun getEmbeddings(registrationNumber: String): EmbeddingResult = withContext(Dispatchers.IO) {
        try {
            val result = sendGetRequest("${getServerUrl()}/embeddings/$registrationNumber")

            if (result.statusCode in 200..299) {
                val responseJson = JSONObject(result.body)

                val allEmbeddings = mutableListOf<FloatArray>()

                // New format: embeddings: [[...], [...]]
                if (responseJson.has("embeddings")) {
                    val embeddingsArray = responseJson.getJSONArray("embeddings")
                    for (i in 0 until embeddingsArray.length()) {
                        val embArray = embeddingsArray.getJSONArray(i)
                        val emb = FloatArray(embArray.length()) { idx -> embArray.getDouble(idx).toFloat() }
                        allEmbeddings.add(emb)
                    }
                }

                // Backward compatibility: embedding: [...]
                if (allEmbeddings.isEmpty() && responseJson.has("embedding")) {
                    val embeddingArray = responseJson.getJSONArray("embedding")
                    val emb = FloatArray(embeddingArray.length()) { i ->
                        embeddingArray.getDouble(i).toFloat()
                    }
                    allEmbeddings.add(emb)
                }

                EmbeddingResult(
                    success = allEmbeddings.isNotEmpty(),
                    name = responseJson.optString("name", registrationNumber),
                    embedding = allEmbeddings.firstOrNull() ?: floatArrayOf(),
                    embeddings = allEmbeddings
                )
            } else {
                Log.e("Repository", "Get embeddings failed: ${result.body}")
                EmbeddingResult(false, "", floatArrayOf(), emptyList())
            }
        } catch (e: Exception) {
            Log.e("Repository", "Error getting embeddings: ${e.message}", e)
            EmbeddingResult(false, "", floatArrayOf(), emptyList())
        }
    }

    suspend fun markAttendance(
        registrationNumber: String,
        similarity: Float
    ): AttendanceResult = withContext(Dispatchers.IO) {
        try {
            val json = JSONObject().apply {
                put("registrationNumber", registrationNumber)
                put("similarity", similarity)
            }

            val result = sendPostRequest("${getServerUrl()}/attendance/mark", json)

            if (result.statusCode in 200..299) {
                val responseJson = JSONObject(result.body.ifBlank { "{}" })
                AttendanceResult(
                    success = responseJson.optBoolean("success", true),
                    message = responseJson.optString("message", "Attendance marked")
                )
            } else {
                val responseJson = JSONObject(result.body.ifBlank { "{}" })
                AttendanceResult(
                    success = false,
                    message = responseJson.optString("message", "Failed to mark attendance")
                )
            }
        } catch (e: Exception) {
            Log.e("Repository", "Error marking attendance: ${e.message}", e)
            AttendanceResult(false, "Error: ${e.message ?: "Unknown error"}")
        }
    }

    private data class ApiResponse(val statusCode: Int, val body: String)

    private fun sendPostRequest(urlString: String, json: JSONObject): ApiResponse {
        var conn: HttpURLConnection? = null
        try {
            val url = URL(urlString)
            conn = url.openConnection() as HttpURLConnection
            conn.requestMethod = "POST"
            conn.setRequestProperty("Content-Type", "application/json")
            conn.doOutput = true
            conn.connectTimeout = 10000
            conn.readTimeout = 10000

            OutputStreamWriter(conn.outputStream).use { writer ->
                writer.write(json.toString())
                writer.flush()
            }

            val statusCode = conn.responseCode
            val stream = if (statusCode in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() } ?: "{}"

            return ApiResponse(statusCode, body)
        } finally {
            conn?.disconnect()
        }
    }

    private fun sendGetRequest(urlString: String): ApiResponse {
        var conn: HttpURLConnection? = null
        try {
            val url = URL(urlString)
            conn = url.openConnection() as HttpURLConnection
            conn.requestMethod = "GET"
            conn.connectTimeout = 10000
            conn.readTimeout = 10000

            val statusCode = conn.responseCode
            val stream = if (statusCode in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() } ?: "{}"

            return ApiResponse(statusCode, body)
        } finally {
            conn?.disconnect()
        }
    }
}

data class RegistrationResult(
    val success: Boolean,
    val message: String
)

data class EmbeddingResult(
    val success: Boolean,
    val name: String,
    val embedding: FloatArray,
    val embeddings: List<FloatArray> = emptyList()
)

data class AttendanceResult(
    val success: Boolean,
    val message: String
)
