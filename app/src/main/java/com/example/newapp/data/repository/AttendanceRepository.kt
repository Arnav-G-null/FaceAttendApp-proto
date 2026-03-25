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

    /**
     * Register a new user with face embedding
     */
    suspend fun registerUser(
        registrationNumber: String,
        name: String,
        embedding: FloatArray,
        photoBase64: String? = null
    ): RegistrationResult = withContext(Dispatchers.IO) {
        try {
            val json = JSONObject().apply {
                put("reg_no", registrationNumber)  // Server expects "reg_no"
                put("embedding", JSONArray(embedding.toList()))
            }

            Log.d("Repository", "Registering: $registrationNumber with ${embedding.size}D embedding")
            Log.d("Repository", "Server URL: ${getServerUrl()}/register")

            val result = sendPostRequest("${getServerUrl()}/register", json)

            Log.d("Repository", "Response code: ${result.statusCode}")
            Log.d("Repository", "Response body: ${result.body}")

            if (result.statusCode in 200..299) {
                val responseJson = JSONObject(result.body.ifBlank { "{}" })
                RegistrationResult(
                    success = responseJson.optBoolean("success", true),
                    message = responseJson.optString("message", "Registration successful")
                )
            } else {
                val responseJson = JSONObject(result.body.ifBlank { "{}" })
                Log.e("Repository", "Registration failed: ${result.body}")
                RegistrationResult(
                    success = false,
                    message = responseJson.optString("message", "Registration failed: ${result.statusCode}")
                )
            }
        } catch (e: Exception) {
            Log.e("Repository", "Error: ${e.message}", e)
            e.printStackTrace()
            RegistrationResult(
                success = false,
                message = "Error: ${e.message ?: "Unknown error"}"
            )
        }
    }

    /**
     * Get face embeddings for a registered user
     */
    suspend fun getEmbeddings(registrationNumber: String): EmbeddingResult = withContext(Dispatchers.IO) {
        try {
            val result = sendGetRequest("${getServerUrl()}/embeddings/$registrationNumber")

            if (result.statusCode in 200..299) {
                val responseJson = JSONObject(result.body)
                val embeddingArray = responseJson.getJSONArray("embedding")
                val embeddingList = mutableListOf<Float>()
                for (i in 0 until embeddingArray.length()) {
                    embeddingList.add(embeddingArray.getDouble(i).toFloat())
                }

                Log.d("Repository", "Got embeddings: ${embeddingList.size}D")

                EmbeddingResult(
                    success = true,
                    name = responseJson.getString("name"),
                    embedding = embeddingList.toFloatArray()
                )
            } else {
                Log.e("Repository", "Get embeddings failed: ${result.body}")
                EmbeddingResult(
                    success = false,
                    name = "",
                    embedding = floatArrayOf()
                )
            }
        } catch (e: Exception) {
            Log.e("Repository", "Error getting embeddings: ${e.message}", e)
            EmbeddingResult(
                success = false,
                name = "",
                embedding = floatArrayOf()
            )
        }
    }

    /**
     * Mark attendance for a user
     */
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
                Log.e("Repository", "Mark attendance failed: ${result.body}")
                AttendanceResult(
                    success = false,
                    message = responseJson.optString("message", "Failed to mark attendance")
                )
            }
        } catch (e: Exception) {
            Log.e("Repository", "Error marking attendance: ${e.message}", e)
            AttendanceResult(
                success = false,
                message = "Error: ${e.message ?: "Unknown error"}"
            )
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
        } catch (e: Exception) {
            Log.e("Repository", "POST request failed: ${e.message}", e)
            throw e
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
        } catch (e: Exception) {
            Log.e("Repository", "GET request failed: ${e.message}", e)
            throw e
        } finally {
            conn?.disconnect()
        }
    }
}

// Simple result classes
data class RegistrationResult(
    val success: Boolean,
    val message: String
)

data class EmbeddingResult(
    val success: Boolean,
    val name: String,
    val embedding: FloatArray
)

data class AttendanceResult(
    val success: Boolean,
    val message: String
)
