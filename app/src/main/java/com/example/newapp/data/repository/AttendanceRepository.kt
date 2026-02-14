package com.example.newapp.data.repository

import android.util.Log
import com.example.newapp.AppServerConfig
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
    ): RegistrationResult {
        return try {
            val json = JSONObject().apply {
                put("reg_no", registrationNumber)  // Server expects "reg_no"
                put("embedding", JSONArray(embedding.toList()))
            }

            Log.d("Repository", "Registering: $registrationNumber with ${embedding.size}D embedding")

            val result = sendPostRequest("${getServerUrl()}/register", json)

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
            RegistrationResult(
                success = false,
                message = "Error: ${e.message}"
            )
        }
    }

    /**
     * Get face embeddings for a registered user
     */
    suspend fun getEmbeddings(registrationNumber: String): EmbeddingResult {
        return try {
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
    ): AttendanceResult {
        return try {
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
                message = "Error: ${e.message}"
            )
        }
    }

    private data class ApiResponse(val statusCode: Int, val body: String)

    private fun sendPostRequest(urlString: String, json: JSONObject): ApiResponse {
        val url = URL(urlString)
        val conn = url.openConnection() as HttpURLConnection
        conn.requestMethod = "POST"
        conn.setRequestProperty("Content-Type", "application/json")
        conn.doOutput = true
        conn.connectTimeout = 5000
        conn.readTimeout = 8000

        OutputStreamWriter(conn.outputStream).use { writer ->
            writer.write(json.toString())
            writer.flush()
        }

        val statusCode = conn.responseCode
        val stream = if (statusCode in 200..299) conn.inputStream else conn.errorStream
        val body = stream?.bufferedReader()?.use { it.readText() } ?: "{}"

        return ApiResponse(statusCode, body)
    }

    private fun sendGetRequest(urlString: String): ApiResponse {
        val url = URL(urlString)
        val conn = url.openConnection() as HttpURLConnection
        conn.requestMethod = "GET"
        conn.connectTimeout = 5000
        conn.readTimeout = 8000

        val statusCode = conn.responseCode
        val stream = if (statusCode in 200..299) conn.inputStream else conn.errorStream
        val body = stream?.bufferedReader()?.use { it.readText() } ?: "{}"

        return ApiResponse(statusCode, body)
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
