package com.example.newapp

import android.content.Context
import android.content.Intent
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.core.content.ContextCompat

import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

private data class MainApiResponse(val statusCode: Int, val body: String)

class MainActivity : ComponentActivity() {

    private var serverUrl = AppServerConfig.serverUrl
    private var discoveryStarted = false
    private var resolvedServer = false

    private lateinit var nsdManager: NsdManager
    private var discoveryListener: NsdManager.DiscoveryListener? = null
    private var resolveListener: NsdManager.ResolveListener? = null

    private lateinit var etRegNo: EditText
    private lateinit var btnAttendance: Button
    private lateinit var btnRegister: Button
    private lateinit var serverStatusContainer: LinearLayout
    private lateinit var serverStatusIcon: ImageView
    private lateinit var serverStatusText: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        etRegNo = findViewById(R.id.etRegNo)
        btnAttendance = findViewById(R.id.btnAttendance)
        btnRegister = findViewById(R.id.btnRegister)
        serverStatusContainer = findViewById(R.id.serverStatusContainer)
        serverStatusIcon = findViewById(R.id.serverStatusIcon)
        serverStatusText = findViewById(R.id.serverStatusText)

        nsdManager = getSystemService(Context.NSD_SERVICE) as NsdManager

        // Show discovering message
        serverStatusText.text = "Discovering server..."
        serverStatusText.setTextColor(ContextCompat.getColor(this, android.R.color.holo_orange_dark))

        discoverServerViaMdns()

        btnAttendance.setOnClickListener {
            val regNo = etRegNo.text.toString().trim()
            if (regNo.isNotEmpty()) {
                startCameraActivity(regNo, isRegistration = false)
            } else {
                Toast.makeText(this, "Please enter a Registration Number", Toast.LENGTH_SHORT).show()
            }
        }

        btnRegister.setOnClickListener {
            val regNo = etRegNo.text.toString().trim()
            if (regNo.isNotEmpty()) {
                checkRegistrationExists(regNo)
            } else {
                Toast.makeText(this, "Enter Reg No to Register", Toast.LENGTH_SHORT).show()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopMdnsDiscovery()
    }

    private fun startCameraActivity(regNo: String, isRegistration: Boolean) {
        val intent = Intent(this, SecondActivity::class.java)
        intent.putExtra("USER_NAME", regNo)
        intent.putExtra("IS_REGISTER_MODE", isRegistration)
        intent.putExtra("SERVER_URL", serverUrl)
        startActivity(intent)
    }

    private fun discoverServerViaMdns() {
        resolveListener = object : NsdManager.ResolveListener {
            override fun onResolveFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {
                Log.w("mDNS", "Resolve failed: $errorCode")
            }

            override fun onServiceResolved(serviceInfo: NsdServiceInfo) {
                val host = serviceInfo.host?.hostAddress ?: return
                serverUrl = "http://$host:${serviceInfo.port}"
                AppServerConfig.serverUrl = serverUrl
                resolvedServer = true
                Log.i("mDNS", "✅ Resolved server URL: $serverUrl")

                runOnUiThread {
                    Toast.makeText(
                        this@MainActivity,
                        "Server found at: $serverUrl",
                        Toast.LENGTH_LONG
                    ).show()
                }

                checkServerStatus()
            }
        }

        discoveryListener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {
                discoveryStarted = true
                Log.i("mDNS", "🔍 Discovery started for $regType")
            }

            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                Log.d("mDNS", "Service found: ${serviceInfo.serviceName}, type: ${serviceInfo.serviceType}")

                // Check if this is our FaceAttend server
                if (serviceInfo.serviceType.contains("_faceattend._tcp")) {
                    Log.i("mDNS", "📡 FaceAttend service detected! Resolving...")
                    try {
                        nsdManager.resolveService(serviceInfo, resolveListener)
                    } catch (e: Exception) {
                        Log.e("mDNS", "Error resolving service", e)
                    }
                }
            }

            override fun onServiceLost(serviceInfo: NsdServiceInfo) {
                Log.w("mDNS", "⚠️ Service lost: ${serviceInfo.serviceName}")
                resolvedServer = false
                updateServerStatus(false)
            }

            override fun onDiscoveryStopped(serviceType: String) {
                discoveryStarted = false
                Log.i("mDNS", "Discovery stopped")
            }

            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                discoveryStarted = false
                Log.e("mDNS", "❌ Start discovery failed: $errorCode")
                runOnUiThread {
                    Toast.makeText(
                        this@MainActivity,
                        "Failed to discover server. Using default: $serverUrl",
                        Toast.LENGTH_LONG
                    ).show()
                    checkServerStatus()
                }
            }

            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {
                Log.e("mDNS", "Stop discovery failed: $errorCode")
            }
        }

        try {
            nsdManager.discoverServices(
                AppServerConfig.SERVICE_TYPE,
                NsdManager.PROTOCOL_DNS_SD,
                discoveryListener
            )
        } catch (e: Exception) {
            Log.e("mDNS", "Failed to start discovery", e)
            Toast.makeText(
                this,
                "mDNS discovery failed. Using default server.",
                Toast.LENGTH_LONG
            ).show()
            checkServerStatus()
        }
    }

    private fun stopMdnsDiscovery() {
        if (discoveryStarted && discoveryListener != null) {
            kotlin.runCatching {
                nsdManager.stopServiceDiscovery(discoveryListener)
            }
        }
    }

    private fun checkServerStatus() {
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val url = URL("$serverUrl/ping")
                val conn = url.openConnection() as HttpURLConnection
                conn.connectTimeout = 5000
                conn.readTimeout = 5000

                if (conn.responseCode == 200) {
                    updateServerStatus(true)
                    Log.i("ServerStatus", "✅ Server online: $serverUrl")
                } else {
                    updateServerStatus(false)
                    Log.w("ServerStatus", "❌ Server returned: ${conn.responseCode}")
                }
                conn.disconnect()
            } catch (e: Exception) {
                updateServerStatus(false)
                Log.e("ServerStatus", "❌ Failed to connect to: $serverUrl", e)
            }
        }
    }

    private fun checkRegistrationExists(regNo: String) {
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val json = JSONObject().put("reg_no", regNo)
                val response = sendPostRequest("$serverUrl/check_registration", json)
                val respJson = JSONObject(response.body.ifBlank { "{}" })

                runOnUiThread {
                    if (response.statusCode in 200..299 && respJson.optBoolean("exists", false)) {
                        Toast.makeText(this, "Registration Number already exists.", Toast.LENGTH_LONG).show()
                    } else if (response.statusCode in 200..299) {
                        startCameraActivity(regNo, isRegistration = true)
                    } else {
                        val message = respJson.optString("message", "Error checking registration")
                        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Error: ${e.message}. Check server connection.", Toast.LENGTH_LONG).show()
                }
                Log.e("CheckReg", "Failed to check registration", e)
            }
        }
    }

    private fun sendPostRequest(urlString: String, json: JSONObject): MainApiResponse {
        var conn: HttpURLConnection? = null
        try {
            val url = URL(urlString)
            conn = url.openConnection() as HttpURLConnection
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
            return MainApiResponse(statusCode, body)
        } catch (e: Exception) {
            Log.e("HTTP", "POST request failed", e)
            throw e
        } finally {
            conn?.disconnect()
        }
    }

    private fun updateServerStatus(isConnected: Boolean) {
        runOnUiThread {
            if (isConnected) {
                serverStatusText.text = "Server Connected ✓\n$serverUrl"
                serverStatusText.setTextColor(ContextCompat.getColor(this, R.color.colorConnected))
                serverStatusIcon.setImageResource(R.drawable.ic_server_connected)
            } else {
                serverStatusText.text = "Server Disconnected\n$serverUrl"
                serverStatusText.setTextColor(ContextCompat.getColor(this, R.color.colorDisconnected))
                serverStatusIcon.setImageResource(R.drawable.ic_server_disconnected)
            }
        }
    }
}
