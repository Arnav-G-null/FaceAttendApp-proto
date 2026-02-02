package com.example.newapp

import android.content.Intent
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

class MainActivity : ComponentActivity() {

    // ⚠️ REPLACE WITH YOUR LAPTOP IP
    private val SERVER_URL = "http://10.174.7.164:5000"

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

        // Check Server Status on App Start
        checkServerStatus()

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

    private fun startCameraActivity(regNo: String, isRegistration: Boolean) {
        val intent = Intent(this, SecondActivity::class.java)
        intent.putExtra("USER_NAME", regNo)
        intent.putExtra("IS_REGISTER_MODE", isRegistration)
        startActivity(intent)
    }

    private fun checkServerStatus() {
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val url = URL("$SERVER_URL/ping")
                val conn = url.openConnection() as HttpURLConnection
                conn.connectTimeout = 3000

                if (conn.responseCode == 200) {
                    updateServerStatus(true)
                } else {
                    updateServerStatus(false)
                }
            } catch (e: Exception) {
                updateServerStatus(false)
                Log.e("ServerStatus", "Failed to connect", e)
            }
        }
    }

    private fun checkRegistrationExists(regNo: String) {
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val json = JSONObject().put("reg_no", regNo)
                val response = sendPostRequest("$SERVER_URL/check_registration", json)
                val respJson = JSONObject(response)

                runOnUiThread {
                    if (respJson.getBoolean("exists")) {
                        Toast.makeText(this, "Registration Number already exists.", Toast.LENGTH_LONG).show()
                    } else {
                        startCameraActivity(regNo, isRegistration = true)
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Error checking registration. Check server connection.", Toast.LENGTH_LONG).show()
                }
                Log.e("CheckReg", "Failed to check registration", e)
            }
        }
    }

    private fun sendPostRequest(urlString: String, json: JSONObject): String {
        val url = URL(urlString)
        val conn = url.openConnection() as HttpURLConnection
        conn.requestMethod = "POST"
        conn.setRequestProperty("Content-Type", "application/json")
        conn.doOutput = true
        conn.connectTimeout = 3000

        val writer = OutputStreamWriter(conn.outputStream)
        writer.write(json.toString())
        writer.flush()

        return conn.inputStream.bufferedReader().use { it.readText() }
    }

    private fun updateServerStatus(isConnected: Boolean) {
        runOnUiThread {
            if (isConnected) {
                serverStatusText.text = "Server Connected"
                serverStatusText.setTextColor(ContextCompat.getColor(this, R.color.colorConnected))
                serverStatusIcon.setImageResource(R.drawable.ic_server_connected)
            } else {
                serverStatusText.text = "Server Disconnected"
                serverStatusText.setTextColor(ContextCompat.getColor(this, R.color.colorDisconnected))
                serverStatusIcon.setImageResource(R.drawable.ic_server_disconnected)
            }
        }
    }
}
