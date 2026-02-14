package com.example.newapp

object AppServerConfig {
    const val SERVICE_TYPE = "_faceattend._tcp."
    const val DISCOVERY_SERVICE_NAME = "FaceAttend Server"

    // Update with your exact IP from ipconfig
    const val DEFAULT_SERVER_URL = "http://10.174.3.4:5000"  // ← Put your full IP here!

    @Volatile
    var serverUrl: String = DEFAULT_SERVER_URL
}
