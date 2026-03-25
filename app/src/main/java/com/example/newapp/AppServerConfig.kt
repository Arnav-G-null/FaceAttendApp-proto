package com.example.newapp

object AppServerConfig {
    const val SERVICE_TYPE = "_faceattend._tcp."
    const val DISCOVERY_SERVICE_NAME = "FaceAttend Server"

    // Fallback URL if mDNS fails
    const val DEFAULT_SERVER_URL = "http://192.168.137.1:5000"  // Common Windows hotspot IP

    @Volatile
    var serverUrl: String = DEFAULT_SERVER_URL
}
