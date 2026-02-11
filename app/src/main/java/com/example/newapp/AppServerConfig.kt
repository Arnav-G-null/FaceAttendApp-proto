package com.example.newapp

object AppServerConfig {
    const val SERVICE_TYPE = "_faceattend._tcp."
    const val DISCOVERY_SERVICE_NAME = "FaceAttend Server"
    const val DEFAULT_SERVER_URL = "http://faceattend.local:5000"

    @Volatile
    var serverUrl: String = DEFAULT_SERVER_URL
}
