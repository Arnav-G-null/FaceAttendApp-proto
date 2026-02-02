package com.example.newapp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.*
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

class SecondActivity : ComponentActivity() {

    // ⚠️ DOUBLE CHECK THIS IP
    private val SERVER_URL = "http://10.174.7.111:5000"

    private lateinit var previewView: PreviewView
    private lateinit var faceOverlay: FaceOverlay
    private lateinit var tvStatus: TextView
    private lateinit var faceDetector: FaceDetector
    private lateinit var faceNet: FaceNet

    private var isRegistrationMode = false
    private var currentRegNo = "Unknown"
    private var isProcessing = false
    private var isServerConnected = false

    // Polling Handler for Server Status
    private val handler = Handler(Looper.getMainLooper())
    private val statusChecker = object : Runnable {
        override fun run() {
            checkServerStatus()
            handler.postDelayed(this, 5000) // Check every 5 seconds
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_second)

        currentRegNo = intent.getStringExtra("USER_NAME") ?: "Unknown"
        isRegistrationMode = intent.getBooleanExtra("IS_REGISTER_MODE", false)

        previewView = findViewById(R.id.previewView)
        faceOverlay = findViewById(R.id.faceOverlay)
        tvStatus = findViewById(R.id.tvStatus) // Make sure this ID exists in XML

        faceNet = FaceNet(this)

        // Start checking server status immediately
        handler.post(statusChecker)

        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .build()
        faceDetector = FaceDetection.getClient(options)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            registerForActivityResult(ActivityResultContracts.RequestPermission()) { if(it) startCamera() }.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        handler.removeCallbacks(statusChecker) // Stop checking when app closes
    }

    // --- NEW: SERVER HEALTH CHECK ---
    private fun checkServerStatus() {
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val url = URL("$SERVER_URL/") // Pings the root endpoint
                val conn = url.openConnection() as HttpURLConnection
                conn.connectTimeout = 2000
                conn.readTimeout = 2000
                conn.requestMethod = "GET"

                val code = conn.responseCode

                runOnUiThread {
                    if (code == 200) {
                        isServerConnected = true
                        tvStatus.text = "🟢 Server Online"
                        tvStatus.setTextColor(Color.GREEN)
                    } else {
                        isServerConnected = false
                        tvStatus.text = "🟡 Server Error ($code)"
                        tvStatus.setTextColor(Color.YELLOW)
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    isServerConnected = false
                    tvStatus.text = "🔴 Disconnected"
                    tvStatus.setTextColor(Color.RED)
                }
            }
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build()
            preview.setSurfaceProvider(previewView.surfaceProvider)
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analysis.setAnalyzer(ContextCompat.getMainExecutor(this)) { processImage(it) }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processImage(imageProxy: ImageProxy) {
        val bitmap = try { imageProxy.toBitmap() } catch (e: Exception) { imageProxy.close(); return }
        val inputImage = InputImage.fromBitmap(bitmap, imageProxy.imageInfo.rotationDegrees)
        val rotation = imageProxy.imageInfo.rotationDegrees
        val isRotated = rotation == 90 || rotation == 270
        val w = if(isRotated) bitmap.height else bitmap.width
        val h = if(isRotated) bitmap.width else bitmap.height

        faceDetector.process(inputImage).addOnSuccessListener { faces ->
            if (faces.isNotEmpty()) {
                val face = faces[0]
                faceOverlay.setFace(RectF(face.boundingBox), w, h, true)

                val left = face.leftEyeOpenProbability ?: 0f
                val right = face.rightEyeOpenProbability ?: 0f
                if ((left + right) / 2 > 0.7f && !isProcessing) {
                    // Only proceed if server is connected
                    if (isServerConnected) {
                        isProcessing = true
                        try {
                            val emb = faceNet.getEmbedding(cropFace(bitmap, face.boundingBox))
                            if (isRegistrationMode) registerUser(emb) else verifyUser(emb)
                        } catch (e: Exception) { isProcessing = false }
                    } else {
                        Toast.makeText(this, "Wait for Server Connection...", Toast.LENGTH_SHORT).show()
                    }
                }
            } else { faceOverlay.setFace(null, w, h, true) }
        }.addOnCompleteListener { imageProxy.close() }
    }

    private fun registerUser(embedding: FloatArray) {
        runOnUiThread { Toast.makeText(this, "Registering...", Toast.LENGTH_SHORT).show() }
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val json = JSONObject()
                json.put("reg_no", currentRegNo)
                json.put("embedding", org.json.JSONArray(embedding))

                val url = URL("$SERVER_URL/register")
                val conn = url.openConnection() as HttpURLConnection
                conn.requestMethod = "POST"
                conn.setRequestProperty("Content-Type", "application/json")
                conn.doOutput = true

                OutputStreamWriter(conn.outputStream).use { it.write(json.toString()) }

                val code = conn.responseCode
                if (code == 200) {
                    runOnUiThread {
                        Toast.makeText(this, "✅ Registration Success!", Toast.LENGTH_LONG).show()
                        finish()
                    }
                } else {
                    // READ THE SERVER ERROR MESSAGE
                    val errorMsg = conn.errorStream.bufferedReader().use { it.readText() }
                    Log.e("API", "Server Error: $errorMsg")
                    runOnUiThread { Toast.makeText(this, "Server Error: $code", Toast.LENGTH_LONG).show() }
                    isProcessing = false
                }
            } catch (e: Exception) {
                Log.e("API", "Connection Failed", e)
                runOnUiThread {
                    Toast.makeText(this, "Connection Failed: ${e.message}", Toast.LENGTH_LONG).show()
                    isProcessing = false
                }
            }
        }
    }

    private fun verifyUser(embedding: FloatArray) {
        // ... (Keep your existing verifyUser logic, just update Error handling like above)
        // For brevity, using simplified version:
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val json = JSONObject()
                json.put("embedding", org.json.JSONArray(embedding))
                val url = URL("$SERVER_URL/mark_attendance")
                val conn = url.openConnection() as HttpURLConnection
                conn.requestMethod = "POST"
                conn.setRequestProperty("Content-Type", "application/json")
                conn.doOutput = true
                OutputStreamWriter(conn.outputStream).use { it.write(json.toString()) }

                if (conn.responseCode == 200) {
                    val resp = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
                    val name = resp.getString("match_id")
                    runOnUiThread {
                        Toast.makeText(this, "🎉 Welcome $name", Toast.LENGTH_LONG).show()
                        isProcessing = false
                    }
                } else {
                    runOnUiThread {
                        Toast.makeText(this, "❌ Not Recognized", Toast.LENGTH_SHORT).show()
                        isProcessing = false
                    }
                }
            } catch (e: Exception) { isProcessing = false }
        }
    }

    private fun cropFace(fullBitmap: Bitmap, box: Rect): Bitmap {
        val left = box.left.coerceIn(0, fullBitmap.width)
        val top = box.top.coerceIn(0, fullBitmap.height)
        val w = (box.right - left).coerceIn(1, fullBitmap.width - left)
        val h = (box.bottom - top).coerceIn(1, fullBitmap.height - top)
        return Bitmap.createBitmap(fullBitmap, left, top, w, h)
    }

    // Helper to fix ImageProxy.toBitmap if needed...
    private fun ImageProxy.toBitmap(): Bitmap {
        val buffer = planes[0].buffer
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }
}