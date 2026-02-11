package com.example.newapp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.*
import android.os.Bundle
import android.util.Log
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

    private var serverUrl = AppServerConfig.serverUrl

    private lateinit var previewView: PreviewView
    private lateinit var faceOverlay: FaceOverlay
    private lateinit var faceDetector: FaceDetector
    private lateinit var faceNet: FaceNet

    private var isRegistrationMode = false
    private var currentRegNo = "Unknown"

    private var eyesWereOpen = true
    private var blinkDetected = false
    private var isProcessing = false

    // Thresholds
    private val EYE_CLOSED_THRESHOLD = 0.4f
    private val EYE_OPEN_THRESHOLD = 0.7f

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
            if (isGranted) startCamera()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_second)

        // Get Data from MainActivity
        currentRegNo = intent.getStringExtra("USER_NAME") ?: "Unknown"
        isRegistrationMode = intent.getBooleanExtra("IS_REGISTER_MODE", false)
        serverUrl = intent.getStringExtra("SERVER_URL") ?: AppServerConfig.serverUrl

        // Show Mode Toast
        if (isRegistrationMode) {
            Toast.makeText(this, "®️ REGISTERING: $currentRegNo\nBlink to Save", Toast.LENGTH_LONG).show()
        } else {
            Toast.makeText(this, "✅ MARKING ATTENDANCE\nBlink to Verify", Toast.LENGTH_LONG).show()
        }

        previewView = findViewById(R.id.previewView)
        faceOverlay = findViewById(R.id.faceOverlay)
        faceNet = FaceNet(this)

        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .build()
        faceDetector = FaceDetection.getClient(options)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build()
            preview.setSurfaceProvider(previewView.surfaceProvider)

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analysis.setAnalyzer(ContextCompat.getMainExecutor(this)) { imageProxy ->
                processImage(imageProxy)
            }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis)
            } catch (e: Exception) {
                Log.e("Camera", "Binding failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processImage(imageProxy: ImageProxy) {
        val bitmap = try { imageProxy.toBitmap() } catch (e: Exception) { imageProxy.close(); return }
        val rotation = imageProxy.imageInfo.rotationDegrees
        val inputImage = InputImage.fromBitmap(bitmap, rotation)

        val isRotated = rotation == 90 || rotation == 270
        val viewWidth = if (isRotated) bitmap.height else bitmap.width
        val viewHeight = if (isRotated) bitmap.width else bitmap.height

        faceDetector.process(inputImage)
            .addOnSuccessListener { faces ->
                if (faces.isNotEmpty()) {
                    val face = faces[0]
                    faceOverlay.setFace(RectF(face.boundingBox), viewWidth, viewHeight, true)

                    val left = face.leftEyeOpenProbability
                    val right = face.rightEyeOpenProbability

                    if (left != null && right != null) {
                        val avg = (left + right) / 2.0f
                        if (avg < EYE_CLOSED_THRESHOLD) eyesWereOpen = false

                        if (avg > EYE_OPEN_THRESHOLD && !eyesWereOpen && !blinkDetected && !isProcessing) {
                            blinkDetected = true
                            isProcessing = true

                            try {
                                val faceBitmap = cropFace(bitmap, face.boundingBox)
                                val embedding = faceNet.getEmbedding(faceBitmap)

                                // LOGIC SPLIT BASED ON MODE
                                if (isRegistrationMode) {
                                    registerUser(embedding)
                                } else {
                                    verifyUser(embedding)
                                }
                            } catch (e: Exception) {
                                isProcessing = false
                                blinkDetected = false
                            }
                        }
                    }
                } else {
                    faceOverlay.setFace(null, viewWidth, viewHeight, true)
                }
            }
            .addOnCompleteListener { imageProxy.close() }
    }

    // --- NETWORKING ---

    private fun registerUser(embedding: FloatArray) {
        runOnUiThread { Toast.makeText(this, "Saving Registration...", Toast.LENGTH_SHORT).show() }
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val json = JSONObject()
                json.put("reg_no", currentRegNo)
                json.put("embedding", org.json.JSONArray(embedding))

                val response = sendPostRequest("$serverUrl/register", json)
                runOnUiThread {
                    Toast.makeText(this, "✅ Registered Successfully!", Toast.LENGTH_LONG).show()
                    finish() // Close screen after success
                }
            } catch (e: Exception) {
                Log.e("API", "Registration Failed", e)
                runOnUiThread {
                    Toast.makeText(this, "Registration Failed: Check Server", Toast.LENGTH_LONG).show()
                    resetLogic()
                }
            }
        }
    }

    private fun verifyUser(embedding: FloatArray) {
        runOnUiThread { Toast.makeText(this, "Verifying Identity...", Toast.LENGTH_SHORT).show() }
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val json = JSONObject()
                json.put("embedding", org.json.JSONArray(embedding))

                val response = sendPostRequest("$serverUrl/mark_attendance", json)
                val respJson = JSONObject(response)

                runOnUiThread {
                    if (respJson.getBoolean("success")) {
                        val name = respJson.getString("match_id")
                        Toast.makeText(this, "🎉 ATTENDANCE MARKED: $name", Toast.LENGTH_LONG).show()
                    } else {
                        Toast.makeText(this, "❌ Face Not Recognized", Toast.LENGTH_LONG).show()
                    }
                    resetLogic()
                }
            } catch (e: Exception) {
                Log.e("API", "Verification Failed", e)
                runOnUiThread {
                    Toast.makeText(this, "Connection Error", Toast.LENGTH_SHORT).show()
                    resetLogic()
                }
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

        val stream = if (conn.responseCode in 200..299) conn.inputStream else conn.errorStream
        return stream?.bufferedReader()?.use { it.readText() } ?: ""
    }

    private fun resetLogic() {
        runOnUiThread {
            blinkDetected = false
            eyesWereOpen = true
            isProcessing = false
        }
    }

    private fun cropFace(fullBitmap: Bitmap, box: Rect): Bitmap {
        val left = box.left.coerceIn(0, fullBitmap.width)
        val top = box.top.coerceIn(0, fullBitmap.height)
        val right = box.right.coerceIn(0, fullBitmap.width)
        val bottom = box.bottom.coerceIn(0, fullBitmap.height)
        val w = (right - left).coerceAtLeast(1)
        val h = (bottom - top).coerceAtLeast(1)
        return Bitmap.createBitmap(fullBitmap, left, top, w, h)
    }
}