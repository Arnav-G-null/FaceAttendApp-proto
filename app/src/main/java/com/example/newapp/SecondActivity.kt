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
import kotlin.math.abs

private data class SecondApiResponse(val statusCode: Int, val body: String)

class SecondActivity : ComponentActivity() {

    private lateinit var serverUrl: String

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
    
    // Face Quality Thresholds
    private val MIN_FACE_SIZE = 0.15f  // Face should be at least 15% of frame
    private val MAX_HEAD_ROTATION_Y = 15f  // Max yaw angle (left-right rotation)
    private val MAX_HEAD_ROTATION_Z = 15f  // Max roll angle (tilt)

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
            Toast.makeText(this, "®️ REGISTERING: $currentRegNo\nBlink to Save\nFace camera directly!", Toast.LENGTH_LONG).show()
        } else {
            Toast.makeText(this, "✅ MARKING ATTENDANCE\nBlink to Verify\nFace camera directly!", Toast.LENGTH_LONG).show()
        }

        previewView = findViewById(R.id.previewView)
        faceOverlay = findViewById(R.id.faceOverlay)
        faceNet = FaceNet(this)

        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)  // Enable landmarks for better quality check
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
                    
                    // Check face quality BEFORE processing
                    val qualityCheck = checkFaceQuality(face, viewWidth, viewHeight)
                    
                    if (!qualityCheck.first) {
                        // Show quality issue but keep showing face box
                        faceOverlay.setFace(RectF(face.boundingBox), viewWidth, viewHeight, false)
                        // Don't spam toasts, only show occasionally
                        if (!isProcessing && !blinkDetected) {
                            Log.w("FaceQuality", qualityCheck.second)
                        }
                        imageProxy.close()
                        return@addOnSuccessListener
                    }
                    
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
                                Log.e("Processing", "Failed to process face", e)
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

    /**
     * Validates face quality for reliable recognition
     * Returns Pair<isGoodQuality, errorMessage>
     */
    private fun checkFaceQuality(face: com.google.mlkit.vision.face.Face, frameWidth: Int, frameHeight: Int): Pair<Boolean, String> {
        // 1. Check face size (must be large enough)
        val faceArea = face.boundingBox.width() * face.boundingBox.height()
        val frameArea = frameWidth * frameHeight
        val faceRatio = faceArea.toFloat() / frameArea.toFloat()
        
        if (faceRatio < MIN_FACE_SIZE) {
            return Pair(false, "⚠️ Move closer to camera (face too small)")
        }
        
        // 2. Check head pose (should be frontal)
        val headYaw = face.headEulerAngleY  // Left-right rotation
        val headRoll = face.headEulerAngleZ  // Tilt
        
        if (abs(headYaw) > MAX_HEAD_ROTATION_Y) {
            return Pair(false, "⚠️ Face camera directly (head turned ${if (headYaw > 0) "right" else "left"})")
        }
        
        if (abs(headRoll) > MAX_HEAD_ROTATION_Z) {
            return Pair(false, "⚠️ Keep head straight (tilted ${if (headRoll > 0) "right" else "left"})")
        }
        
        // 3. Check if face is well within frame (not cut off)
        val box = face.boundingBox
        val margin = 20  // pixels
        if (box.left < margin || box.top < margin || 
            box.right > frameWidth - margin || box.bottom > frameHeight - margin) {
            return Pair(false, "⚠️ Center face in frame (too close to edge)")
        }
        
        return Pair(true, "✓ Good quality")
    }

    // --- NETWORKING ---

    private fun registerUser(embedding: FloatArray) {
        runOnUiThread { Toast.makeText(this, "Saving Registration...", Toast.LENGTH_SHORT).show() }
        val executor = Executors.newSingleThreadExecutor()
        executor.execute {
            try {
                val json = JSONObject()
                json.put("reg_no", currentRegNo)
                json.put("embedding", org.json.JSONArray(embedding.toList()))

                val response = sendPostRequest("$serverUrl/register", json)
                val respJson = JSONObject(response.body.ifBlank { "{}" })

                runOnUiThread {
                    if (response.statusCode in 200..299 && respJson.optBoolean("success", false)) {
                        Toast.makeText(this, "✅ Registered Successfully!", Toast.LENGTH_LONG).show()
                        finish() // Close screen after success
                    } else {
                        val message = respJson.optString("message", "Registration failed")
                        Toast.makeText(this, "❌ $message", Toast.LENGTH_LONG).show()
                        resetLogic()
                    }
                }
            } catch (e: Exception) {
                Log.e("API", "Registration Failed", e)
                runOnUiThread {
                    Toast.makeText(this, "❌ Registration Failed: Check Server", Toast.LENGTH_LONG).show()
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
                json.put("reg_no", currentRegNo)
                json.put("embedding", org.json.JSONArray(embedding.toList()))

                val response = sendPostRequest("$serverUrl/mark_attendance", json)
                val respJson = JSONObject(response.body.ifBlank { "{}" })

                runOnUiThread {
                    if (response.statusCode in 200..299 && respJson.optBoolean("success", false)) {
                        val name = respJson.optString("match_id", "Unknown")
                        val distance = respJson.optDouble("distance", -1.0)
                        Toast.makeText(this, "🎉 ATTENDANCE MARKED: $name\nMatch Score: ${String.format("%.2f", distance)}", Toast.LENGTH_LONG).show()
                        finish()  // Close after successful attendance
                    } else {
                        val message = respJson.optString("message", "Face Not Recognized")
                        Toast.makeText(this, "❌ $message", Toast.LENGTH_LONG).show()
                        resetLogic()
                    }
                }
            } catch (e: Exception) {
                Log.e("API", "Verification Failed", e)
                runOnUiThread {
                    Toast.makeText(this, "❌ Connection Error", Toast.LENGTH_SHORT).show()
                    resetLogic()
                }
            }
        }
    }

    private fun sendPostRequest(urlString: String, json: JSONObject): SecondApiResponse {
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
        return SecondApiResponse(statusCode, body)
    }

    private fun resetLogic() {
        blinkDetected = false
        eyesWereOpen = true
        isProcessing = false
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