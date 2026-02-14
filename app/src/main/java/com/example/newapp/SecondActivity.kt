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
import androidx.lifecycle.lifecycleScope
import com.example.newapp.data.repository.AttendanceRepository
import com.example.newapp.domain.detection.MLKitDetector
import com.example.newapp.domain.embeddings.EmbeddingComparator
import com.example.newapp.domain.embeddings.FaceNetImproved
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.launch
import kotlin.math.abs

class SecondActivity : ComponentActivity() {

    private lateinit var serverUrl: String
    private lateinit var previewView: PreviewView
    private lateinit var faceOverlay: FaceOverlay
    private lateinit var faceDetector: FaceDetector
    private lateinit var faceNetImproved: FaceNetImproved
    private lateinit var mlKitDetector: MLKitDetector
    private lateinit var repository: AttendanceRepository

    private var isRegistrationMode = false
    private var currentRegNo = "Unknown"

    private var eyesWereOpen = true
    private var blinkDetected = false
    private var isProcessing = false

    // Thresholds
    private val EYE_CLOSED_THRESHOLD = 0.4f
    private val EYE_OPEN_THRESHOLD = 0.7f
    private val MIN_FACE_SIZE = 0.15f
    private val MAX_HEAD_ROTATION_Y = 15f
    private val MAX_HEAD_ROTATION_Z = 15f
    private val SIMILARITY_THRESHOLD = 0.65f // Cosine similarity threshold

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
            if (isGranted) startCamera()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_second)

        // Initialize
        currentRegNo = intent.getStringExtra("USER_NAME") ?: "Unknown"
        isRegistrationMode = intent.getBooleanExtra("IS_REGISTER_MODE", false)
        serverUrl = intent.getStringExtra("SERVER_URL") ?: AppServerConfig.serverUrl

        // Initialize new components
        faceNetImproved = FaceNetImproved(this)
        mlKitDetector = MLKitDetector(this)
        repository = AttendanceRepository()

        // Show Mode Toast
        if (isRegistrationMode) {
            Toast.makeText(
                this,
                "®️ REGISTERING: $currentRegNo\nBlink to Save\nFace camera directly!",
                Toast.LENGTH_LONG
            ).show()
        } else {
            Toast.makeText(
                this,
                "✅ MARKING ATTENDANCE\nBlink to Verify\nFace camera directly!",
                Toast.LENGTH_LONG
            ).show()
        }

        previewView = findViewById(R.id.previewView)
        faceOverlay = findViewById(R.id.faceOverlay)

        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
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
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    analysis
                )
            } catch (e: Exception) {
                Log.e("Camera", "Binding failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processImage(imageProxy: ImageProxy) {
        val bitmap = try {
            imageProxy.toBitmap()
        } catch (e: Exception) {
            imageProxy.close()
            return
        }
        val rotation = imageProxy.imageInfo.rotationDegrees
        val inputImage = InputImage.fromBitmap(bitmap, rotation)

        val isRotated = rotation == 90 || rotation == 270
        val viewWidth = if (isRotated) bitmap.height else bitmap.width
        val viewHeight = if (isRotated) bitmap.width else bitmap.height

        faceDetector.process(inputImage)
            .addOnSuccessListener { faces ->
                if (faces.isNotEmpty()) {
                    val face = faces[0]

                    // Check face quality
                    val qualityCheck = checkFaceQuality(face, viewWidth, viewHeight)

                    if (!qualityCheck.first) {
                        faceOverlay.setFace(RectF(face.boundingBox), viewWidth, viewHeight, false)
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

                                // Use improved FaceNet-512
                                lifecycleScope.launch {
                                    try {
                                        val embedding = faceNetImproved.getFaceEmbedding(faceBitmap)
                                        Log.d("SecondActivity", "Generated 512D embedding")

                                        if (isRegistrationMode) {
                                            registerUserImproved(embedding)
                                        } else {
                                            verifyUserImproved(embedding)
                                        }
                                    } catch (e: Exception) {
                                        Log.e("Processing", "Failed to process face", e)
                                        runOnUiThread {
                                            Toast.makeText(
                                                this@SecondActivity,
                                                "Error processing face: ${e.message}",
                                                Toast.LENGTH_SHORT
                                            ).show()
                                        }
                                        resetLogic()
                                    }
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

    private fun checkFaceQuality(
        face: com.google.mlkit.vision.face.Face,
        frameWidth: Int,
        frameHeight: Int
    ): Pair<Boolean, String> {
        // Check face size
        val faceArea = face.boundingBox.width() * face.boundingBox.height()
        val frameArea = frameWidth * frameHeight
        val faceRatio = faceArea.toFloat() / frameArea.toFloat()

        if (faceRatio < MIN_FACE_SIZE) {
            return Pair(false, "⚠️ Move closer to camera (face too small)")
        }

        // Check head pose
        val headYaw = face.headEulerAngleY
        val headRoll = face.headEulerAngleZ

        if (abs(headYaw) > MAX_HEAD_ROTATION_Y) {
            return Pair(
                false,
                "⚠️ Face camera directly (head turned ${if (headYaw > 0) "right" else "left"})"
            )
        }

        if (abs(headRoll) > MAX_HEAD_ROTATION_Z) {
            return Pair(
                false,
                "⚠️ Keep head straight (tilted ${if (headRoll > 0) "right" else "left"})"
            )
        }

        // Check if face is within frame
        val box = face.boundingBox
        val margin = 20
        if (box.left < margin || box.top < margin ||
            box.right > frameWidth - margin || box.bottom > frameHeight - margin
        ) {
            return Pair(false, "⚠️ Center face in frame (too close to edge)")
        }

        return Pair(true, "✓ Good quality")
    }

    // IMPROVED REGISTRATION using new system
    // IMPROVED REGISTRATION using new system
    private fun registerUserImproved(embedding: FloatArray) {
        runOnUiThread {
            Toast.makeText(this, "Saving Registration...", Toast.LENGTH_SHORT).show()
        }

        lifecycleScope.launch {
            try {
                val result = repository.registerUser(
                    registrationNumber = currentRegNo,
                    name = currentRegNo,
                    embedding = embedding
                )

                runOnUiThread {
                    if (result.success) {
                        Toast.makeText(
                            this@SecondActivity,
                            "✅ ${result.message}",
                            Toast.LENGTH_LONG
                        ).show()
                        finish()
                    } else {
                        Toast.makeText(
                            this@SecondActivity,
                            "❌ ${result.message}",
                            Toast.LENGTH_LONG
                        ).show()
                        resetLogic()
                    }
                }
            } catch (e: Exception) {
                Log.e("SecondActivity", "Registration Failed", e)
                runOnUiThread {
                    Toast.makeText(
                        this@SecondActivity,
                        "❌ Registration Failed: ${e.message}",
                        Toast.LENGTH_LONG
                    ).show()
                    resetLogic()
                }
            }
        }
    }


    // IMPROVED VERIFICATION using cosine similarity
    // IMPROVED VERIFICATION using cosine similarity
    private fun verifyUserImproved(embedding: FloatArray) {
        runOnUiThread {
            Toast.makeText(this, "Verifying Identity...", Toast.LENGTH_SHORT).show()
        }

        lifecycleScope.launch {
            try {
                // Get stored embedding from server
                val embeddingResult = repository.getEmbeddings(currentRegNo)

                if (!embeddingResult.success) {
                    runOnUiThread {
                        Toast.makeText(
                            this@SecondActivity,
                            "❌ Registration number not found",
                            Toast.LENGTH_LONG
                        ).show()
                        resetLogic()
                    }
                    return@launch
                }

                val storedEmbedding = embeddingResult.embedding

                // Calculate cosine similarity
                val similarity = EmbeddingComparator.cosineSimilarity(embedding, storedEmbedding)
                Log.d("Verification", "Similarity: $similarity, Threshold: $SIMILARITY_THRESHOLD")

                if (similarity >= SIMILARITY_THRESHOLD) {
                    // Mark attendance
                    val attendanceResult = repository.markAttendance(
                        registrationNumber = currentRegNo,
                        similarity = similarity
                    )

                    runOnUiThread {
                        if (attendanceResult.success) {
                            val percentage = (similarity * 100).toInt()
                            Toast.makeText(
                                this@SecondActivity,
                                "🎉 ATTENDANCE MARKED!\nName: ${embeddingResult.name}\nMatch: $percentage%",
                                Toast.LENGTH_LONG
                            ).show()
                            finish()
                        } else {
                            Toast.makeText(
                                this@SecondActivity,
                                "❌ ${attendanceResult.message}",
                                Toast.LENGTH_LONG
                            ).show()
                            resetLogic()
                        }
                    }
                } else {
                    runOnUiThread {
                        val percentage = (similarity * 100).toInt()
                        Toast.makeText(
                            this@SecondActivity,
                            "❌ Face Not Recognized\nMatch: $percentage% (Need ${(SIMILARITY_THRESHOLD * 100).toInt()}%)",
                            Toast.LENGTH_LONG
                        ).show()
                        resetLogic()
                    }
                }
            } catch (e: Exception) {
                Log.e("SecondActivity", "Verification Failed", e)
                runOnUiThread {
                    Toast.makeText(
                        this@SecondActivity,
                        "❌ Connection Error: ${e.message}",
                        Toast.LENGTH_SHORT
                    ).show()
                    resetLogic()
                }
            }
        }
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

    override fun onDestroy() {
        super.onDestroy()
        faceNetImproved.close()
        mlKitDetector.close()
    }
}
