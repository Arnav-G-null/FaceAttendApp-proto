package com.example.newapp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.example.newapp.data.repository.AttendanceRepository
import com.example.newapp.domain.embeddings.EmbeddingComparator
import com.example.newapp.domain.embeddings.FaceNetImproved
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.launch
import kotlin.math.abs

class SecondActivity : ComponentActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var faceOverlay: FaceOverlay
    private lateinit var faceDetector: FaceDetector
    private lateinit var faceNetImproved: FaceNetImproved
    private lateinit var repository: AttendanceRepository

    private var isRegistrationMode = false
    private var currentRegNo = "Unknown"

    private var eyesWereOpen = true
    private var blinkDetected = false
    private var isProcessing = false

    // Capture multiple embeddings in one registration session
    private val registrationEmbeddings = mutableListOf<FloatArray>()
    private val requiredRegistrationSamples = 3

    private val eyeClosedThreshold = 0.4f
    private val eyeOpenThreshold = 0.7f
    private val minFaceSize = 0.14f
    private val maxHeadRotationY = 18f
    private val maxHeadRotationZ = 18f

    // Lowered slightly for easier recognition with multiple stored templates
    private val similarityThreshold = 0.58f

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
            if (isGranted) startCamera()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_second)

        currentRegNo = intent.getStringExtra("USER_NAME") ?: "Unknown"
        isRegistrationMode = intent.getBooleanExtra("IS_REGISTER_MODE", false)

        faceNetImproved = FaceNetImproved(this)
        repository = AttendanceRepository()

        Toast.makeText(
            this,
            if (isRegistrationMode) {
                "REGISTERING: $currentRegNo\nBlink 3 times to capture face samples"
            } else {
                "MARKING ATTENDANCE\nBlink to verify"
            },
            Toast.LENGTH_LONG
        ).show()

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
                Log.e("SecondActivity", "Camera binding failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processImage(imageProxy: ImageProxy) {
        val bitmap = try {
            imageProxy.toBitmap()
        } catch (_: Exception) {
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
                if (faces.isEmpty()) {
                    faceOverlay.setFace(null, viewWidth, viewHeight, true)
                    return@addOnSuccessListener
                }

                val face = faces[0]
                val qualityCheck = checkFaceQuality(face, viewWidth, viewHeight)
                if (!qualityCheck.first) {
                    faceOverlay.setFace(RectF(face.boundingBox), viewWidth, viewHeight, false)
                    return@addOnSuccessListener
                }

                faceOverlay.setFace(RectF(face.boundingBox), viewWidth, viewHeight, true)

                val left = face.leftEyeOpenProbability
                val right = face.rightEyeOpenProbability
                if (left == null || right == null) return@addOnSuccessListener

                val avg = (left + right) / 2f
                if (avg < eyeClosedThreshold) eyesWereOpen = false

                if (avg > eyeOpenThreshold && !eyesWereOpen && !blinkDetected && !isProcessing) {
                    blinkDetected = true
                    isProcessing = true

                    try {
                        val faceBitmap = cropFace(bitmap, face.boundingBox)
                        lifecycleScope.launch {
                            try {
                                val embedding = faceNetImproved.getFaceEmbedding(faceBitmap)
                                if (isRegistrationMode) {
                                    captureRegistrationSample(embedding)
                                } else {
                                    verifyUserImproved(embedding)
                                }
                            } catch (e: Exception) {
                                Log.e("SecondActivity", "Face processing failed", e)
                                Toast.makeText(
                                    this@SecondActivity,
                                    "Error processing face: ${e.message}",
                                    Toast.LENGTH_SHORT
                                ).show()
                                resetLogic()
                            }
                        }
                    } catch (e: Exception) {
                        Log.e("SecondActivity", "Crop face failed", e)
                        resetLogic()
                    }
                }
            }
            .addOnCompleteListener { imageProxy.close() }
    }

    private fun checkFaceQuality(
        face: Face,
        frameWidth: Int,
        frameHeight: Int
    ): Pair<Boolean, String> {
        val faceArea = face.boundingBox.width() * face.boundingBox.height()
        val frameArea = frameWidth * frameHeight
        val faceRatio = faceArea.toFloat() / frameArea.toFloat()

        if (faceRatio < minFaceSize) {
            return Pair(false, "Move closer to camera")
        }

        val headYaw = face.headEulerAngleY
        val headRoll = face.headEulerAngleZ

        if (abs(headYaw) > maxHeadRotationY || abs(headRoll) > maxHeadRotationZ) {
            return Pair(false, "Face camera directly")
        }

        val box = face.boundingBox
        val margin = 20
        if (box.left < margin || box.top < margin ||
            box.right > frameWidth - margin || box.bottom > frameHeight - margin
        ) {
            return Pair(false, "Center face in frame")
        }

        return Pair(true, "Good quality")
    }

    private fun captureRegistrationSample(embedding: FloatArray) {
        registrationEmbeddings.add(embedding)

        val captured = registrationEmbeddings.size
        Toast.makeText(
            this,
            "Captured sample $captured/$requiredRegistrationSamples",
            Toast.LENGTH_SHORT
        ).show()

        if (captured >= requiredRegistrationSamples) {
            registerUserImproved()
        } else {
            // Allow next blink sample
            resetLogic()
        }
    }

    private fun registerUserImproved() {
        Toast.makeText(this, "Saving ${registrationEmbeddings.size} face samples...", Toast.LENGTH_SHORT)
            .show()

        lifecycleScope.launch {
            try {
                val result = repository.registerUserBatch(
                    registrationNumber = currentRegNo,
                    name = currentRegNo,
                    embeddings = registrationEmbeddings.toList()
                )

                if (result.success) {
                    Toast.makeText(
                        this@SecondActivity,
                        "Registered successfully with ${registrationEmbeddings.size} samples!",
                        Toast.LENGTH_LONG
                    ).show()
                    finish()
                } else {
                    Toast.makeText(this@SecondActivity, result.message, Toast.LENGTH_LONG).show()
                    resetLogic()
                }
            } catch (e: Exception) {
                Log.e("SecondActivity", "Registration failed", e)
                Toast.makeText(
                    this@SecondActivity,
                    "Registration failed: ${e.message}",
                    Toast.LENGTH_LONG
                ).show()
                resetLogic()
            }
        }
    }

    private fun verifyUserImproved(liveEmbedding: FloatArray) {
        Toast.makeText(this, "Verifying identity...", Toast.LENGTH_SHORT).show()

        lifecycleScope.launch {
            try {
                val embeddingsResult = repository.getEmbeddings(currentRegNo)
                val storedEmbeddings = embeddingsResult.embeddings.ifEmpty {
                    if (embeddingsResult.embedding.isNotEmpty()) {
                        listOf(embeddingsResult.embedding)
                    } else {
                        emptyList()
                    }
                }

                if (!embeddingsResult.success || storedEmbeddings.isEmpty()) {
                    Toast.makeText(
                        this@SecondActivity,
                        "No registered face found for $currentRegNo",
                        Toast.LENGTH_LONG
                    ).show()
                    resetLogic()
                    return@launch
                }

                // Best-match across all saved templates
                val bestSimilarity = storedEmbeddings.maxOf {
                    EmbeddingComparator.cosineSimilarity(liveEmbedding, it)
                }

                if (bestSimilarity >= similarityThreshold) {
                    val attendanceResult = repository.markAttendance(currentRegNo, bestSimilarity)
                    Toast.makeText(
                        this@SecondActivity,
                        if (attendanceResult.success) {
                            "Attendance marked (${String.format("%.1f", bestSimilarity * 100)}%)"
                        } else {
                            attendanceResult.message
                        },
                        Toast.LENGTH_LONG
                    ).show()

                    if (attendanceResult.success) {
                        finish()
                    } else {
                        resetLogic()
                    }
                } else {
                    Toast.makeText(
                        this@SecondActivity,
                        "Face mismatch (${String.format("%.1f", bestSimilarity * 100)}%). Try better lighting.",
                        Toast.LENGTH_LONG
                    ).show()
                    resetLogic()
                }
            } catch (e: Exception) {
                Log.e("SecondActivity", "Verification failed", e)
                Toast.makeText(
                    this@SecondActivity,
                    "Verification failed: ${e.message}",
                    Toast.LENGTH_LONG
                ).show()
                resetLogic()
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
        val width = (right - left).coerceAtLeast(1)
        val height = (bottom - top).coerceAtLeast(1)
        return Bitmap.createBitmap(fullBitmap, left, top, width, height)
    }

    override fun onDestroy() {
        super.onDestroy()
        faceNetImproved.close()
        faceDetector.close()
    }
}
