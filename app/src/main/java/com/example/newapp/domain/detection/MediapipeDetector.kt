package com.example.newapp.domain.detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.tasks.await

class MLKitDetector(context: Context) {

    private val faceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.15f)
            .build()
    )

    init {
        Log.d("MLKitDetector", "Face detector initialized successfully")
    }

    /**
     * Detect faces in the bitmap and return bounding boxes
     * This is a suspend function for use with coroutines
     */
    suspend fun detectFaces(bitmap: Bitmap): List<Rect> {
        return try {
            val image = InputImage.fromBitmap(bitmap, 0)
            val faces = faceDetector.process(image).await()

            val faceRects = faces.map { face ->
                face.boundingBox
            }

            Log.d("MLKitDetector", "Detected ${faceRects.size} face(s)")
            faceRects
        } catch (e: Exception) {
            Log.e("MLKitDetector", "Error detecting faces: ${e.message}")
            emptyList()
        }
    }

    /**
     * Detect and crop the largest face from bitmap
     * Returns null if no face detected
     */
    suspend fun detectAndCropLargestFace(bitmap: Bitmap): Bitmap? {
        val faces = detectFaces(bitmap)
        if (faces.isEmpty()) {
            Log.w("MLKitDetector", "No faces detected")
            return null
        }

        // Get the largest face
        val largestFace = faces.maxByOrNull { rect ->
            rect.width() * rect.height()
        } ?: return null

        // Add padding (10%) to include more face area
        val padding = (largestFace.width() * 0.1f).toInt()
        val paddedRect = Rect(
            maxOf(0, largestFace.left - padding),
            maxOf(0, largestFace.top - padding),
            minOf(bitmap.width, largestFace.right + padding),
            minOf(bitmap.height, largestFace.bottom + padding)
        )

        return try {
            Bitmap.createBitmap(
                bitmap,
                paddedRect.left,
                paddedRect.top,
                paddedRect.width(),
                paddedRect.height()
            )
        } catch (e: Exception) {
            Log.e("MLKitDetector", "Error cropping face: ${e.message}")
            null
        }
    }

    /**
     * Check if a face is detected (quick check)
     */
    suspend fun hasFace(bitmap: Bitmap): Boolean {
        return detectFaces(bitmap).isNotEmpty()
    }

    fun close() {
        // MLKit detector doesn't need explicit closing
    }
}
