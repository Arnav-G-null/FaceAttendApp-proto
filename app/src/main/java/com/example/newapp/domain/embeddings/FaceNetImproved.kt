package com.example.newapp.domain.embeddings

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.TensorOperator
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import org.tensorflow.lite.support.tensorbuffer.TensorBufferFloat
import kotlin.math.sqrt

class FaceNetImproved(private val context: Context) {
    private val imgSize = 160
    private val embeddingDim = 512
    private var interpreter: Interpreter

    private val imageTensorProcessor = ImageProcessor.Builder()
        .add(ResizeOp(imgSize, imgSize, ResizeOp.ResizeMethod.BILINEAR))
        .add(StandardizeOp())  // Better normalization
        .build()

    init {
        val interpreterOptions = Interpreter.Options().apply {
            numThreads = 4
            setUseXNNPACK(true)
            setUseNNAPI(true)
        }

        try {
            interpreter = Interpreter(
                FileUtil.loadMappedFile(context, "facenet_512.tflite"),
                interpreterOptions
            )
            Log.d("FaceNetImproved", "Model loaded successfully with 512D embeddings")
        } catch (e: Exception) {
            Log.e("FaceNetImproved", "Error loading model: ${e.message}")
            throw e
        }
    }

    suspend fun getFaceEmbedding(image: Bitmap): FloatArray = withContext(Dispatchers.Default) {
        // Enhance image quality before processing
        val enhancedImage = enhanceImageQuality(image)

        val faceNetOutputs = Array(1) { FloatArray(embeddingDim) }
        val buffer = convertBitmapToBuffer(enhancedImage)
        interpreter.run(buffer, faceNetOutputs)

        // L2 normalize the embedding for better cosine similarity
        val normalized = l2Normalize(faceNetOutputs[0])

        Log.d("FaceNetImproved", "Embedding generated and normalized")
        Log.d("FaceNetImproved", "First 5 values: ${normalized.take(5)}")
        Log.d("FaceNetImproved", "L2 norm: ${calculateL2Norm(normalized)}")

        return@withContext normalized
    }

    private fun enhanceImageQuality(bitmap: Bitmap): Bitmap {
        // Create a mutable copy
        val mutableBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)

        // Apply histogram equalization for better contrast
        val pixels = IntArray(mutableBitmap.width * mutableBitmap.height)
        mutableBitmap.getPixels(pixels, 0, mutableBitmap.width, 0, 0, mutableBitmap.width, mutableBitmap.height)

        // Simple brightness normalization
        var minR = 255; var maxR = 0
        var minG = 255; var maxG = 0
        var minB = 255; var maxB = 0

        for (pixel in pixels) {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF

            if (r < minR) minR = r
            if (r > maxR) maxR = r
            if (g < minG) minG = g
            if (g > maxG) maxG = g
            if (b < minB) minB = b
            if (b > maxB) maxB = b
        }

        // Stretch histogram for better contrast
        val rangeR = (maxR - minR).coerceAtLeast(1)
        val rangeG = (maxG - minG).coerceAtLeast(1)
        val rangeB = (maxB - minB).coerceAtLeast(1)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = ((pixel shr 16) and 0xFF - minR) * 255 / rangeR
            val g = ((pixel shr 8) and 0xFF - minG) * 255 / rangeG
            val b = (pixel and 0xFF - minB) * 255 / rangeB

            pixels[i] = (0xFF shl 24) or (r.coerceIn(0, 255) shl 16) or
                    (g.coerceIn(0, 255) shl 8) or b.coerceIn(0, 255)
        }

        mutableBitmap.setPixels(pixels, 0, mutableBitmap.width, 0, 0, mutableBitmap.width, mutableBitmap.height)

        return mutableBitmap
    }

    private fun l2Normalize(embedding: FloatArray): FloatArray {
        val norm = sqrt(embedding.map { it * it }.sum())
        return if (norm > 0) {
            embedding.map { it / norm }.toFloatArray()
        } else {
            embedding
        }
    }

    private fun calculateL2Norm(embedding: FloatArray): Float {
        return sqrt(embedding.map { it * it }.sum())
    }

    private fun convertBitmapToBuffer(image: Bitmap) =
        imageTensorProcessor.process(TensorImage.fromBitmap(image)).buffer

    fun close() {
        interpreter.close()
    }

    // Better standardization: (x - 127.5) / 128.0
    class StandardizeOp : TensorOperator {
        override fun apply(input: TensorBuffer?): TensorBuffer {
            val pixels = input!!.floatArray.map { (it - 127.5f) / 128.0f }.toFloatArray()
            val output = TensorBufferFloat.createFixedSize(input.shape, DataType.FLOAT32)
            output.loadArray(pixels)
            return output
        }
    }
}
