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

class FaceNetImproved(private val context: Context) {
    private val imgSize = 160
    private val embeddingDim = 512
    private var interpreter: Interpreter

    private val imageTensorProcessor = ImageProcessor.Builder()
        .add(ResizeOp(imgSize, imgSize, ResizeOp.ResizeMethod.BILINEAR))
        .add(NormalizeOp())
        .build()

    init {
        val interpreterOptions = Interpreter.Options().apply {
            // Use 4 CPU threads for faster processing
            numThreads = 4
            setUseXNNPACK(true)
            setUseNNAPI(true) // Hardware acceleration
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
        val faceNetOutputs = Array(1) { FloatArray(embeddingDim) }
        val buffer = convertBitmapToBuffer(image)
        interpreter.run(buffer, faceNetOutputs)
        Log.d("FaceNetImproved", "Embedding generated: first 5 values = ${faceNetOutputs[0].take(5)}")
        return@withContext faceNetOutputs[0]
    }

    private fun convertBitmapToBuffer(image: Bitmap) =
        imageTensorProcessor.process(TensorImage.fromBitmap(image)).buffer

    fun close() {
        interpreter.close()
    }

    class NormalizeOp : TensorOperator {
        override fun apply(input: TensorBuffer?): TensorBuffer {
            val pixels = input!!.floatArray.map { it / 255f }.toFloatArray()
            val output = TensorBufferFloat.createFixedSize(input.shape, DataType.FLOAT32)
            output.loadArray(pixels)
            return output
        }
    }
}
