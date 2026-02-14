package com.example.newapp.domain.embeddings

import kotlin.math.pow
import kotlin.math.sqrt

object EmbeddingComparator {

    /**
     * Calculate cosine similarity between two embeddings
     * Returns value between -1 and 1, where 1 means identical
     */
    fun cosineSimilarity(embedding1: FloatArray, embedding2: FloatArray): Float {
        require(embedding1.size == embedding2.size) {
            "Embeddings must have same dimensions"
        }

        var dotProduct = 0f
        var norm1 = 0f
        var norm2 = 0f

        for (i in embedding1.indices) {
            dotProduct += embedding1[i] * embedding2[i]
            norm1 += embedding1[i].pow(2)
            norm2 += embedding2[i].pow(2)
        }

        norm1 = sqrt(norm1)
        norm2 = sqrt(norm2)

        return if (norm1 == 0f || norm2 == 0f) 0f else dotProduct / (norm1 * norm2)
    }

    /**
     * Calculate L2 (Euclidean) distance
     * Lower is better (0 = identical)
     */
    fun l2Distance(embedding1: FloatArray, embedding2: FloatArray): Float {
        require(embedding1.size == embedding2.size) {
            "Embeddings must have same dimensions"
        }

        var sum = 0f
        for (i in embedding1.indices) {
            sum += (embedding1[i] - embedding2[i]).pow(2)
        }
        return sqrt(sum)
    }

    /**
     * Determine if two faces match based on cosine similarity
     * Threshold: 0.6-0.7 is typical for face recognition
     */
    fun isSamePerson(
        embedding1: FloatArray,
        embedding2: FloatArray,
        threshold: Float = 0.65f
    ): Boolean {
        val similarity = cosineSimilarity(embedding1, embedding2)
        return similarity >= threshold
    }

    /**
     * Find best match from a list of stored embeddings
     * Returns pair of (index, similarity) or null if no match above threshold
     */
    fun findBestMatch(
        queryEmbedding: FloatArray,
        storedEmbeddings: List<FloatArray>,
        threshold: Float = 0.65f
    ): Pair<Int, Float>? {
        var bestIndex = -1
        var bestSimilarity = -1f

        storedEmbeddings.forEachIndexed { index, embedding ->
            val similarity = cosineSimilarity(queryEmbedding, embedding)
            if (similarity > bestSimilarity) {
                bestSimilarity = similarity
                bestIndex = index
            }
        }

        return if (bestSimilarity >= threshold) {
            Pair(bestIndex, bestSimilarity)
        } else {
            null
        }
    }

    /**
     * Get similarity percentage (0-100%)
     */
    fun getSimilarityPercentage(embedding1: FloatArray, embedding2: FloatArray): Float {
        val similarity = cosineSimilarity(embedding1, embedding2)
        return ((similarity + 1f) / 2f) * 100f // Convert from [-1,1] to [0,100]
    }
}
