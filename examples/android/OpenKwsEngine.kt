/*
 * Open_KWS Android Engine (Kotlin + ONNX Runtime Android AAR)
 * Apache-2.0 License
 */
package cn.quadrax.openkws

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import kotlin.math.roundToInt

class OpenKwsEngine(
    context: Context,
    assetModelName: String = "open_kws_500k_community.onnx",
    numThreads: Int = 1,
) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val frontend = OpenKwsFrontend()
    private val fps = 25.0f

    init {
        val modelBytes = context.assets.open(assetModelName).use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(numThreads)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelBytes, opts)
    }

    /** Compile space-separated toneless pinyin keywords (e.g. "hai xiao wen" -> "嗨小问"). */
    fun compileKeywords(
        pinyinToLabel: Map<String, String>,
        faLevel: String = "1.0",
        customThresholds: Map<String, Float> = emptyMap(),
    ): List<OpenKwsKeywordState> {
        return pinyinToLabel.map { (pinyin, label) ->
            val toks = OpenKwsPinyin.toTokenIds(pinyin)
            val thr = customThresholds[label] ?: OpenKwsPinyin.fastThreshold(toks.size, faLevel)
            OpenKwsKeywordState(label, toks, thr, fps)
        }
    }

    /**
     * Detect keywords in a 16 kHz mono PCM16 audio buffer (pads 0.3 s silence on head & tail).
     */
    fun detectPcm16(
        pcm16: ShortArray,
        keywords: List<OpenKwsKeywordState>,
        padHeadSec: Float = 0.3f,
        padTailSec: Float = 0.3f,
        refractorySec: Float = 1.0f,
    ): List<OpenKwsHit> {
        val padH = (padHeadSec * OpenKwsFrontend.SR).roundToInt()
        val padT = (padTailSec * OpenKwsFrontend.SR).roundToInt()
        val wav = FloatArray(padH + pcm16.size + padT)
        for (i in pcm16.indices) {
            wav[padH + i] = pcm16[i] / 32768.0f
        }

        val (tIn, feats) = frontend.extract(wav)
        if (tIn == 0) return emptyList()

        val shape = longArrayOf(1L, tIn.toLong(), OpenKwsFrontend.NFILT.toLong())
        val hits = mutableListOf<OpenKwsHit>()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(feats), shape).use { inTensor ->
            session.run(mapOf("logfbank" to inTensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val out3d = result[0].value as Array<Array<FloatArray>>
                val frames = out3d[0]
                val tOut = frames.size
                val flatLp = FloatArray(tOut * 58)
                for (t in 0 until tOut) {
                    System.arraycopy(frames[t], 0, flatLp, t * 58, 58)
                }

                val refrFrames = (refractorySec * fps).roundToInt()
                keywords.forEach { it.reset() }
                for (t in 0 until tOut) {
                    var bestIdx = -1
                    var bestMargin = 0f
                    var bestScore = -1e4f
                    for (k in keywords.indices) {
                        val kw = keywords[k]
                        val sc = kw.step(flatLp, t * 58, t)
                        if (t - kw.lastFire < refrFrames) continue
                        val margin = sc - kw.threshold
                        if (margin >= 0f && (bestIdx < 0 || margin > bestMargin)) {
                            bestIdx = k
                            bestMargin = margin
                            bestScore = sc
                        }
                    }
                    if (bestIdx >= 0) {
                        val kw = keywords[bestIdx]
                        kw.lastFire = t
                        hits += OpenKwsHit(
                            name = kw.name,
                            frame = t,
                            timeSec = t / fps,
                            score = bestScore,
                            threshold = kw.threshold,
                        )
                    }
                }
            }
        }
        return hits
    }

    override fun close() {
        session.close()
    }
}
