/*
 * Open_KWS Pure-Kotlin Frontend, Pinyin Tokenizer & Streaming CTC Decoder
 * Apache-2.0 License
 *
 * Numerically aligned with open_kws/{frontend.py, pinyin.py, decoder.py}.
 */
package cn.quadrax.openkws

import kotlin.math.*

data class OpenKwsHit(
    val name: String,
    val frame: Int,
    val timeSec: Float,
    val score: Float,
    val threshold: Float,
)

/** Pure-Kotlin 40-dim PSF logFbank frontend (16 kHz, 25 ms window, 10 ms hop, 512 FFT). */
class OpenKwsFrontend {
    companion object {
        const val SR = 16000
        const val WIN_LEN = 400
        const val WIN_STEP = 160
        const val NFFT = 512
        const val NBIN = 257
        const val NFILT = 40
        const val PREEMPH = 0.97f
        private const val EPS = 2.220446049250313e-16f
    }

    private val melFb = Array(NFILT) { FloatArray(NBIN) }

    init {
        fun hz2mel(hz: Double) = 2595.0 * log10(1.0 + hz / 700.0)
        fun mel2hz(m: Double) = 700.0 * (10.0.pow(m / 2595.0) - 1.0)

        val lowMel = hz2mel(0.0)
        val highMel = hz2mel(SR / 2.0)
        val bins = IntArray(NFILT + 2) { i ->
            val m = lowMel + (highMel - lowMel) * i.toDouble() / (NFILT + 1).toDouble()
            floor((NFFT + 1.0) * mel2hz(m) / SR).toInt().coerceIn(0, NBIN - 1)
        }
        for (j in 0 until NFILT) {
            val b0 = bins[j]
            val b1 = bins[j + 1]
            val b2 = bins[j + 2]
            if (b1 > b0) {
                for (i in b0 until b1) melFb[j][i] = ((i - b0).toDouble() / (b1 - b0)).toFloat()
            }
            if (b2 > b1) {
                for (i in b1 until b2) melFb[j][i] = ((b2 - i).toDouble() / (b2 - b1)).toFloat()
            }
        }
    }

    private fun fft512(re: FloatArray, im: FloatArray) {
        var j = 0
        for (i in 1 until NFFT) {
            var bit = NFFT shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        while (len <= NFFT) {
            val ang = -2.0 * PI / len
            val wlenR = cos(ang).toFloat()
            val wlenI = sin(ang).toFloat()
            val half = len shr 1
            var i = 0
            while (i < NFFT) {
                var wr = 1.0f
                var wi = 0.0f
                for (k in 0 until half) {
                    val u = i + k
                    val v = u + half
                    val vr = re[v] * wr - im[v] * wi
                    val vi = re[v] * wi + im[v] * wr
                    re[v] = re[u] - vr
                    im[v] = im[u] - vi
                    re[u] += vr
                    im[u] += vi
                    val nwr = wr * wlenR - wi * wlenI
                    wi = wr * wlenI + wi * wlenR
                    wr = nwr
                }
                i += len
            }
            len = len shl 1
        }
    }

    /** Returns Pair(T, flat float32 array of length T * 40). */
    fun extract(wav: FloatArray): Pair<Int, FloatArray> {
        if (wav.isEmpty()) return 0 to FloatArray(0)
        val n = wav.size
        val numFrames = if (n <= WIN_LEN) 1 else 1 + ceil((n - WIN_LEN).toDouble() / WIN_STEP).toInt()
        val padLen = max(n, (numFrames - 1) * WIN_STEP + WIN_LEN)
        val pre = FloatArray(padLen)
        pre[0] = wav[0]
        for (i in 1 until n) pre[i] = wav[i] - PREEMPH * wav[i - 1]

        val out = FloatArray(numFrames * NFILT)
        val re = FloatArray(NFFT)
        val im = FloatArray(NFFT)
        val pspec = FloatArray(NBIN)
        val invNfft = 1.0f / NFFT

        for (t in 0 until numFrames) {
            val off = t * WIN_STEP
            for (k in 0 until WIN_LEN) re[k] = pre[off + k]
            for (k in WIN_LEN until NFFT) re[k] = 0f
            im.fill(0f)
            fft512(re, im)
            for (b in 0 until NBIN) pspec[b] = (re[b] * re[b] + im[b] * im[b]) * invNfft
            val outOff = t * NFILT
            for (j in 0 until NFILT) {
                val fb = melFb[j]
                var s = 0f
                for (b in 0 until NBIN) s += pspec[b] * fb[b]
                out[outOff + j] = ln(if (s < EPS) EPS else s)
            }
        }
        return numFrames to out
    }
}

/** 58-class toneless Mandarin pinyin tokenizer & quick threshold lookup. */
object OpenKwsPinyin {
    private val TOKENS = arrayOf(
        "<blank>",
        "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
        "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
        "a", "o", "e", "i", "u", "v",
        "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "er",
        "ia", "ie", "iao", "iou", "ian", "in", "iang", "ing", "iong",
        "ua", "uo", "uai", "uei", "uan", "uen", "uang", "ueng", "ong",
        "ve", "van", "vn",
    )
    private val TOKEN2ID = TOKENS.withIndex().associate { it.value to it.index }
    private val INITIALS_BY_LEN = listOf(
        "zh", "ch", "sh",
        "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
        "j", "q", "x", "r", "z", "c", "s",
    )
    private val Y_MAP = mapOf(
        "i" to "i", "a" to "ia", "e" to "ie", "ao" to "iao", "ou" to "iou",
        "an" to "ian", "in" to "in", "ang" to "iang", "ing" to "ing",
        "ong" to "iong", "u" to "v", "ue" to "ve", "uan" to "van", "un" to "vn",
    )
    private val W_MAP = mapOf(
        "u" to "u", "a" to "ua", "o" to "uo", "ai" to "uai", "ei" to "uei",
        "an" to "uan", "en" to "uen", "ang" to "uang", "eng" to "ueng",
    )
    private val ALIAS = mapOf("iu" to "iou", "ui" to "uei", "un" to "uen", "ue" to "ve")

    /** Convert space-separated toneless pinyin (e.g. "hai xiao wen") to token IDs. */
    fun toTokenIds(pinyin: String): IntArray {
        val ids = mutableListOf<Int>()
        for (raw in pinyin.trim().lowercase().split(Regex("[\\s'\\-,;]+"))) {
            val syl = raw.filter { it in 'a'..'z' }
            if (syl.isEmpty()) continue
            if ((syl[0] == 'y' || syl[0] == 'w') && syl.length > 1) {
                val fin = (if (syl[0] == 'y') Y_MAP else W_MAP)[syl.substring(1)]
                    ?: throw IllegalArgumentException("Unsupported syllable: $syl")
                ids += TOKEN2ID.getValue(fin)
                continue
            }
            val ini = INITIALS_BY_LEN.firstOrNull { syl.startsWith(it) }
            if (ini != null) {
                var rest = syl.substring(ini.length)
                require(rest.isNotEmpty()) { "Missing final in syllable: $syl" }
                if (ini in setOf("j", "q", "x") && rest.startsWith("u")) rest = "v" + rest.substring(1)
                else if (ini in setOf("n", "l") && rest == "ue") rest = "ve"
                val fin = ALIAS[rest] ?: rest
                ids += TOKEN2ID.getValue(ini)
                ids += TOKEN2ID[fin] ?: throw IllegalArgumentException("Unknown final '$fin' in '$syl'")
            } else {
                val fin = ALIAS[syl] ?: syl
                ids += TOKEN2ID[fin] ?: throw IllegalArgumentException("Unknown syllable: $syl")
            }
        }
        return ids.toIntArray()
    }

    fun fastThreshold(numTokens: Int, faLevel: String = "1.0"): Float {
        val keys = intArrayOf(4, 6, 8, 10)
        val vals = when (faLevel) {
            "0.2" -> floatArrayOf(-0.227f, -2.065f, -2.374f, -2.374f)
            "3.0" -> floatArrayOf(-1.421f, -2.765f, -2.849f, -2.849f)
            else -> floatArrayOf(-1.119f, -2.422f, -2.602f, -2.602f)
        }
        if (numTokens <= keys.first()) return vals.first()
        if (numTokens >= keys.last()) return vals.last()
        for (i in 0 until keys.size - 1) {
            if (numTokens in keys[i]..keys[i + 1]) {
                val r = (numTokens - keys[i]).toFloat() / (keys[i + 1] - keys[i]).toFloat()
                return vals[i] + r * (vals[i + 1] - vals[i])
            }
        }
        return vals.last()
    }
}

/** History-independent filler-normalized streaming CTC `sum` decoder. */
class OpenKwsKeywordState(
    val name: String,
    tokens: IntArray,
    val threshold: Float,
    fps: Float = 25.0f,
) {
    companion object {
        private const val NEG_INF = -1e4f
        private fun logAddExp(a: Float, b: Float): Float {
            if (a <= NEG_INF && b <= NEG_INF) return NEG_INF
            val m = max(a, b)
            val d = abs(a - b)
            return if (d > 20f) m else m + ln(1f + exp(-d))
        }
    }

    private val l = tokens.size
    private val s = 2 * l + 1
    private val ext = IntArray(s) { i -> if (i % 2 == 1) tokens[i / 2] else 0 }
    private val skip = BooleanArray(s) { i ->
        i == 1 || (i >= 2 && ext[i] != 0 && ext[i] != ext[i - 2])
    }
    private val minF = max(l / 2 + 1, (0.06f * fps * l).toInt())
    private val maxF = (fps * (0.35f * l + 0.6f)).toInt()
    private val r = FloatArray(s) { NEG_INF }
    private val st = IntArray(s)
    var lastFire: Int = -1_000_000_000

    fun reset() {
        r.fill(NEG_INF)
        st.fill(0)
        lastFire = -1_000_000_000
    }

    fun step(logProbs58: FloatArray, offset: Int, t: Int): Float {
        var mLp = logProbs58[offset]
        for (i in 1 until 58) {
            val v = logProbs58[offset + i]
            if (v > mLp) mLp = v
        }
        var sumExp = 0f
        for (i in 0 until 58) sumExp += exp(logProbs58[offset + i] - mLp)
        val filler = mLp + ln(sumExp)

        val newR = FloatArray(s)
        val newSt = IntArray(s)
        for (i in 0 until s) {
            val em = logProbs58[offset + ext[i]] - filler
            val r0 = r[i]
            val st0 = st[i]
            val c1 = if (i == 0) 0f else r[i - 1]
            val s1 = if (i <= 1) t else st[i - 1]
            val c2: Float
            val s2: Int
            if (skip[i]) {
                if (i == 1) {
                    c2 = 0f; s2 = t
                } else {
                    c2 = r[i - 2]; s2 = st[i - 2]
                }
            } else {
                c2 = NEG_INF; s2 = t
            }
            val m01 = c1 > r0
            val b01 = if (m01) c1 else r0
            val st01 = if (m01) s1 else st0
            newSt[i] = if (c2 > b01) s2 else st01
            val best = logAddExp(logAddExp(r0, c1), c2)
            newR[i] = max(best + em, NEG_INF)
        }
        System.arraycopy(newR, 0, r, 0, s)
        System.arraycopy(newSt, 0, st, 0, s)

        val a = r[s - 1]
        val b = r[s - 2]
        val sc = logAddExp(a, b) / l.toFloat()
        val stEnd = if (b > a) st[s - 2] else st[s - 1]
        val dur = (t + 1) - stEnd
        return if (dur in minF..maxF) sc else NEG_INF
    }
}
